"""Compile Cohere's 64-code INT8 decoder products for the 32 XDNA 2 cores."""
from pathlib import Path
import shutil
import sys

import aie.iron as iron
import numpy as np
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import (Buffer, DispatchTime, ExternalFunction, In, InOut, Kernel, ObjectFifo,
                      Program, Runtime, TaskGroup, Worker, WorkerRuntimeBarrier)
from aie.iron.controlflow import range_
from aie.iron.device import Tile, from_name


def words(count):
    return np.ndarray[(count,), np.dtype[np.int32]]


def transfer(size, offset, count, width):
    return TensorAccessPattern((size,), offset, [1, 1, count, width], [0, 0, width, 1])


@iron.jit
def cohere_i8(A: In, W: In, C: InOut, *, base: DispatchTime[np.int32],
              records: DispatchTime[np.int32], width: DispatchTime[np.int32]):
    record, output, config = words(1088), words(4), words(2)
    project = ExternalFunction("project", source_file=str(Path(__file__).with_suffix(".cc")),
                               arg_types=[record, record, output, config],
                               object_file_name="cohere_i8.o", compile_flags=["-O2"])

    copy = Kernel("save_activation", "cohere_i8.o", [record, record])

    def compute(source, sink, params, barrier, kernel, save, activation):
        barrier.wait_for_value(1)
        barrier.release_with_value(1)
        save(source.acquire(1), activation)
        source.release(1)
        for _ in range_(params[0]):
            weights = source.acquire(1)
            result = sink.acquire(1)
            kernel(activation, weights, result, params)
            sink.release(1)
            source.release(1)

    sources, sinks, workers, params, barriers = [], [], [], [], []
    for col in range(8):
        sink = ObjectFifo(words(16), name=f"out_{col}", depth=2)
        sinks.append(sink)
        outputs = sink.prod().join([0, 4, 8, 12], obj_types=[output] * 4,
                                   names=[f"result_{col}_{j}" for j in range(4)], depths=[2]*4)
        for half in range(2):
            stream = 2 * col + half
            source = ObjectFifo(words(2176), name=f"in_{stream}", depth=3)
            sources.append(source)
            inputs = source.cons().split([0, 1088], obj_types=[record]*2, depths=[3]*2,
                                         names=[f"input_{stream}_{j}" for j in range(2)])
            for j in range(2):
                row = 2 * half + j
                params.append(Buffer(config, name=f"config_{col}_{row}", use_write_rtp=True))
                barriers.append(WorkerRuntimeBarrier())
                workers.append(Worker(compute, [inputs[j].cons(), outputs[row].prod(),
                                               params[-1], barriers[-1], project, copy,
                                               Buffer(record, name=f"x_{col}_{row}")],
                                      tile=Tile(col, row + 2), stack_size=2048,
                                      dynamic_objfifo_lowering=True))

    def sequence(A, W, C, base, records, width, src, dst):
        for i in range(32):
            params[i][0] = records
            params[i][1] = width
            barriers[i].set(1)
        group = TaskGroup()
        for i in range(16):
            src[i].fill(A, transfer(2176, 0, 1, 2176), group=group)
            src[i].fill(W, transfer(34 << 20, base + records * (2176 * i), records, 2176),
                        group=group)
        for i in range(8):
            dst[i].drain(C, transfer(1 << 14, records * (16 * i), records, 16),
                         wait=True, group=group)
        group.finish()

    runtime = Runtime(sequence, [words(2176), words(34 << 20), words(1 << 14),
                                 base, records, width, [s.prod() for s in sources],
                                 [s.cons() for s in sinks]])
    return Program(from_name("npu2", n_cols=None), runtime, workers=workers).resolve_program()


if __name__ == "__main__":
    target = Path(sys.argv[1]).resolve()
    target.mkdir(parents=True, exist_ok=True)
    iron.set_current_device(from_name("npu2", n_cols=None))
    design = cohere_i8.specialize()
    design.compile(xclbin_path=str(target / "cohere_i8.xclbin"))
    library = Path(design.get_dispatch_lib_path())
    shutil.copyfile(library, target / ("cohere_i8_dispatch" + library.suffix))
