"""Compile a chainable Cohere decoder phase for all 32 XDNA 2 cores."""

from pathlib import Path
import shutil
import sys

import aie.iron as iron
import numpy as np
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import (
    Buffer,
    DispatchTime,
    ExternalFunction,
    In,
    InOut,
    Kernel,
    ObjectFifo,
    Program,
    Runtime,
    TaskGroup,
    Worker,
    WorkerRuntimeBarrier,
)
from aie.iron.controlflow import range_
from aie.iron.device import Tile, from_name


def words(count):
    return np.ndarray[(count,), np.dtype[np.int32]]


def transfer(size, offset, count, width):
    return TensorAccessPattern((size,), offset, [1, 1, count, width], [0, 0, width, 1])


@iron.jit
def cohere_fused(
    S: InOut,
    W: In,
    *,
    base: DispatchTime[np.int32],
    source: DispatchTime[np.int32],
    aux: DispatchTime[np.int32],
    target: DispatchTime[np.int32],
    kind: DispatchTime[np.int32],
    chunks: DispatchTime[np.int32],
    tiles: DispatchTime[np.int32],
    per_tile: DispatchTime[np.int32],
    per_stream: DispatchTime[np.int32],
):
    return build_graph(
        S, W, [base, source, aux, target, kind, chunks, tiles, per_tile, per_stream]
    )


@iron.jit
def cohere_self(
    S: InOut,
    *,
    base: DispatchTime[np.int32],
    input_stride: DispatchTime[np.int32],
    aux: DispatchTime[np.int32],
    target: DispatchTime[np.int32],
    column_stride: DispatchTime[np.int32],
    chunks: DispatchTime[np.int32],
    tiles: DispatchTime[np.int32],
    records: DispatchTime[np.int32],
    per_stream: DispatchTime[np.int32],
    cross_stride: DispatchTime[np.int32],
    head_stride: DispatchTime[np.int32],
    output_stride: DispatchTime[np.int32],
    row_stride: DispatchTime[np.int32],
    output_delta: DispatchTime[np.int32],
):
    return build_graph(
        S,
        None,
        [
            base,
            input_stride,
            aux,
            target,
            column_stride,
            chunks,
            tiles,
            records,
            per_stream,
            cross_stride,
            head_stride,
            output_stride,
            row_stride,
            output_delta,
        ],
    )


def build_graph(S, W, scalars):
    attention = W is None
    size = 48 << 20 if attention else 65536
    record, output, config = words(1088), words(32), words(6 if attention else 4)
    obj = "cohere_self.o" if attention else "cohere_fused.o"
    begin = ExternalFunction(
        "begin_phase",
        source_file=str(Path(__file__).with_suffix(".cc")),
        arg_types=[record, config, np.int32],
        object_file_name=obj,
        compile_flags=["-O2", "-DCOHERE_SELF"] if attention else ["-Os"],
    )
    prepare = Kernel("prepare", obj, [record])
    project = Kernel("project", obj, [record])
    finish = Kernel("finish_tile", obj, [output])

    def compute(src, dst, params, barrier, core, begin, prepare, project, finish):
        if not attention:
            barrier.wait_for_value(1)
            barrier.release_with_value(1)
        begin(src.acquire(1), params, core)
        src.release(1)
        for _ in range_(params[1]):
            prepare(src.acquire(1))
            src.release(1)
        for _ in range_(params[2]):
            for _ in range_(params[3]):
                project(src.acquire(1))
                src.release(1)
            finish(dst.acquire(1))
            dst.release(1)
        if attention:
            for _ in range_(params[5]):
                finish(dst.acquire(1))
                dst.release(1)

    sources, sinks, workers, params, barriers = [], [], [], [], []
    for col in range(8):
        sink = ObjectFifo(words(128), name=f"out_{col}", depth=2)
        sinks.append(sink)
        outputs = sink.prod().join(
            [0, 32, 64, 96],
            obj_types=[output] * 4,
            names=[f"result_{col}_{j}" for j in range(4)],
            depths=[2] * 4,
        )
        for half in range(2):
            stream = 2 * col + half
            fifo = ObjectFifo(record, name=f"in_{stream}", depth=8)
            sources.append(fifo)
            shared = fifo.cons().forward(
                obj_type=record, name=f"shared_{stream}", depth=2
            )
            for j in range(2):
                row = 2 * half + j
                params.append(
                    Buffer(
                        config, name=f"config_{col}_{row}", use_write_rtp=not attention
                    )
                )
                barriers.append(0 if attention else WorkerRuntimeBarrier())
                workers.append(
                    Worker(
                        compute,
                        [
                            shared.cons(),
                            outputs[row].prod(),
                            params[-1],
                            barriers[-1],
                            col * 4 + row,
                            begin,
                            prepare,
                            project,
                            finish,
                        ],
                        tile=Tile(col, row + 2),
                        stack_size=4096,
                        dynamic_objfifo_lowering=True,
                    )
                )

    def sequence(S, *args):
        if attention:
            (
                base,
                input_stride,
                aux,
                target,
                column_stride,
                chunks,
                tiles,
                records,
                per_stream,
                cross_stride,
                head_stride,
                output_stride,
                row_stride,
                output_delta,
                src,
                dst,
            ) = args
            arena = S
        else:
            (
                arena,
                base,
                source,
                aux,
                target,
                kind,
                chunks,
                tiles,
                per_tile,
                per_stream,
                src,
                dst,
            ) = args
            for i in range(32):
                for j, value in enumerate((kind, chunks, tiles, per_tile)):
                    params[i][j] = value
                barriers[i].set(1)
        group = TaskGroup()
        for i in range(16):
            if attention:
                data = TensorAccessPattern(
                    (size,), aux, [1, chunks + 1, 2, 544], [0, input_stride, 544, 1]
                )
                src[i].fill(S, data, group=group)
            else:
                src[i].fill(S, transfer(size, aux, 1, 1088), group=group)
                pattern = TensorAccessPattern(
                    (size,), source, [1, chunks, 2, 544], [0, 1024, 544, 1]
                )
                src[i].fill(S, pattern, group=group)
            if attention:
                # The KV attention phase broadcasts four cached positions per
                # record to both queries of a head. Matrix records are disjoint.
                start = (
                    base
                    + per_stream * i
                    + head_stride * (i // 4)
                    + cross_stride * (i // 2)
                )
                data = TensorAccessPattern(
                    (size,), start, [1, records, 2, 544], [0, row_stride, 544, 1]
                )
            else:
                data = transfer(
                    34 << 20, base + per_stream * (1088 * i), per_stream, 1088
                )
            src[i].fill(arena, data, group=group)
        for i in range(8):
            start = target + tiles * (128 * i)
            if attention:
                # First drain the mixed head. The optional second output
                # places K and V in their shared plane at the current position.
                start = target + column_stride * i
                pattern = TensorAccessPattern(
                    (size,),
                    start,
                    [1, 1, tiles, 128],
                    [0, 0, output_stride + (i // 2) * output_delta, 1],
                )
                dst[i].drain(S, pattern, wait=True, group=group)
                continue
            dst[i].drain(S, transfer(size, start, tiles, 128), wait=True, group=group)
        group.finish()

    buffers = [words(size)] if attention else [words(size), words(34 << 20)]
    runtime = Runtime(
        sequence,
        [*buffers, *scalars, [s.prod() for s in sources], [s.cons() for s in sinks]],
    )
    return Program(
        from_name("npu2", n_cols=None), runtime, workers=workers
    ).resolve_program()


if __name__ == "__main__":
    target = Path(sys.argv[1]).resolve()
    target.mkdir(parents=True, exist_ok=True)
    iron.set_current_device(from_name("npu2", n_cols=None))
    attention = "--attention" in sys.argv
    name = "cohere_self" if attention else "cohere_fused"
    design = (cohere_self if attention else cohere_fused).specialize()
    design.compile(xclbin_path=str(target / f"{name}.xclbin"))
    library = Path(design.get_dispatch_lib_path())
    shutil.copyfile(library, target / (f"{name}_dispatch" + library.suffix))
