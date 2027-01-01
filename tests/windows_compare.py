#!/usr/bin/env python3
"""Compare two Gufo module stores on the same Windows host and WAV clip."""

import argparse
import ctypes
from ctypes import wintypes
import json
import math
import os
from pathlib import Path
import re
import socket
import statistics
import time

from windows_validation import process_sample, request, server


def median_p95(samples):
    p95 = sorted(samples)[math.ceil(len(samples) * 0.95) - 1]
    return {"p50": statistics.median(samples), "p95": p95}


def busy_cpu_seconds(get_times):
    idle, kernel, user = (wintypes.FILETIME() for _ in range(3))
    if not get_times(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
        raise ctypes.WinError(ctypes.get_last_error())
    counts = [(entry.dwHighDateTime << 32) + entry.dwLowDateTime
              for entry in (idle, kernel, user)]
    # Windows counts idle time in kernel time.
    return (counts[1] + counts[2] - counts[0]) / 10_000_000


def paired_results(runs):
    pairs = {}
    for run in runs:
        pairs.setdefault(run["block"], {})[run["mode"]] = run
    results = []
    for block, pair in pairs.items():
        baseline = pair["baseline"]
        candidate = pair["candidate"]
        previous = statistics.median(baseline["elapsed"])
        current = statistics.median(candidate["elapsed"])
        results.append(dict(
            block=block, baseline_ms=previous * 1000, candidate_ms=current * 1000,
            other_cpu_delta=candidate["other_cpu_cores"] - baseline["other_cpu_cores"],
            latency_change_pct=100 * (current / previous - 1),
        ))
        if "stages_ms" in baseline and "stages_ms" in candidate:
            old = statistics.median(row[2] for row in baseline["stages_ms"])
            new = statistics.median(row[2] for row in candidate["stages_ms"])
            if old > 0:
                results[-1]["decoder_change_pct"] = 100 * (new / old - 1)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("gufo", "model", "baseline", "candidate", "audio", "output"):
        parser.add_argument("--" + path, type=Path, required=True)
    parser.add_argument("--packed", type=Path, help="Reuse an existing valid packed file")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--language", default="de")
    parser.add_argument("--threads", type=int, nargs="+", default=(1, 2, 4))
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--requests", type=int, default=8)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--npu-candidate", dest="decoders", action="store_const",
                           const=("cpu", "npu"), help="Compare CPU and individual XDNA 2 projections")
    selection.add_argument("--decoders", nargs=2, choices=("cpu", "npu", "fused", "self"),
                           help="Select baseline and candidate decoder modes")
    args = parser.parse_args()
    if args.blocks < 1 or args.requests < 1 or min(args.threads) < 1:
        parser.error("threads, blocks and requests must be positive")
    if len(set(args.threads)) != len(args.threads):
        parser.error("--threads must list distinct thread counts")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.packed is not None and not args.packed.is_file():
        parser.error("--packed must name an existing packed file")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    args.url = f"http://127.0.0.1:{args.port}"
    get_times = ctypes.WinDLL("kernel32", use_last_error=True).GetSystemTimes
    get_times.argtypes = [ctypes.POINTER(wintypes.FILETIME)] * 3
    get_times.restype = wintypes.BOOL
    audio = args.audio.read_bytes()
    modes = {"baseline": args.baseline, "candidate": args.candidate}
    runs = []
    reference = None

    for block in range(args.blocks):
        threads = args.threads if block % 2 == 0 else args.threads[::-1]
        for count in threads:
            index = args.threads.index(count)
            order = tuple(modes) if (block + index) % 2 == 0 else tuple(reversed(modes))
            for mode in order:
                args.store = modes[mode]
                label = f"{block + 1}-{count}-{mode}"
                with socket.socket() as probe:
                    probe.settimeout(1)
                    if probe.connect_ex(("127.0.0.1", args.port)) == 0:
                        raise RuntimeError(f"benchmark port {args.port} is already in use")
                decoder = None
                if args.decoders:
                    decoder = args.decoders[0 if mode == "baseline" else 1]
                with server(args, label, count, args.packed, decoder=decoder) as (pid, ready):
                    for _ in range(3):
                        text, _ = request(args, audio, args.language)
                        if reference is None:
                            reference = text
                        assert text == reference, (label, text, reference)
                    started = time.perf_counter()
                    system_before = busy_cpu_seconds(get_times)
                    before = process_sample(pid)
                    elapsed = []
                    for _ in range(args.requests):
                        text, seconds = request(args, audio, args.language)
                        assert text == reference, (label, text, reference)
                        elapsed.append(seconds)
                    after = process_sample(pid)
                    busy = busy_cpu_seconds(get_times) - system_before
                    wall = time.perf_counter() - started
                log = (args.output / f"{label}.log").read_text(encoding="utf-8")
                timings = re.findall(
                    r"feature_ms=([\d.]+) encoder_ms=([\d.]+) decoder_ms=([\d.]+)",
                    log,
                )
                assert len(timings) == len(elapsed) + 3, (label, len(timings))
                gufo_cpu = after["cpu_seconds"] - before["cpu_seconds"]
                other_cpu_cores = max(0.0, busy - gufo_cpu) / wall
                runs.append(dict(
                    mode=mode, decoder=decoder, threads=count, block=block + 1, ready_seconds=ready,
                    cpu_ms_per_request=1000 * gufo_cpu / len(elapsed),
                    elapsed=elapsed, before=before, after=after,
                    block_seconds=wall, system_busy_cpu_seconds=busy,
                    other_cpu_cores=other_cpu_cores,
                    stages_ms=[list(map(float, item)) for item in timings[3:]],
                ))
                print(label, median_p95(elapsed), f"other CPU {other_cpu_cores:.2f} cores", flush=True)
                (args.output / "comparison.json").write_text(
                    json.dumps({"logical_cpus": os.cpu_count(), "transcript": reference, "runs": runs},
                               ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

    for count in args.threads:
        pairs = paired_results([r for r in runs if r["threads"] == count])
        matched = [p for p in pairs if abs(p["other_cpu_delta"]) <= 1.0]
        for label, group in (("all", pairs), ("background CPU within one logical CPU", matched)):
            if group:
                change = statistics.median(p["latency_change_pct"] for p in group)
                print(f"{count} threads, {label}: {len(group)} pairs, median latency change {change:+.2f}%")
                decoder = [p["decoder_change_pct"] for p in group if "decoder_change_pct" in p]
                if decoder:
                    print(f"  median decoder change {statistics.median(decoder):+.2f}%")
        for mode in modes:
            selected = [r for r in runs if r["mode"] == mode and r["threads"] == count]
            row = median_p95([t for run in selected for t in run["elapsed"]])
            stages = [item for run in selected for item in run["stages_ms"]]
            other = statistics.median(run["other_cpu_cores"] for run in selected)
            cpu = statistics.mean(run["cpu_ms_per_request"] for run in selected)
            print(f"{count} {mode}: {row}, encoder_ms={statistics.median(s[1] for s in stages):.1f}, "
                  f"decoder_ms={statistics.median(s[2] for s in stages):.1f}, "
                  f"cpu_ms_per_request={cpu:.1f}, other_cpu_cores={other:.2f}")


if __name__ == "__main__":
    main()
