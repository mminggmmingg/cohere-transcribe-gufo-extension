"""Check XDNA 2 attention numerics and repeated cache resets against the CPU."""

import argparse
import os
from pathlib import Path
import re
import socket

from windows_validation import request, server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gufo", "store", "model", "output", "short", "long"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--packed", type=Path)
    parser.add_argument("--language", default="de")
    args = parser.parse_args()
    args.model = args.model.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    clips = [args.short.read_bytes(), args.long.read_bytes(), args.short.read_bytes()]
    results = {}
    for mode in ("cpu", "self"):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            args.port = sock.getsockname()[1]
        args.url = f"http://127.0.0.1:{args.port}"
        os.environ["GUFO_COHERE_INT8"] = mode
        if mode == "self":
            os.environ["GUFO_COHERE_VERIFY_INT8"] = "1"
        with server(args, mode, 2, args.packed):
            results[mode] = [request(args, clip, args.language)[0] for clip in clips]
        if results[mode][0] != results[mode][-1]:
            raise RuntimeError(f"{mode} changed its answer after the long request")
    if results["cpu"] != results["self"]:
        raise RuntimeError(f"Transcript mismatch {results}")
    log = (args.output / "self.log").read_text(encoding="utf-8")
    positions = []
    for phase in (4, 5, 6):
        rows = re.findall(rf"self_check: phase {phase} position (\d+) relative (\S+)", log)
        if not rows or len(rows) % 8:
            raise RuntimeError(f"Missing layer checks for phase {phase}")
        positions.append([int(pos) for pos, _ in rows])
        print(phase, len(rows), "checks, maximum relative error", max(float(v) for _, v in rows))
    if positions[0] != positions[1] or positions[1] != positions[2]:
        raise RuntimeError("Cache and attention checks cover different positions")
    if positions[0].count(0) < 24 or max(positions[0]) < 8:
        raise RuntimeError("Expected three resets and a clip spanning several KV records")


if __name__ == "__main__":
    main()
