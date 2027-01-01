#!/usr/bin/env python3
"""Compare an existing loopback LLM gateway with and without Cohere NPU load."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import threading
import urllib.request

from windows_validation import request, server


PROMPTS = (
    "List squares from 1 through 50, one per line, in the form n: n*n. Use no introduction.",
    "Write one numbered line per integer from 1 through 80. For each integer, give its cube and fourth power.",
)


def completion(args, prompt):
    payload = {
        "model": args.alias,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 128,
        "seed": 314159,
    }
    spec = urllib.request.Request(
        f"http://127.0.0.1:{args.gateway_port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(spec, timeout=90) as response:
        result = json.load(response)
    usage = result["usage"]
    profile = usage["gufo"]
    return {
        "tokens": usage["completion_tokens"],
        "tokens_per_second": usage["completion_tokens_per_second"],
        "ttft_ms": profile["ttft_ms"],
        "cached_tokens": usage["cached_tokens"],
        "draft_tokens": usage["draft_tokens"],
        "draft_accepted": usage["draft_tokens_accepted"],
    }


def asr_load(args, audio, stop, started):
    elapsed = []
    while not stop.is_set():
        started.set()
        _, seconds = request(args, audio, "de")
        elapsed.append(seconds)
    return elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("gufo", "store", "model", "de", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--gateway-port", type=int, default=8090)
    parser.add_argument("--alias", default="local-coder")
    args = parser.parse_args()
    args.url = f"http://127.0.0.1:{args.port}"
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    audio = args.de.read_bytes()
    rows = []
    with server(args, "coexistence", 2), ThreadPoolExecutor(max_workers=1) as pool:
        request(args, audio, "de")
        for prompt in PROMPTS:
            completion(args, prompt)
        for pair in range(10):
            prompt = PROMPTS[pair % len(PROMPTS)]
            for busy in (bool(pair % 2), not bool(pair % 2)):
                asr_seconds = []
                if busy:
                    stop, started = threading.Event(), threading.Event()
                    future = pool.submit(asr_load, args, audio, stop, started)
                    try:
                        if not started.wait(timeout=10):
                            raise TimeoutError("ASR worker did not start")
                        metrics = completion(args, prompt)
                    finally:
                        stop.set()
                        asr_seconds = future.result()
                else:
                    _, reference_asr_seconds = request(args, audio, "de")
                    metrics = completion(args, prompt)
                    metrics["reference_asr_seconds"] = reference_asr_seconds
                rows.append(dict(metrics, pair=pair, concurrent_asr=busy, asr_seconds=asr_seconds))
                (args.output / "coexistence.json").write_text(
                    json.dumps(rows, indent=2), encoding="utf-8"
                )
    for busy in (False, True):
        subset = [row for row in rows if row["concurrent_asr"] == busy]
        tps = statistics.median(row["tokens_per_second"] for row in subset)
        ttft = statistics.median(row["ttft_ms"] for row in subset)
        print(f"ASR load {busy}: median {tps:.2f} tokens/s, median TTFT {ttft:.1f} ms")


if __name__ == "__main__":
    main()
