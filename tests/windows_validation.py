#!/usr/bin/env python3
"""Exercise an installed Windows module on a loopback port and save raw measurements."""

import argparse
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import urllib.request

from http_check import post, read, wav


class ProcessMemory(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("faults", wintypes.DWORD),
        ("peak_working_set", ctypes.c_size_t),
        ("working_set", ctypes.c_size_t),
        ("peak_paged_pool", ctypes.c_size_t),
        ("paged_pool", ctypes.c_size_t),
        ("peak_nonpaged_pool", ctypes.c_size_t),
        ("nonpaged_pool", ctypes.c_size_t),
        ("pagefile", ctypes.c_size_t),
        ("peak_pagefile", ctypes.c_size_t),
        ("private_bytes", ctypes.c_size_t),
    ]


def process_sample(pid):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.GetProcessHandleCount.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    kernel.K32GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(ProcessMemory), wintypes.DWORD
    ]
    handle = kernel.OpenProcess(0x410, False, pid)  # query information and VM read
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        mem = ProcessMemory()
        mem.cb = ctypes.sizeof(mem)
        handles = wintypes.DWORD()
        times = [wintypes.FILETIME() for _ in range(4)]
        if not (kernel.K32GetProcessMemoryInfo(handle, ctypes.byref(mem), mem.cb)
                and kernel.GetProcessHandleCount(handle, ctypes.byref(handles))
                and kernel.GetProcessTimes(handle, *(ctypes.byref(t) for t in times))):
            raise ctypes.WinError(ctypes.get_last_error())
        cpu = sum((t.dwHighDateTime << 32) + t.dwLowDateTime for t in times[2:])
        return {
            "working_set": mem.working_set,
            "peak_working_set": mem.peak_working_set,
            "private_bytes": mem.private_bytes,
            "handles": handles.value,
            "cpu_seconds": cpu / 10_000_000,
        }
    finally:
        kernel.CloseHandle(handle)


def get(url):
    with urllib.request.urlopen(url, timeout=1) as response:
        return response.read()


@contextmanager
def server(args, label, threads, packed=None, idle=300, *, decoder=None):
    command = [
        str(args.gufo.resolve()), "serve", "--host", "127.0.0.1",
        "--port", str(args.port), "asr", "--model", str(args.model),
        "--clean", "--cpu-threads", str(threads),
    ]
    if packed is not None:
        command.extend(["--npu-weights", str(packed), "--unload-after", str(idle)])
    env = dict(os.environ, GUFO_EXTENSIONS_DIR=str(args.store.resolve()))
    env.pop("GUFO_NPU_PROFILE", None)
    if decoder is not None:
        env["GUFO_COHERE_INT8"] = decoder
        env.pop("GUFO_COHERE_VERIFY_INT8", None)
    path = args.output / f"{label}.log"
    with path.open("wb") as log:
        start = time.perf_counter()
        p = subprocess.Popen(
            command, env=env, stdout=log, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        try:
            while time.perf_counter() - start < 120:
                if p.poll() is not None:
                    raise RuntimeError(f"server exited {p.returncode}; see {path}")
                try:
                    get(args.url + "/ready")
                    break
                except OSError:
                    time.sleep(0.1)
            else:
                raise TimeoutError(f"server not ready; see {path}")
            models = json.loads(get(args.url + "/v1/models"))
            assert "cohere-transcribe-2" in json.dumps(models), models
            ready = time.perf_counter() - start
            print(f"{label} ready in {ready:.2f} s (pid {p.pid})", flush=True)
            yield p.pid, ready
            if p.poll() is not None:
                raise RuntimeError(f"server exited during testing: {p.returncode}")
        finally:
            if p.poll() is None:
                p.terminate()
            p.wait(timeout=20)


def request(args, audio, language):
    started = time.perf_counter()
    status, body = post(args.url, audio, language=language)
    elapsed = time.perf_counter() - started
    assert status == 200, (status, body)
    text = json.loads(body)["text"]
    assert text, "empty transcription"
    return text, elapsed


def timed_requests(args, pcm, reference, lengths, count):
    results = {}
    for seconds in lengths:
        length = seconds * 32000
        audio = wav((pcm * math.ceil(length / len(pcm)))[:length])
        first, _ = request(args, audio, "de")
        for _ in range(2):
            text, _ = request(args, audio, "de")
            assert first == text
        samples = []
        for _ in range(count if seconds == 10 else 5):
            text, elapsed = request(args, audio, "de")
            assert first == text
            samples.append(elapsed)
        if seconds in reference:
            assert first == reference[seconds], (seconds, first, reference[seconds])
        else:
            reference[seconds] = first
        results[seconds] = samples
        p95 = sorted(samples)[math.ceil(len(samples) * 0.95) - 1]
        print(f"{seconds:2d} s: p50={statistics.median(samples):.3f}, p95={p95:.3f}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("gufo", "store", "model", "de", "en", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--fleurs", type=Path)
    args = parser.parse_args()
    args.url = f"http://127.0.0.1:{args.port}"
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    pcm = read(str(args.de))
    english = args.en.read_bytes()
    german = args.de.read_bytes()
    packed = args.output / "Gepackte Gewichte ä.bin"
    samples = {}
    raw = {"audio_samples": len(pcm) // 2, "runs": samples}
    references = {}

    def save():
        (args.output / "measurements.json").write_text(
            json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    try:
        with server(args, "memory-2", 2) as (pid, ready):
            de, _ = request(args, german, "de")
            en, _ = request(args, english, "en")
            raw["transcripts"] = {"de": de, "en": en}
            subprocess.run(
                [sys.executable, "-X", "utf8", Path(__file__).with_name("http_check.py"),
                 "--url", args.url, "--language", "de", args.de],
                check=True,
            )
            samples["memory-2"] = {
                "ready_seconds": ready, "before": process_sample(pid),
                "warm_seconds": timed_requests(args, pcm, references, (3, 10, 30, 60), 30),
            }
            stress = []
            for i in range(100):
                audio, language, expected = (german, "de", de) if i % 2 == 0 else (english, "en", en)
                text, elapsed = request(args, audio, language)
                assert text == expected
                stress.append(elapsed)
            samples["memory-2"]["sequential_seconds"] = stress
            samples["memory-2"]["after"] = process_sample(pid)
            print("100 consecutive requests passed", flush=True)
            if args.fleurs:
                for language, locale in (("de", "de_de"), ("en", "en_us")):
                    split = args.fleurs / locale
                    subprocess.run(
                        [sys.executable, "-X", "utf8", Path(__file__).with_name("fleurs.py"),
                         "--url", args.url, "--language", language, "--tsv", split / "test.tsv",
                         "--audio", split / "test", "--output", args.output / f"fleurs-{language}.json"],
                        check=True,
                    )
        save()

        # A corrupt file is regenerated on initial load. Use a fresh test-owned path.
        packed.write_bytes(b"truncated")
        with server(args, "packed-rebuild", 2, packed) as (pid, ready):
            assert packed.stat().st_size > 2**31
            assert request(args, german, "de")[0] == de
            assert request(args, english, "en")[0] == en
            samples["packed-rebuild"] = {"ready_seconds": ready, "memory": process_sample(pid)}

        with server(args, "packed-2", 2, packed, idle=2) as (pid, ready):
            assert request(args, german, "de")[0] == de
            samples["packed-2"] = {
                "ready_seconds": ready, "before": process_sample(pid),
                "warm_seconds": timed_requests(args, pcm, references, (3, 10, 30, 60), 30),
            }
            cycles = []
            for _ in range(10):
                time.sleep(3.2)
                idle = process_sample(pid)
                text, elapsed = request(args, german, "de")
                warm = process_sample(pid)
                assert text == de
                assert warm["private_bytes"] - idle["private_bytes"] > 2**31, (idle, warm)
                cycles.append({"idle": idle, "reload_seconds": elapsed, "warm": warm})
            samples["packed-2"]["idle_cycles"] = cycles
            print("10 packed idle/reload cycles passed", flush=True)
        save()

        # Change the key without invalidating the magic, then expect a rebuild.
        with packed.open("r+b") as file:
            file.seek(8)
            file.write(b"obsolete\x00")
        with server(args, "packed-stale", 2, packed) as (pid, ready):
            assert request(args, german, "de")[0] == de
            with packed.open("rb") as file:
                assert file.read(16) == b"CTNPUW02cohere-t"
            samples["packed-stale"] = {"ready_seconds": ready, "memory": process_sample(pid)}

        for threads in (1, 4):
            label = f"memory-{threads}"
            with server(args, label, threads) as (pid, ready):
                samples[label] = {
                    "ready_seconds": ready, "before": process_sample(pid),
                    "warm_seconds": timed_requests(args, pcm, references, (10,), 30),
                    "after": process_sample(pid),
                }
    finally:
        save()


if __name__ == "__main__":
    main()
