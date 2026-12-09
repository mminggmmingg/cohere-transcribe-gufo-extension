#!/usr/bin/env python3
"""Checks a running server: language handling, long audio, silence, streaming, concurrency, rejected input, cancellation.

  python3 tests/http_check.py --url http://127.0.0.1:8080 --language ko CLIP.wav [CLIP.wav ...]

The clips are 16 kHz mono PCM16 WAV files with speech in the given language.
Standard library only.
"""

import argparse
import concurrent.futures
import io
import json
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import wave

BOUNDARY = "check-41ab"


def read(path):
    with wave.open(path, "rb") as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (16000, 1, 2), path
        return f.readframes(f.getnframes())


def wav(pcm, rate=16000):
    out = io.BytesIO()
    with wave.open(out, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(pcm)
    return out.getvalue()


def form(audio, **fields):
    parts = [f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'
             for k, v in {"model": "cohere-transcribe-2", **fields}.items()]
    parts.append(f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="file"; '
                 f'filename="audio.wav"\r\nContent-Type: audio/wav\r\n\r\n')
    return "".join(parts).encode() + audio + f"\r\n--{BOUNDARY}--\r\n".encode()


def post(url, audio, **fields):
    request = urllib.request.Request(
        url + "/v1/audio/transcriptions", data=form(audio, **fields),
        headers={"Content-Type": f"multipart/form-data; boundary={BOUNDARY}"})
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--language", required=True)
    parser.add_argument("clips", nargs="+")
    args = parser.parse_args()
    clips = [read(path) for path in args.clips]
    failures = []

    def check(ok, what, detail=""):
        print(("ok   " if ok else "FAIL ") + what + (f": {detail}" if detail else ""))
        if not ok:
            failures.append(what)

    def text(audio, **fields):
        status, body = post(args.url, audio, **fields)
        return json.loads(body)["text"] if status == 200 else f"<{status} {body[:200]}>"

    expected = [text(wav(clip), language=args.language) for clip in clips]
    check(all(t and t[0] != "<" for t in expected), "clips", expected[0])
    check(bool(text(wav(clips[0]))), "language detection")

    pause = bytes(16000)  # 0.5 s of silence between clips
    long = pause.join(clips * (1 + 90 * 32000 // sum(map(len, clips))))
    joined = text(wav(long), language=args.language)
    repeats = long.count(clips[0]) * sum(map(len, expected))
    check(0.8 < len(joined) / repeats < 1.2, "long audio",
          f"{len(long) / 32000:.0f} s, {len(joined)} of about {repeats} characters")

    for name, pcm in (("silence", bytes(64000)), ("20 ms of audio", bytes(640))):
        status, body = post(args.url, wav(pcm), language=args.language)
        check(status < 500, name, f"{status} {body[:120]}")
    status, body = post(args.url, b"this is not audio", language=args.language)
    check(400 <= status < 500, "rejects a file that is not audio", f"{status} {body[:120]}")
    status, body = post(args.url, wav(clips[0]), language="xx")
    check(status >= 400, "rejects an unknown language", f"{status} {body[:120]}")
    # 31 minutes at 1 kHz, within the server's 8 MiB request limit. Gufo refuses it
    # before the extension sees it; `gufo transcribe` reaches the extension's limit.
    status, body = post(args.url, wav(bytes(2000 * 31 * 60), rate=1000), language=args.language)
    check(400 <= status < 500, "rejects a recording over 30 minutes", f"{status} {body[:120]}")

    status, body = post(args.url, wav(clips[0]), language=args.language, stream="true")
    events = [json.loads(line[6:]) for line in body.splitlines()
              if line.startswith("data: {")]
    final = next((e["text"] for e in events if e.get("type") == "transcript.text.done"), None)
    deltas = "".join(e["delta"] for e in events if e.get("type") == "transcript.text.delta")
    check(final == expected[0] and deltas == expected[0], "streaming", f"{len(events)} events")

    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        texts = list(pool.map(lambda i: text(wav(clips[i % len(clips)]), language=args.language),
                              range(16)))
    check(texts == [expected[i % len(clips)] for i in range(16)], "8 clients at once")

    # A client that leaves must not keep the model busy.
    host = urllib.parse.urlsplit(args.url)
    body = form(wav(long), language=args.language)
    with socket.create_connection((host.hostname, host.port)) as connection:
        connection.sendall(
            f"POST /v1/audio/transcriptions HTTP/1.1\r\nHost: {host.netloc}\r\n"
            f"Content-Type: multipart/form-data; boundary={BOUNDARY}\r\n"
            f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
        time.sleep(0.3)
    start = time.perf_counter()
    again = text(wav(clips[0]), language=args.language)
    check(again == expected[0], "recovers after a client leaves",
          f"next answer after {time.perf_counter() - start:.2f} s")

    print("PASS" if not failures else f"FAIL: {', '.join(failures)}")
    return bool(failures)


if __name__ == "__main__":
    sys.exit(main())
