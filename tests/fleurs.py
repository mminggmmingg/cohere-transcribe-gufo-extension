#!/usr/bin/env python3
"""Character error rate, time and CPU time of a running server on a FLEURS test split.

  python3 tests/fleurs.py --url http://127.0.0.1:8080 --tsv test.tsv --audio test --language ko [--pid PID]

FLEURS (google/fleurs on Hugging Face) ships data/<locale>/test.tsv and
audio/test.tar.gz. Each sentence is used once. Only letters and digits are
compared, in lower case, without what the transcript puts in parentheses.
--pid names the server process, for its CPU time. Standard library only.
"""

import argparse
import csv
import json
import pathlib
import re
import statistics
import time
import unicodedata
import urllib.request
import os


def normalize(text):
    text = unicodedata.normalize("NFC", re.sub(r"\([^)]*\)", "", text)).lower()
    return "".join(c for c in text if unicodedata.category(c)[0] in "LN")


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + (x != y)))
    return row[-1]


def transcribe(url, language, path):
    boundary = "fleurs-7d1c"
    fields = {"model": "cohere-transcribe-2", "language": language}
    body = "".join(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'
        for k, v in fields.items())
    body += (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
             f'filename="audio.wav"\r\nContent-Type: audio/wav\r\n\r\n')
    request = urllib.request.Request(
        url + "/v1/audio/transcriptions",
        data=body.encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode(),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(request) as response:
        return json.load(response)["text"]


def cpu_seconds(pid):
    fields = pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--tsv", type=pathlib.Path, required=True)
    parser.add_argument("--audio", type=pathlib.Path, required=True)
    parser.add_argument("--language", required=True)
    parser.add_argument("--pid", type=int)
    parser.add_argument("--output", type=pathlib.Path, help="write the transcripts as JSON")
    args = parser.parse_args()

    clips = {}
    with args.tsv.open(encoding="utf-8") as file:
        for row in csv.reader(file, delimiter="\t", quoting=csv.QUOTE_NONE):
            clips.setdefault(row[0], (args.audio / row[1], row[2]))
    clips = list(clips.values())
    for path, _ in clips[:10]:  # warm up
        transcribe(args.url, args.language, path)

    errors = characters = 0
    times, texts = [], []
    cpu = cpu_seconds(args.pid) if args.pid else 0
    for path, reference in clips:
        start = time.perf_counter()
        text = transcribe(args.url, args.language, path)
        times.append(time.perf_counter() - start)
        texts.append(text)
        reference = normalize(reference)
        errors += distance(reference, normalize(text))
        characters += len(reference)
    line = (f"{len(clips)} sentences: {errors / characters:.2%} character errors, "
            f"median {statistics.median(times) * 1000:.0f} ms, "
            f"mean {statistics.mean(times) * 1000:.0f} ms")
    if args.pid:
        line += f", {(cpu_seconds(args.pid) - cpu) / len(clips):.2f} s of CPU time each"
    print(line)
    if args.output:
        args.output.write_text(json.dumps(texts, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
