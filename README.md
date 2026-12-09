# Cohere Transcribe 2 for Gufo, on the NPU

A [Gufo](https://github.com/gufo-org/gufo) extension that runs
[Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0),
a 2B speech recognition model for 14 languages, on the XDNA 2 NPU of AMD
Strix Halo. The GPU stays free for a language model, and two CPU threads are
enough for the rest.

## Results

Korean FLEURS test set: 270 sentences of 12.8 s on average, on a laptop with a
Ryzen AI Max+ PRO 395, Linux, December 8, 2026.

| | Character errors | Time per sentence | CPU time per sentence |
| --- | ---: | ---: | ---: |
| This extension, over HTTP | 1.83% | 0.43 s | 0.50 s |
| transformers (PyTorch), 8 CPU threads | 1.82% | 0.74 s | 5.96 s |

- Times are medians, for one request at a time. The extension's times include
  the upload and audio decoding.
- Gufo was main at dd841376 plus
  [gufo#1793](https://github.com/gufo-org/gufo/pull/1793). Without that pull
  request the median is 0.44 to 0.45 s.
- Loading takes 3 s once the weights are in the page cache. The running server
  takes about 5 GB of memory.

Character errors on the FLEURS test sets of all 14 languages, against
transformers (PyTorch, bf16) on the same recordings:

| Language | Sentences | This extension | PyTorch | Same transcript |
| --- | ---: | ---: | ---: | ---: |
| Korean | 270 | 1.83% | 1.82% | 266 |
| Spanish | 348 | 1.99% | 1.99% | 340 |
| Italian | 346 | 2.09% | 2.09% | 337 |
| German | 347 | 2.52% | 2.52% | 338 |
| Dutch | 251 | 2.54% | 2.53% | 242 |
| Polish | 330 | 2.69% | 2.61% | 316 |
| French | 332 | 2.76% | 2.88% | 322 |
| English | 350 | 3.02% | 3.04% | 335 |
| Japanese | 321 | 3.09% | 3.08% | 310 |
| Portuguese | 349 | 3.19% | 3.18% | 337 |
| Greek | 333 | 3.58% | 3.49% | 310 |
| Arabic | 282 | 3.86% | 3.86% | 278 |
| Vietnamese | 347 | 4.20% | 4.06% | 321 |
| Chinese | 349 | 5.53% | 5.59% | 328 |

Both ran in clean mode with the language given, one recording per sentence.
Only letters and digits count (`tests/fleurs.py`), so a number written in digits
on one side and in words on the other counts as an error. One Arabic file is cut
off in the data set and left out. The median time per sentence was 0.32 to
0.46 s (Arabic not timed).

## Install

With Gufo 0.41.0 or newer:

```sh
gufo extension install https://github.com/mminggmmingg/cohere-transcribe-gufo-extension@v0.1.1
```

To build it into Gufo instead, follow Gufo's [build guide](https://github.com/gufo-org/gufo/blob/main/docs/install.md),
then point a checkout at this repository:

```sh
cmake --preset release -DGUFO_EXTENSION_DIRS=/absolute/path/to/cohere-transcribe-gufo-extension
cmake --build --preset release --target gufo
```

The extension needs Linux, a Strix Halo NPU with the `amdxdna` driver and XRT, and a CPU
with AVX-512 VNNI and BF16. No HIP code is used.

## Use

```sh
gufo model install cohere-transcribe-2
gufo serve asr --model cohere-transcribe-2
curl http://127.0.0.1:8080/v1/audio/transcriptions \
  -F model=cohere-transcribe-2 -F language=ko -F file=@speech.wav
```

`gufo transcribe --model cohere-transcribe-2 --audio speech.wav` transcribes one
file.

| Option | Meaning |
| --- | --- |
| `--clean` | Leave out fillers and repetitions. By default they are transcribed. |
| `--cpu-threads N` | CPU threads that work beside the NPU (default 2) |
| `--npu-weights FILE` | Keep packed weights in this file and free the memory when idle ([below](#weights-from-the-ssd)) |
| `--unload-after SECONDS` | With `--npu-weights`: idle time before the memory is freed (default 300) |

- **Languages:** Arabic, Chinese, Dutch, English, French, German, Greek,
  Italian, Japanese, Korean, Polish, Portuguese, Spanish and Vietnamese. Give
  the language when you know it, above all for recordings under 4 s.
- **Long recordings** are cut at a quiet point after 30 to 35 s, as the
  reference does, and the texts joined. A recording can be up to 30 minutes
  long, over HTTP as with `gufo transcribe`.
- The NPU pins the weights, so the process needs a high `memlock` limit, such as
  `ulimit -l unlimited` (in Docker, `--ulimit memlock=-1`).

## Weights from the SSD

`gufo serve asr` with `--npu-weights FILE` writes the NPU's packed weights to
FILE once (2.6 GB). From then on they go straight from the SSD into memory lent
to the NPU, past the page cache. The encoder starts while they arrive. After
five minutes without a request the server gives the memory back.

This needs a Gufo build with
[gufo#1800](https://github.com/gufo-org/gufo/pull/1800) and
[gufo#1801](https://github.com/gufo-org/gufo/pull/1801), which were merged
after Gufo 0.41.0. With Gufo 0.41.0, use the `main` branch.

| | In memory | `--npu-weights` |
| --- | ---: | ---: |
| Server start | 3.0 s | 0.5 to 0.7 s |
| Memory while in use | about 5.2 GB | about 3.7 GB |
| Memory while idle | about 5.2 GB | about 0.5 GB |
| 10 s recording, server in use | 0.30 s | 0.30 s |
| 10 s recording, first one after idle | 0.30 s | 0.63 s |

The first answer after idle is the median of 15 (0.59 to 0.65 s), on a PCIe 4.0
SSD. All 270 Korean test sentences gave the same text
both ways. Part of the memory saved while in use comes from a Gufo change that
allocates NPU staging buffers only when they are needed.

## How it works

- **Encoder (48 Conformer layers):** every weight matrix runs on the NPU through
  Gufo's `BfpGemm`. Norms, rotary embeddings, attention, gates and depthwise
  convolutions run on the CPU between the products.
- **Decoder (8 layers):** int8 on the CPU with AVX-512 VNNI. The cross-attention
  keys and values of all layers come from one NPU product per recording.
- **Audio and text:** log-mel features, splitting and detokenization in C++, no
  Python.

A 12.8 s sentence spends about 10 ms on features, 250 ms in the encoder and
170 ms in the decoder.

## Limits

- FLEURS is read speech, recorded cleanly. Noisy rooms, telephone audio and
  several speakers were not measured.
- The NPU's bfp16 arithmetic rounds more than the reference, so a word can
  differ from PyTorch's transcript: 4% of the sentences did.
- Text only: no word timestamps, no live transcription, and `prompt` is ignored.
- One recording at a time; further requests wait.
- The smaller Cohere Transcribe 2 Nano is not supported. Windows is untested
  and not declared.
- Gufo's NPU headers are experimental, so a Gufo update can break the build.

## Tests

```sh
cmake --preset cpu-test -DGUFO_EXTENSION_DIRS=/absolute/path/to/cohere-transcribe-gufo-extension
cmake --build --preset cpu-test --target cohere_transcribe_test
ctest --preset cpu-test -R '^cohere_transcribe\.' --output-on-failure
```

Against a running server:

- `tests/http_check.py`: long audio, silence, streaming, concurrency, rejected
  input and cancellation.
- `tests/fleurs.py`: character error rate, time and CPU time on a FLEURS test
  set.

## License and maintainer

MIT, maintained by [mminggmmingg](https://github.com/mminggmmingg). The weights
are Cohere's, under Apache-2.0, and are not part of this repository. This is an
independent project, not affiliated with Cohere or AMD. Written with Claude
Code.
