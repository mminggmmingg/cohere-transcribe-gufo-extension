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
- Loading takes 3 s once the weights are in the page cache. The server then
  holds about 4.4 GB of memory.

## Build

Follow Gufo's [build guide](https://github.com/gufo-org/gufo/blob/main/docs/install.md),
then point a checkout at this repository:

```sh
cmake --preset release -DGUFO_EXTENSION_DIRS=/absolute/path/to/cohere-transcribe-gufo-extension
cmake --build --preset release --target gufo
```

It needs Linux, a Strix Halo NPU with the `amdxdna` driver and XRT, and a CPU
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

- **Languages:** Arabic, Chinese, Dutch, English, French, German, Greek,
  Italian, Japanese, Korean, Polish, Portuguese, Spanish and Vietnamese. Give
  the language when you know it, above all for recordings under 4 s.
- **Long recordings** are cut at a quiet point after 30 to 35 s, as the
  reference does, and the texts joined.
- The NPU pins the weights, so the process needs a high `memlock` limit, such as
  `ulimit -l unlimited` (in Docker, `--ulimit memlock=-1`).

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

- Accuracy is measured on Korean only. English and Japanese were tried on a few
  recordings; the other languages were not tried.
- The NPU's bfp16 arithmetic rounds more than the reference, so a word can
  differ from PyTorch's transcript.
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
