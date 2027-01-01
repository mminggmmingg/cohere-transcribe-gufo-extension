# Cohere Transcribe 2 on Windows x64

The Windows extension uses Gufo's public extension targets and experimental
NPU headers. The encoder and the decoder's cross-attention projection still
use `BfpGemm` on XDNA 2. The CPU kernels require AVX-512, including VNNI and
BF16. The published Windows measurements use Gufo v0.45.0 on Strix Halo.

## Install from source

Use the Extension SDK that was built alongside your Gufo executable, if
available. Set `GUFO_SDK_DIR` to its path when the SDK is installed separately,
then run `gufo extension install <path-to-this-checkout>` from the matching
build environment.

For the official [Gufo v0.45.0 Windows x64 release ZIP](https://github.com/gufo-org/gufo/releases/tag/v0.45.0),
this repository provides a release-specific build script. You need:

- The complete Windows ZIP, including the DLLs and the `npu\bfpgemm` designs.
  The ZIP SHA-256 is `1d8f2193460ba5c84a8084939678a6407b8c58aff5b09f45ad4773dcd93ebcec`.
- The AMD NPU driver, which supplies the XRT runtime.
- PowerShell 7, Git, Visual Studio 2022 Build Tools with x64 C++ and Windows
  SDK, CMake 3.29 or newer, and Ninja.
- TheRock 10.1.0 for gfx1151. See the [Gufo Windows build guide](https://github.com/gufo-org/gufo/blob/v0.45.0/BUILD-WINDOWS.md)
  for the SDK download and its SHA-256.

From the root of this extension checkout:

```powershell
$gufo = 'C:\Gufo-Cohere\gufo\gufo.exe'
$env:GUFO_EXTENSIONS_DIR = 'C:\Gufo-Cohere\extensions'
$env:GUFO_MODELS_DIR = 'C:\Gufo-Cohere\models'
git clone --branch v0.45.0 --depth 1 https://github.com/gufo-org/gufo.git C:\Gufo-Cohere\gufo-source
& .\windows\Install-ReleaseModule.ps1 -Gufo $gufo `
    -GufoSource C:\Gufo-Cohere\gufo-source -TheRock C:\Gufo-Cohere\therock `
    -Store $env:GUFO_EXTENSIONS_DIR -BuildKit C:\Gufo-Cohere\module-kit
& $gufo diagnose --section npu
& $gufo model install cohere-transcribe-2
& $gufo model verify cohere-transcribe-2
& $gufo transcribe --model cohere-transcribe-2 --audio '.\recording.wav' --language de --clean
```

The v0.45.0 Windows ZIP ships without an Extension SDK. The script checks
the EXE hash, the Gufo source revision and the TheRock compiler. It builds
an import library from the release EXE's exports and uses Gufo's own CMake
module generation and `gufo extension install`. Other releases need their
own matching SDK or equivalent verified build environment. The model
download follows [models.lock.json](../models.lock.json). To reinstall or
remove the extension, use `gufo extension remove cohere_transcribe` in the
intended store.

To build the extension into Gufo, use Gufo's Windows build instructions and
configure with `-DGUFO_EXTENSIONS_FROM_LOCK=OFF` and
`-DGUFO_EXTENSION_DIRS=<absolute-path-to-this-checkout>`.

## Serve over HTTP

```powershell
& .\windows\Start-ASR.ps1 -Gufo $gufo -Store $env:GUFO_EXTENSIONS_DIR `
    -Models $env:GUFO_MODELS_DIR -Port 8091 -Clean `
    -PackedWeights 'C:\Gufo-Cohere\cache\packed.bin' -IdleSeconds 300
```

The helper runs in the foreground on `127.0.0.1`. Press Ctrl+C to stop the
server. `-Clean` omits fillers and repetitions. The first start with
`-PackedWeights` writes a roughly 2.64 GB cache. Windows reads this file
through buffered, positional I/O into NPU-visible memory. The two NPU
arenas are freed after the idle timeout and reloaded on the next request.
Omit `-PackedWeights` to keep the NPU weights in memory.

From a second terminal:

```powershell
curl.exe --fail-with-body http://127.0.0.1:8091/ready
curl.exe --fail-with-body http://127.0.0.1:8091/v1/audio/transcriptions `
    -F 'model=cohere-transcribe-2' -F 'language=de' -F 'file=@recording.wav'
```

For an NPU trace, set `GUFO_NPU_PROFILE=1` in the process environment and
capture stderr from a CLI transcription. The `bfpgemm` records show device
dispatch timings. Gufo v0.45.0 uses the generic `native-hip` label in its
ASR JSON, including for this NPU provider.

## Test and reproduce the Windows results

In the pinned Gufo source checkout, set the toolchain paths from the Gufo
Windows build guide. Build and run the host test:

```powershell
.\tools\windows\vs-env.cmd cmake --preset windows-cpu-test `
    -DGUFO_EXTENSIONS=cohere_transcribe `
    -DGUFO_EXTENSION_DIRS=C:/Gufo-Cohere/cohere-extension `
    -DXRT_DIR=C:/Gufo-Cohere/xrt/xrt_sdk/xrt/share/cmake/XRT
.\tools\windows\vs-env.cmd cmake --build --preset windows-cpu-test --target cohere_transcribe_test
.\tools\windows\vs-env.cmd ctest --preset windows-cpu-ci -R cohere_transcribe --output-on-failure --no-tests=error
```

From the extension checkout, run the Windows integration harness with
16 kHz, mono, PCM16 speech clips in German and English:

```powershell
python -X utf8 tests/windows_validation.py --gufo $gufo --store $env:GUFO_EXTENSIONS_DIR `
    --model cohere-transcribe-2 --de .\de.wav --en .\en.wav --output .\qualification
```

The harness starts and stops its own loopback server and records HTTP
latency, process memory, handles and CPU time. It covers the HTTP regression
suite, 100 serial requests, packed/unpacked transcript parity, rebuilds
after truncated or stale cache files, and ten idle/reload cycles.

For quality, pass `--fleurs <directory>`. Use [FLEURS](https://huggingface.co/datasets/google/fleurs)
at revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd` and arrange each
`de_de` and `en_us` directory with `test.tsv` and the unpacked `test`
directory from `audio/test.tar.gz`. The harness uses `tests/fleurs.py` with
explicit languages and clean mode.

The [Windows benchmark file](../benchmarks.json) records the release build,
host and commands. The measured clip used Microsoft Hedda Desktop at
16 kHz, mono, PCM16, saying “Morgen fahren wir mit dem Zug nach Köln. Über
die Brücke gehen wir zu Fuß.” It was repeated and cut at exactly 10 s.
There were three warm-ups and 30 sequential JSON requests in each weight
mode. Concurrent streaming data used one warm-up burst and three measured
bursts at each concurrency. Each burst submitted identical requests at once.
Start-up times run from process launch to `/ready` with the OS file cache
left in place. The existing LLM service was resident, with no scheduled
LLM load during these ASR benchmark runs.

| Mode | Median HTTP latency | p95 |
| --- | ---: | ---: |
| In-memory weights | 0.462 s | 0.563 s |
| Existing packed file | 0.446 s | 0.492 s |
| First request after idle unload (5 runs) | 0.807 s | 0.832 s |

FLEURS character error rates were 2.52% on 347 German clips and 3.01% on
350 English clips. These are aggregate Windows results. For an optional
paired test against an existing local LLM gateway, use
`tests/windows_coexistence.py` with the same path arguments except `--en`.
Its gateway port and model alias default to `8090` and `local-coder`.
