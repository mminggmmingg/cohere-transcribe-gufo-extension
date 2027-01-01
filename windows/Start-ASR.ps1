[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Gufo,
    [Parameter(Mandatory)][string]$Store,
    [Parameter(Mandatory)][string]$Models,
    [ValidateRange(1,65535)][int]$Port = 8091,
    [ValidateRange(1,256)][int]$CpuThreads = 2,
    [switch]$Clean,
    [string]$PackedWeights,
    [ValidateRange(0,2147483647)][int]$IdleSeconds = 300
)

$ErrorActionPreference = 'Stop'
$exe = (Resolve-Path -LiteralPath $Gufo).Path
$storePath = (Resolve-Path -LiteralPath $Store).Path
$modelPath = (Resolve-Path -LiteralPath $Models).Path
$arguments = @(
    'serve', '--host', '127.0.0.1', '--port', $Port, 'asr',
    '--model', 'cohere-transcribe-2', '--cpu-threads', $CpuThreads
)
if ($Clean) { $arguments += '--clean' }
if ($PackedWeights) {
    $arguments += @('--npu-weights', [IO.Path]::GetFullPath($PackedWeights),
                    '--unload-after', $IdleSeconds)
}
$previousStore = $env:GUFO_EXTENSIONS_DIR
$previousModels = $env:GUFO_MODELS_DIR
try {
    $env:GUFO_EXTENSIONS_DIR = $storePath
    $env:GUFO_MODELS_DIR = $modelPath
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { throw "Gufo exited with code $LASTEXITCODE." }
} finally {
    $env:GUFO_EXTENSIONS_DIR = $previousStore
    $env:GUFO_MODELS_DIR = $previousModels
}
