[CmdletBinding(DefaultParameterSetName='Individual')]
param(
    [Parameter(Mandatory)][string]$Gufo,
    [Parameter(Mandatory)][string]$Store,
    [Parameter(Mandatory)][string]$Models,
    [ValidateRange(1,65535)][int]$Port = 8091,
    [ValidateRange(1,256)][int]$CpuThreads = 2,
    [switch]$Clean,
    [string]$PackedWeights,
    [ValidateRange(0,2147483647)][int]$IdleSeconds = 300,
    [Parameter(ParameterSetName='Individual')][switch]$NpuDecoder,
    [Parameter(ParameterSetName='Fused')][switch]$FusedDecoder,
    [Parameter(ParameterSetName='Attention')][switch]$NpuAttention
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
$previousDecoder = $env:GUFO_COHERE_INT8
try {
    if ($NpuDecoder) { $env:GUFO_COHERE_INT8 = 'npu' }
    if ($NpuAttention) { $env:GUFO_COHERE_INT8 = 'self' }
    if ($FusedDecoder) { $env:GUFO_COHERE_INT8 = 'fused' }
    $env:GUFO_EXTENSIONS_DIR = $storePath
    $env:GUFO_MODELS_DIR = $modelPath
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { throw "Gufo exited with code $LASTEXITCODE." }
} finally {
    $env:GUFO_COHERE_INT8 = $previousDecoder
    $env:GUFO_EXTENSIONS_DIR = $previousStore
    $env:GUFO_MODELS_DIR = $previousModels
}
