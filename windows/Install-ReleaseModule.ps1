[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Gufo,
    [Parameter(Mandatory)][string]$GufoSource,
    [Parameter(Mandatory)][string]$TheRock,
    [Parameter(Mandatory)][string]$Store,
    [Parameter(Mandatory)][string]$BuildKit
)

$ErrorActionPreference = 'Stop'
$exe = (Resolve-Path -LiteralPath $Gufo).Path
$source = (Resolve-Path -LiteralPath $GufoSource).Path
$tools = Join-Path (Resolve-Path -LiteralPath $TheRock).Path 'lib/llvm/bin'
$kit = [IO.Path]::GetFullPath($BuildKit)
$storePath = [IO.Path]::GetFullPath($Store)

if ((Get-FileHash -LiteralPath $exe).Hash -ne
    'd864fc35efa263c26e0b021d7c233e7a4f38343f344892be6e87c88aace822ac') {
    throw 'Expected gufo.exe from the official v0.45.0 Windows x86-64 ZIP.'
}
$revision = & git -C $source rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $revision -ne '3b440f2445c2901626220821dc0f0ebb7b6a52c1') {
    throw 'Expected a Gufo source checkout at v0.45.0.'
}
& git -C $source diff --quiet HEAD -- cmake include src
if ($LASTEXITCODE -ne 0) { throw 'Gufo SDK sources must match the pinned commit.' }
$compiler = Join-Path $tools 'clang-cl.exe'
$version = & $compiler --version
if ($LASTEXITCODE -ne 0 -or
    $version[0] -notmatch 'd6f6cb691863e9258034ab48c1dfce21689d5606') {
    throw 'Expected clang-cl from the pinned TheRock 10.1.0 gfx1151 SDK.'
}

New-Item -ItemType Directory -Force -Path $kit | Out-Null
foreach ($file in 'CMakeLists.txt', 'extensions.lock') {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $file) -Destination $kit
}

# Stage the public headers and their audited transitive closure as the
# upstream SDK does. The extension sees only the SDK include directory.
$surface = Get-Content -LiteralPath (Join-Path $source 'include/gufo/ext/SURFACE')
foreach ($header in $surface) {
    if ($header -notmatch '^(include/|src/)') { continue }
    $staged = Join-Path $kit ($header -replace '^src/', 'include/gufo/ext/internal/')
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $staged) | Out-Null
    $content = [IO.File]::ReadAllText((Join-Path $source $header))
    $content = $content -creplace '(#[ \t]*include[ \t]*")src/', '${1}gufo/ext/internal/'
    [IO.File]::WriteAllText($staged, $content)
}

# Make an import library from the release PE exports. Mark exports outside
# executable sections as DATA so the linker cannot use code thunks for them.
$dump = (& (Join-Path $tools 'llvm-readobj.exe') --sections --coff-exports $exe) -join "`n"
if ($LASTEXITCODE -ne 0) { throw 'Cannot read Gufo PE exports.' }
$code = foreach ($section in [regex]::Matches($dump, '(?s)  Section \{(.*?)\n  \}')) {
    $body = $section.Groups[1].Value
    if ($body -match 'IMAGE_SCN_MEM_EXECUTE' -and
        $body -match 'VirtualSize: 0x([0-9A-Fa-f]+)\s+VirtualAddress: 0x([0-9A-Fa-f]+)') {
        $start = [Convert]::ToInt64($Matches[2], 16)
        @{ Start = $start; End = $start + [Convert]::ToInt64($Matches[1], 16) }
    }
}
if (!$code) { throw 'Gufo executable sections were not found.' }
$exports = foreach ($entry in [regex]::Matches(
    $dump, '(?m)^  Name: (\S+)\s+RVA: 0x([0-9A-Fa-f]+)$')) {
    $symbol = $entry.Groups[1].Value
    $address = [Convert]::ToInt64($entry.Groups[2].Value, 16)
    if ($address -eq 0) { continue }
    $isCode = $code | Where-Object { $address -ge $_.Start -and $address -lt $_.End }
    if ($isCode) { $symbol } else { "$symbol DATA" }
}
if (!$exports) { throw 'Gufo has no named PE exports.' }
$definition = Join-Path $kit 'gufo.def'
@('LIBRARY gufo.exe', 'EXPORTS') + $exports | Set-Content -LiteralPath $definition -Encoding Ascii
& (Join-Path $tools 'llvm-dlltool.exe') -m i386:x86-64 -d $definition -l (Join-Path $kit 'gufo.lib')
if ($LASTEXITCODE -ne 0) { throw 'Cannot generate the Gufo import library.' }

$source = $source.Replace('\', '/')
$exe = $exe.Replace('\', '/')
$compiler = $compiler.Replace('\', '/')
@"
set(GUFO_SOURCE [==[$source]==] CACHE PATH "")
set(GUFO_RELEASE_HOST [==[$exe]==] CACHE FILEPATH "")
set(CMAKE_CXX_COMPILER [==[$compiler]==] CACHE FILEPATH "")
set(CMAKE_BUILD_TYPE Release CACHE STRING "")
"@ | Set-Content -LiteralPath (Join-Path $kit 'profile.cmake') -Encoding utf8

@{
    schema = 1
    build_id = 'ea4f5519f079789ec28616fb5806ad0ee81ede197dd24bb352d7ec23af11b274'
    generator = 'Ninja'
    compilers = @{ cxx = $compiler }
    host_extensions = @()
} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $kit 'sdk.json') -Encoding utf8

$extension = Split-Path -Parent $PSScriptRoot
$previousStore = $env:GUFO_EXTENSIONS_DIR
$previousSdk = $env:GUFO_SDK_DIR
try {
    $env:GUFO_EXTENSIONS_DIR = $storePath
    $env:GUFO_SDK_DIR = $kit
    & (Join-Path $source 'tools/windows/vs-env.cmd') $exe extension install --yes $extension
    if ($LASTEXITCODE -ne 0) { throw "Gufo extension install failed ($LASTEXITCODE)." }
} finally {
    $env:GUFO_EXTENSIONS_DIR = $previousStore
    $env:GUFO_SDK_DIR = $previousSdk
}
