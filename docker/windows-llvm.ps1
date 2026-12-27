# Process-local LLVM for Dr.Jit, Windows x64. No machine PATH updates.
param([string] $Environment = ".venv")
$ErrorActionPreference = "Stop"
$bin = (Resolve-Path -LiteralPath (Join-Path $Environment 'Scripts')).Path
$dst = Join-Path $bin 'LLVM-C.dll'
$hash = "74287180ec1bed01aaafb9ba00424e4cc0d5140cefa080e11be88f84f5b34463"
if (-not (Test-Path -LiteralPath $dst)) {
    $package = Join-Path $bin 'llvm-22.1.8.nupkg'
    Invoke-WebRequest 'https://api.nuget.org/v3-flatcontainer/libllvm.runtime.win-x64/22.1.8/libllvm.runtime.win-x64.22.1.8.nupkg' -OutFile $package
    if ((Get-FileHash $package).Hash -ne 'f20e6e2650fae840e2fee44ed234513de4a1c424c57929fb262a286567982864') { throw "Unexpected NuGet package" }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = [System.IO.Compression.ZipFile]::OpenRead($package)
    try {
        [System.IO.Compression.ZipFileExtensions]::ExtractToFile($zip.GetEntry('runtimes/win-x64/native/LLVM-C.dll'),$dst)
    } finally { $zip.Dispose() }
}
if ((Get-FileHash $dst).Hash -ne $hash) { throw "Unexpected LLVM-C.dll" }
$env:DRJIT_LIBLLVM_PATH=$dst
