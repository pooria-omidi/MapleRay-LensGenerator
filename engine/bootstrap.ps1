# Windows x64, first run. All managed files live inside the repository.
[CmdletBinding()]
param([switch]$PrepareOnly)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $root
$state = Join-Path $root '.runtime'
$uv = Join-Path $state 'uv.exe'
$wheel = Join-Path $state 'uv.whl'
$wheelUri = 'https://files.pythonhosted.org/packages/bf/58/06a44d31faa6c149eb8ff52b5f8788a1a7ab49a99600d648c49c96d0f53d/uv-0.14.0-py3-none-win_amd64.whl'
$wheelHash = 'bf2aa77b0798ddc74520593c4a89f37deca603761eec08a792587a934f42ecb3'
$uvHash = '6f6a56ca3972fb9cee588969bb47ae8578c8a19e484eb3cb6bea3aeaca8f4646'
$python = Join-Path $root '.venv\Scripts\python.exe'
$env:PYTHONPATH = ''
$env:PYTHONHOME = ''
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:UV_NO_CONFIG = '1'
$env:UV_NO_CACHE = '1'
$env:UV_CACHE_DIR = Join-Path $state 'cache'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $state 'python'
$env:UV_PYTHON_BIN_DIR = Join-Path $state 'bin'
$env:UV_HTTP_TIMEOUT = '180'
$env:UV_LINK_MODE = 'copy'
$env:UV_INDEX_URL = ''
$env:UV_EXTRA_INDEX_URL = ''
$env:UV_DEFAULT_INDEX = 'https://pypi.org/simple'
if (-not [Environment]::Is64BitOperatingSystem) { throw 'Lens Generator requires Windows x64.' }
if (-not (Test-Path -LiteralPath $state)) { New-Item -ItemType Directory -Path $state | Out-Null }
$env:TEMP = $state
$env:TMP = $state

if (-not (Test-Path -LiteralPath $uv -PathType Leaf)) {
    Write-Host 'Lens Generator | First run'
    Write-Host 'Preparing a private Python and building the search and tracing kernels.'
    Write-Host 'This needs internet access once. No administrator rights or system changes are required.'
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    if (-not (Test-Path -LiteralPath $wheel) -or (Get-FileHash -LiteralPath $wheel -Algorithm SHA256).Hash -ne $wheelHash) {
        Write-Host 'Downloading uv 0.14.0 from PyPI...'
        Invoke-WebRequest -UseBasicParsing -Uri $wheelUri -OutFile $wheel -TimeoutSec 300
    }
    if ((Get-FileHash -LiteralPath $wheel -Algorithm SHA256).Hash -ne $wheelHash) {
        throw 'Download verification failed. Please retry with a trusted internet connection.'
    }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = [IO.Compression.ZipFile]::OpenRead($wheel)
    try {
        $entry = $zip.GetEntry('uv-0.14.0.data/scripts/uv.exe')
        if (-not $entry) { throw 'Invalid uv archive.' }
        [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $uv, $false)
    } finally { $zip.Dispose() }
}
if ((Get-FileHash -LiteralPath $uv -Algorithm SHA256).Hash -ne $uvHash) {
    throw 'The local uv executable failed verification. Restore .runtime from a trusted installation.'
}
$create = -not (Test-Path -LiteralPath $python -PathType Leaf)
if (-not $create) {
    & $python -I -B -c 'import sys; sys.exit(sys.version_info[:2] != (3,12))'
    $create = $LASTEXITCODE -ne 0
}
if ($create) {
    & $uv venv --managed-python --no-project --allow-existing --python cpython-3.12 .venv
    if ($LASTEXITCODE -ne 0) { throw 'Private Python setup failed. Check the network and retry.' }
}
& $python -I -X utf8 -B -u engine\components.py desktop
if ($LASTEXITCODE -ne 0) { throw 'Lens Generator setup failed. See DEPENDENCIES.md for recovery steps.' }
if (-not $PrepareOnly) {
    Start-Process -FilePath (Join-Path $root '.venv\Scripts\pythonw.exe') -WorkingDirectory $root -ArgumentList '-B -X utf8 app\start.pyw'
}
