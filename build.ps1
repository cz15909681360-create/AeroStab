param(
    [string]$PythonExe = (Join-Path $PSScriptRoot '.venv\Scripts\python.exe')
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYINSTALLER_CONFIG_DIR = Join-Path $PSScriptRoot 'temp\pyinstaller-cache'
$env:PYTHONUTF8 = '1'
if (!(Test-Path -LiteralPath $PythonExe -PathType Leaf)) { throw 'Python environment missing. See README.md.' }
$ff = (Get-Command ffmpeg.exe -CommandType Application | Select-Object -First 1).Source
$dist = Join-Path $PSScriptRoot 'outputs\v1.3.1'
$app = Join-Path $dist 'AeroStab'
if (Test-Path -LiteralPath $app) { throw "Build target already exists: $app" }

$options = @(
    '--onedir', '--windowed', '--name', 'AeroStab',
    '--distpath', $dist, '--workpath', 'temp/build', '--specpath', 'temp', '--paths', 'src',
    '--add-data', "$PSScriptRoot\assets;assets", '--add-binary', "$ff;.",
    '--version-file', (Join-Path $PSScriptRoot 'tools\version.txt')
)
foreach ($name in @('matplotlib','IPython','torch','pandas','sklearn','pytest','PyQt5','PyQt6','tkinter','jupyter','numba','sympy','scipy')) {
    $options += @('--exclude-module', $name)
}
& $PythonExe -m PyInstaller @options src/app.py
if ($LASTEXITCODE) { throw 'Build failed' }
& $PythonExe tools/bright_sky.py (Join-Path $app 'LUT')
if ($LASTEXITCODE) { throw 'LUT generation failed' }
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'README.md') -Destination $app
Write-Output "Build complete: $app"
