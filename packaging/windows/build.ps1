param([string]$Python = 'python', [string]$ISCC = 'C:\Program Files\Inno Setup 7\ISCC.exe')
$ErrorActionPreference = 'Stop'
Set-Location (Resolve-Path (Join-Path $PSScriptRoot '..\..'))
New-Item -ItemType Directory -Force release | Out-Null
function CheckExit { if ($LASTEXITCODE -ne 0) { throw "Command failed: $LASTEXITCODE" } }
& $Python -B -m unittest discover -s tests -p test_display_config.py -v
CheckExit
& $Python -B -m unittest discover -s tests -p test_packaging.py -v
CheckExit
& $Python packaging/windows/make_icon.py
CheckExit
& $Python -m PyInstaller --noconfirm --distpath dist --workpath build packaging/windows/VinylStudio.spec
CheckExit
$report = Join-Path (Resolve-Path release) 'frozen-smoke.json'
$process = Start-Process -FilePath (Resolve-Path 'dist/VinylStudio/VinylStudio.exe') -ArgumentList '--self-test', ('"' + $report + '"') -WindowStyle Hidden -Wait -PassThru
if ($process.ExitCode -ne 0 -or (Get-Content $report -Raw | ConvertFrom-Json).status -ne 'passed') { throw 'Packaged smoke test failed' }
& $ISCC packaging/windows/installer.iss
CheckExit
$installer = Get-Item release/VinylStudio-Setup-v1.0.0-x64.exe
$checksum = (Get-FileHash $installer -Algorithm SHA256).Hash.ToLower()
"$checksum  $($installer.Name)" | Set-Content -Encoding ascii ($installer.FullName + '.sha256')
