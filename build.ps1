# Build the Waits desktop app (Built by Dyber) -> dist\Waits\Waits.exe
#   powershell -ExecutionPolicy Bypass -File build.ps1            # build
#   powershell -ExecutionPolicy Bypass -File build.ps1 -Shortcut  # build + Start Menu shortcut
#   powershell -ExecutionPolicy Bypass -File build.ps1 -Zip       # build + dist\Waits-win64.zip
param([switch]$Shortcut, [switch]$Zip)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = ".venv\Scripts\python.exe"
& $py -m pip install -q pyinstaller==6.22.3 pywebview==6.2.1 pillow==13.0.0 pywinpty==3.1.2 anthropic==2.20.0 filelock==4.5.1 "setuptools>=84.1.0"
& $py -m PyInstaller packaging\waits.spec --noconfirm --distpath dist --workpath build\pyinstaller
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }
$exe = Join-Path $PSScriptRoot "dist\Waits\Waits.exe"
Write-Host "Built $exe"
if ($Shortcut) {
  $lnk = Join-Path ([Environment]::GetFolderPath("Programs")) "Waits.lnk"
  $s = (New-Object -ComObject WScript.Shell).CreateShortcut($lnk)
  $s.TargetPath = $exe; $s.WorkingDirectory = Split-Path $exe; $s.IconLocation = "$exe,0"
  $s.Description = "Waits - open-weight lab. Built by Dyber."
  $s.Save()
  Write-Host "Start Menu shortcut: $lnk"
}
# AGPL-3.0: the license and licensing terms ship next to the app
Copy-Item LICENSE, LICENSING.md (Join-Path $PSScriptRoot "dist\Waits") -Force
if ($Zip) {
  Compress-Archive -Path dist\Waits -DestinationPath dist\Waits-win64.zip -Force
  Write-Host "Zipped: dist\Waits-win64.zip"
}
