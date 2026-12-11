# Add a Start Menu shortcut for the built Waits.exe (Built by Dyber).
#   powershell -ExecutionPolicy Bypass -File packaging\add-shortcut.ps1
$exe = Join-Path (Split-Path $PSScriptRoot) "dist\Waits\Waits.exe"
if (-not (Test-Path $exe)) { throw "Build first: $exe not found" }
$lnk = Join-Path ([Environment]::GetFolderPath("Programs")) "Waits.lnk"
$s = (New-Object -ComObject WScript.Shell).CreateShortcut($lnk)
$s.TargetPath = $exe
$s.WorkingDirectory = Split-Path $exe
$s.IconLocation = "$exe,0"
$s.Description = "Waits - open-weight lab. Built by Dyber."
$s.Save()
Write-Host "Start Menu shortcut: $lnk -> $exe"
