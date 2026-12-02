# clean_zip.ps1
# Generates Miniproject_Final.zip excluding .git/, __pycache__/, .pytest_cache/, .vscode/, package.json, and docs/VIVA_AND_BENCHMARK_NOTES.md

$ProgressPreference = 'SilentlyContinue'
$root = $PSScriptRoot
if (-not $root) { $root = (Get-Location).Path }

$destZip = Join-Path $root "Miniproject_Final.zip"
if (Test-Path $destZip) {
    Remove-Item $destZip -Force
}

$tempStage = Join-Path ([System.IO.Path]::GetTempPath()) "Miniproject_Stage_$([System.Guid]::NewGuid().ToString('N'))"
New-Item -ItemType Directory -Path $tempStage -Force | Out-Null

try {
    Write-Host "[clean_zip] Staging clean workspace files..." -ForegroundColor Cyan
    # robocopy exits with codes 0-7 on success (files copied)
    & robocopy $root $tempStage /E /XD .git __pycache__ .pytest_cache .vscode /XF package.json VIVA_AND_BENCHMARK_NOTES.md *.zip *.pyc *~
    $robocopyExit = $LASTEXITCODE
    if ($robocopyExit -ge 8) {
        Write-Error "Robocopy encountered an error (Exit Code: $robocopyExit)"
        exit $robocopyExit
    }

    # Double-check removal of docs/VIVA_AND_BENCHMARK_NOTES.md if present
    $vivaNotes = Join-Path $tempStage "docs\VIVA_AND_BENCHMARK_NOTES.md"
    if (Test-Path $vivaNotes) {
        Remove-Item $vivaNotes -Force
    }

    Write-Host "[clean_zip] Compressing into Miniproject_Final.zip..." -ForegroundColor Cyan
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::CreateFromDirectory($tempStage, $destZip, [System.IO.Compression.CompressionLevel]::Optimal, $false)

    $fileInfo = Get-Item $destZip
    $sizeMB = $fileInfo.Length / 1MB
    Write-Host "[clean_zip] SUCCESS: Created $($fileInfo.FullName) ($('{0:N2}' -f $sizeMB) MB)" -ForegroundColor Green
}
finally {
    if (Test-Path $tempStage) {
        Remove-Item -Recurse -Force $tempStage -ErrorAction SilentlyContinue
    }
}
