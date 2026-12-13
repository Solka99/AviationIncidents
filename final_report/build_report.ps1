# Build final_report/report.pdf from report.tex and remove LaTeX auxiliary files.
$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$texFile = "report.tex"
$auxExtensions = @(".aux", ".log", ".out", ".toc", ".fls", ".fdb_latexmk", ".synctex.gz")

$pdflatex = (Get-Command pdflatex -ErrorAction SilentlyContinue).Source
if (-not $pdflatex) {
    $fallback = "C:\texlive\2025\bin\windows\pdflatex.exe"
    if (Test-Path $fallback) {
        $pdflatex = $fallback
    } else {
        Write-Error "pdflatex not found in PATH or at $fallback."
        exit 1
    }
}

Push-Location $scriptDir
try {
    for ($pass = 1; $pass -le 3; $pass++) {
        Write-Host "Running pdflatex pass $pass/3..."
        & $pdflatex -interaction=nonstopmode -halt-on-error $texFile | Out-Null
        if ($LASTEXITCODE -ne 0) {
            Write-Error "pdflatex failed on pass $pass. Keeping report.log for inspection."
            exit $LASTEXITCODE
        }
    }

    $baseName = [System.IO.Path]::GetFileNameWithoutExtension($texFile)
    foreach ($ext in $auxExtensions) {
        $auxPath = Join-Path $scriptDir ($baseName + $ext)
        if (Test-Path $auxPath) {
            Remove-Item -Force $auxPath
        }
    }

    $pdfPath = Join-Path $scriptDir ($baseName + ".pdf")
    if (Test-Path $pdfPath) {
        $sizeKb = [Math]::Round((Get-Item $pdfPath).Length / 1KB, 1)
        Write-Host "Built $pdfPath ($sizeKb KB) and cleaned auxiliary files."
    } else {
        Write-Error "Expected output file $pdfPath was not created."
        exit 1
    }
} finally {
    Pop-Location
}
