<#
.SYNOPSIS
    Packages final project deliverables into deliverables/adm-solarz-wozniak-wrona.zip.
.DESCRIPTION
    Creates a submission archive compliant with the course guidelines containing:
      - slides.pdf
      - report.pdf
      - repo.zip (generated directly via `git archive --format=zip ... main`)
.PARAMETER Ref
    Git branch/ref to archive into repo.zip (default: main).
.PARAMETER SlidesPath
    Optional explicit path to the exported slides PDF. By default uses
    final_report/materials/slides.pdf (or deliverables/slides.pdf if newer).
.PARAMETER RebuildReport
    If set, runs final_report/build_report.ps1 before packaging.
#>
[CmdletBinding()]
param(
    [string]$Ref = "main",
    [string]$SlidesPath = "",
    [switch]$RebuildReport
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$DeliverablesDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $DeliverablesDir
$ArchiveName = "adm-solarz-wozniak-wrona.zip"

$ReportSrc = Join-Path $RepoRoot "final_report\report.pdf"
$DefaultSlidesSrc = Join-Path $RepoRoot "final_report\materials\slides.pdf"

$OutReport = Join-Path $DeliverablesDir "report.pdf"
$OutSlides = Join-Path $DeliverablesDir "slides.pdf"
$OutRepoZip = Join-Path $DeliverablesDir "repo.zip"
$OutFinalZip = Join-Path $DeliverablesDir $ArchiveName

Push-Location $RepoRoot
try {
    if ($RebuildReport) {
        Write-Host "[1/4] Rebuilding report.pdf via final_report\build_report.ps1..."
        & (Join-Path $RepoRoot "final_report\build_report.ps1")
        if ($LASTEXITCODE -ne 0) {
            throw "Report build failed with exit code $LASTEXITCODE."
        }
    }

    if (-not (Test-Path $ReportSrc)) {
        throw "Missing compiled report: $ReportSrc. Run .\final_report\build_report.ps1 first."
    }

    # Resolve slides.pdf source
    if ($SlidesPath -ne "") {
        $ResolvedSlides = (Resolve-Path $SlidesPath).Path
        Copy-Item -Path $ResolvedSlides -Destination $OutSlides -Force
        Write-Host "[Info] Using slides from parameter: $ResolvedSlides"
    } elseif ((Test-Path $OutSlides) -and (Test-Path $DefaultSlidesSrc) -and ((Get-Item $OutSlides).LastWriteTimeUtc -gt (Get-Item $DefaultSlidesSrc).LastWriteTimeUtc)) {
        Write-Host "[Info] Using newer deliverables\slides.pdf already present in deliverables\."
    } elseif (Test-Path $DefaultSlidesSrc) {
        Copy-Item -Path $DefaultSlidesSrc -Destination $OutSlides -Force
        Write-Host "[Info] Copied slides from: $DefaultSlidesSrc"
    } elseif (Test-Path $OutSlides) {
        Write-Host "[Info] Using existing deliverables\slides.pdf."
    } else {
        throw "Missing slides PDF. Export Google Slides to final_report\materials\slides.pdf or deliverables\slides.pdf."
    }

    # Copy compiled report
    Copy-Item -Path $ReportSrc -Destination $OutReport -Force
    Write-Host "[Info] Copied report from: $ReportSrc"

    # Warn if tracked files have uncommitted changes (git archive reads committed tree)
    $DirtyTracked = git status --porcelain --untracked-files=no
    if ($DirtyTracked) {
        Write-Warning "Uncommitted changes detected in tracked files. 'git archive $Ref' only archives committed changes."
    }

    # Generate clean repo.zip from git archive
    Write-Host "[2/4] Generating repo.zip from git ref '$Ref'..."
    if (Test-Path $OutRepoZip) { Remove-Item -Path $OutRepoZip -Force }
    git archive --format=zip --output $OutRepoZip $Ref
    if ($LASTEXITCODE -ne 0) {
        throw "git archive failed with exit code $LASTEXITCODE."
    }

    # Package final submission ZIP with strictly 3 root files
    Write-Host "[3/4] Creating $ArchiveName..."
    if (Test-Path $OutFinalZip) { Remove-Item -Path $OutFinalZip -Force }
    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $Zip = [System.IO.Compression.ZipFile]::Open($OutFinalZip, [System.IO.Compression.ZipArchiveMode]::Create)
    try {
        foreach ($FilePath in @($OutSlides, $OutReport, $OutRepoZip)) {
            $EntryName = Split-Path -Leaf $FilePath
            # Store already-compressed archives/PDFs cleanly with optimal compression
            [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
                $Zip, $FilePath, $EntryName, [System.IO.Compression.CompressionLevel]::Optimal
            ) | Out-Null
        }
    } finally {
        $Zip.Dispose()
    }

    # Verify final archive contents
    Write-Host "[4/4] Verifying $ArchiveName contents..."
    $ReadZip = [System.IO.Compression.ZipFile]::OpenRead($OutFinalZip)
    try {
        $Entries = $ReadZip.Entries
        foreach ($e in $Entries) {
            "{0,-20} {1,8:N2} MB (compressed: {2,8:N2} MB)" -f $e.FullName, ($e.Length / 1MB), ($e.CompressedLength / 1MB) | Write-Host
        }
    } finally {
        $ReadZip.Dispose()
    }

    $FinalSizeMB = (Get-Item $OutFinalZip).Length / 1MB
    Write-Host ("`nSuccess: {0} ({1:N2} MB)" -f $OutFinalZip, $FinalSizeMB)
} finally {
    Pop-Location
}
