# Final Project Deliverables

This directory holds the packaging script and generated submission archive for **Standardized Aviation Incident Labeling (NTSB to CICTT)** (Alicja Solarz, Katarzyna Wozniak, Krzysztof Wrona).

## Required Submission Format

Archive name: `adm-solarz-wozniak-wrona.zip`

Required root entries (3 files):
1. `slides.pdf` - Concatenated milestone presentation exported from Google Slides.
2. `report.pdf` - Compiled final LaTeX report (`final_report/report.pdf`).
3. `repo.zip` - Clean Git archive of the repository generated via `git archive --format=zip --output deliverables/repo.zip main` (excluding datasets in `data/`, `deliverables/`, and internal review notes via `.gitattributes`).

## How to Build or Repackage

From the repository root (Windows PowerShell):

```powershell
# Standard packaging using current final_report/report.pdf and final_report/materials/slides.pdf
.\deliverables\package_deliverables.ps1

# Rebuild LaTeX report first, then package
.\deliverables\package_deliverables.ps1 -RebuildReport

# Package using a newly exported slides PDF from a custom path
.\deliverables\package_deliverables.ps1 -SlidesPath "C:\path\to\updated_slides.pdf"
```

Alternatively, after updating Google Slides, overwrite `final_report/materials/slides.pdf` (or drop the newer file directly as `deliverables/slides.pdf`) and rerun `.\deliverables\package_deliverables.ps1`.

Note: Generated `.zip` and `.pdf` files inside `deliverables/` are ignored by `.gitignore` so they do not bloat Git history or get recursively included in `repo.zip`. Commit any code or report edits on `main` before packaging so `repo.zip` reflects the latest state.
