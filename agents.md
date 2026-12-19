# Workflow Rules & Engineering Standards for Advanced Data Mining

---

## 1. Language, Vocabulary & Tone Guidelines

* **Deliverable Language:** Strictly English for all written deliverables (report, slides, plans, code, notebooks, documentation).
* **User Interaction:** Bilingual (respond in Polish or English, matching the user's language).
* **Plain, Direct Writing (No Academic Slop):**
  * Avoid pretentious or convoluted phrasing, including "spurious", "opportunistically latch onto", "ad-hoc imputation", and typos like "neutral nets".
  * In notebooks, presentations, markdown documentation, and code comments, do NOT use Unicode em/en dashes (use standard ASCII hyphens `-`, colons, or parentheses). In LaTeX documents, follow standard LaTeX typography best practices (e.g., use `--` for numeric and label ranges such as `2008--2026` or `B1--B6`, and math minus `$-$` for negative values, while avoiding conversational em-dashes `---` in prose).
  * Do NOT use generic marketing or AI hype (e.g., "In this groundbreaking, comprehensive study...").
  * Do NOT include bureaucratic or syllabus meta-commentary in deliverables (avoid "solo", "solo work", "solo project", "syllabus target", "syllabus requirement"). Keep deliverables focused on the research problem, methodology, and evidence.
* **Approved Engineering Vocabulary:**
  * Use plain, clear terms such as "shortcut learning", "label leakage", "class-imbalanced classification", "neural networks", "false confidence", and "error analysis".
* **Explicit Metric Naming:**
  * Because the NTSB dataset is heavily imbalanced, never leave bare `F1` ambiguous in prose or tables. Always specify `Macro F1`, `Weighted F1`, or `Micro F1` (prefer `Macro F1` / `Macro-F1` or `F1-macro` in tight headers rather than cryptic shorthand).
* **Visuals over Dense Formulas:**
  * Prefer clean charts, comparison tables, and structured diagrams over walls of mathematical notation or redundant text.

---

## 2. LaTeX, Notebook & Deliverable Standards

* **No Emojis in Deliverables:**
  * Do NOT use emojis in LaTeX documents, Jupyter notebooks, presentations, or formal project code. Keep styling professional, academic, and clean.
* **Consistent Visual Encoding:**
  * Keep color coding consistent across pipeline stages in figures and tables so comparisons remain readable without heavy captions.
* **Clean Build Output:**
  * Build the final report using `final_report\build_report.ps1` so temporary LaTeX auxiliary files (`.aux`, `.log`, `.out`, `.toc`, `.fls`, `.fdb_latexmk`, `.synctex.gz`) are removed automatically after compilation.
* **Grounded References:**
  * Link primary data sources, repositories, and tools directly; do not add forced academic citations solely to pad the bibliography.

---

## 3. Reproducibility & Evaluation Integrity

* **Single Source of Truth:**
  * Keep reported metrics, tables, and figures backed by actual saved outputs and reproducible scripts (e.g., `final_report\generate_report_artifacts.py` and `final_report\report_stats.json`). Do not hardcode invented or unverified numbers.
* **Validation Discipline:**
  * Keep preprocessing, vectorization, and model selection leak-free within cross-validation folds or train-only fits, and report fixed random seeds where applicable.

---

## 4. Plan Adherence & Explicit Deviation Reporting

* **Zero Silent Substitutions:** Never silently substitute, downscale, or change agreed datasets, models, or research deliverables when encountering technical hurdles (e.g., network/sandbox restrictions, download failures, missing files, or compute constraints).
* **Immediate & Transparent Disclosure:** If an agreed milestone action cannot proceed as planned, immediately and explicitly report the exact blocker, why it happened, and the available technical options to the user before taking action.
* **Explicit User Authorization:** No fallback dataset, proxy benchmark, or alternative model may be adopted without prior, explicit user approval.
