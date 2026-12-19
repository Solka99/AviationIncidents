# Standardized Aviation Incident Labeling (NTSB to CICTT)

Multiclass text classification of National Transportation Safety Board (NTSB) aviation accident analysis narratives (`analysisNarrative`) into the 25 CAST/ICAO Common Taxonomy Team (CICTT) defining occurrence categories.

## Data Storage & Taxonomy

- **Dataset download:** Download `ntsb_cases.json` (1.4 GB raw NTSB API dump, 1980-2026) and `clean_cases.json` (canonical 21,651-case, 25-class benchmark) into the `data/` folder from:
  https://drive.google.com/drive/folders/1SbfAAqwVGbZl5WbWO_dVVocLEvr5SdOp?usp=sharing
- **CICTT taxonomy definitions:**
  https://www.intlaviationstandards.org/Documents/OccurrenceCategoryDefinitions.pdf

## Setup

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Project Pipeline & Repository Structure

1. **Data Acquisition & Cleaning**
   - `get_data_from_api.ipynb` - NTSB CAROL API v2 ingestion script.
   - `eda.ipynb` - Exploratory analysis of raw narrative fields, events, findings, and vocabulary.
   - `data_cleaning.ipynb` - Builds the canonical 25-class benchmark (`clean_cases.json`, 21,651 cases, 2008-2026) and deduplicated non-test pretraining pool (`all_narratives.json`, 83,172 narratives).
2. **Feature Engineering & 6x5 Benchmark Matrix**
   - `feature_generation.ipynb` - Explores representations `R1`-`R5` (BoW, Word TF-IDF, Char TF-IDF, LSA, Sentence-Transformers), chi-square discriminative terms, and 2D LSA projections.
   - `model_training.ipynb` - Runs the 30-configuration `6x5` benchmark matrix (`R1`-`R6` x `M1`-`M5`) on the stratified 80/20 split (`17,320` train / `4,331` test, `random_state=42`) and saves `models/evaluation_matrix_results.csv`.
3. **Validation Regimes & Transformer Modeling**
   - `phase1_validation.py` & `phase1_visualizations.py` - Stratified, 5-fold CV, and chronological validation checks for the reference word TF-IDF `LinearSVC` baseline.
   - `domain_pretraining.ipynb` - Domain-adaptive pretraining (DAPT, 3 epochs MLM on 40,000 non-test NTSB narratives, Google Colab T4).
   - `finetune_transformer.ipynb` - Fine-tuning base and domain-adapted `distilbert-base-uncased` (Google Colab T4).
   - `kaggle/distilbert_crossfit/run.ipynb` - 5-fold leak-free cross-fitting of `distilbert-base-uncased` (Kaggle T4), outputting OOF and test 768-dim vectors (`R6`) and softmax probabilities into `kaggle/distilbert_crossfit/output/`.
4. **Classical & Hybrid Ensembling**
   - `model_ensembling.ipynb` - 5-fold OOF training of 6 diverse classical base models (`B1`-`B6`), 5 classical ensembles (`E1`-`E5`), and hybrid classical + DistilBERT blends (`E6`, `E7`, `E7*`), saving artifacts to `models/`.
5. **Final Report & Deliverables**
   - `final_report/generate_report_artifacts.py` - Regenerates `final_report/report_stats.json` and all 14 vector PDF figures (`final_report/figures/fig01_*.pdf` .. `fig14_*.pdf`) from saved model outputs and `data/`.
   - `final_report/report.tex` & `final_report/build_report.ps1` - LaTeX source and clean build script for `final_report/report.pdf`.
   - `deliverables/package_deliverables.ps1` - Packages `slides.pdf`, `report.pdf`, and clean `repo.zip` (via `git archive main`) into `deliverables/adm-solarz-wozniak-wrona.zip`.
