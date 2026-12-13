## 1. Submission Package & Naming Convention
Please submit your final project via email as a single ZIP archive named using your team members' surnames:
`adm-<surname1>-<surname2>-...-<surnameN>.zip` (e.g., `adm-kowalski-nowak.zip`)

The archive must contain the following three files:

- `slides.pdf`: All of your class milestone presentations concatenated into a single PDF file.
- `report.pdf`: A comprehensive project report (~20 pages) written in LaTeX.
    - Note on length and quality: Please keep the report focused and concise. Submissions containing excessive and/or unedited LLM-generated filler (e.g., 100-page reports, 20-pages of pure LLM slop) will receive a grade of 2.0.
    - Style & Narrative: Structure the report in the style of a research paper or a short thesis. Walk through your project journey milestone by milestone and decision by decision, integrating narrative text with figures (e.g., "We performed X, as shown in Fig. 1. Based on Z, we then implemented Y, yielding the results in Fig. 2...").
    - Rationale & Problem Solving: Clearly explain why you made specific choices (whether driven by data characteristics, literature, online resources, or lecture concepts), the challenges you encountered, and how you resolved them.
    - Results & Error Analysis: Include clear visualizations (diagrams, confusion matrices, scatter plots, bar charts, etc.). Provide a thorough error analysis explaining where and why your models make mistakes (e.g., data noise, severe class imbalance, ambiguous labels) and how you addressed these issues (or how they could be addressed).
    - Conclusions & Future Work: Include both intermediate conclusions (evaluating the impact of specific decisions along the way) and final conclusions (synthesizing what the experiments reveal about your dataset and selected methods), followed by potential directions for future work.
    - Results Summary: Include one master summary table containing all experimental results (this may be placed in an appendix).
    - Citations: You do not need to cite concepts covered in the course lectures, as they are treated as common knowledge; however, external sources should be properly cited.
- `repo.zip`: A clean archive of your code repository excluding the dataset. You can generate this directly from Git using:
`git archive --format=zip --output /full/path/to/repo.zip main`

## 2. Core Project Requirements Reminder
As outlined at the beginning of the semester, please ensure your project meets these baseline criteria:

- Topic & Data Collection: Your project must focus on text mining using a custom dataset collected via an API (data + labels). Pre-existing datasets (e.g., from Kaggle) are not permitted.
- Dataset Size: Minimum of 5,000 rows (or 10,000+ rows if aiming for a grade higher than 4.0).
- Features: A text description feature is mandatory; additional supplementary features are optional.
- Experimental Scope: The goal is comparative analysis across feature representations and models:
    - For a 3.0 grade: Minimum of 3 representations × 3 models = 9 experiments.
    - For a 4.0+ grade: Minimum of 5 representations × 5 models = 25 experiments (relaxed to 20 experiments).

## 3. Project Competition & Upcoming Schedule
Competition Submission Deadline: Monday, 21.12.2026, at 23:59:59.
Next Steps: Details regarding the competition results, final project discussions, and lecture presentations (where the top 6 teams present during the final two lectures for a passing exam grade) will be shared at a later date.
