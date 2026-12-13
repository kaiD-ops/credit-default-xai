# Explainable credit-card default prediction (LIME + SHAP)

Intro to ML – Project 2. Predicts whether a client defaults next month (UCI *Default of Credit Card Clients*,
Taiwan 2005; ~30k rows, 23 features) and explains each prediction with LIME and SHAP in a Streamlit app.

- **Live app:** <PASTE STREAMLIT URL>
- **Repo:** <PASTE GITHUB URL>

## Reproduce
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_pipeline.py            # add --fast for a quick run, --skip-tune to reuse experiments/cv_*.csv
streamlit run app.py
```
`run_pipeline.py` runs, in order: `src.data` (download + cache) → `src.eda` → `src.tune` (5-fold CV random search,
5 model families, every config logged to `experiments/cv_*.csv`) → `src.train_final` (selection, one test evaluation,
artifacts) → `src.evaluate_explanations` (30 test observations, 3 cases, 5-seed LIME stability) → `src.pin_requirements`.

If the download fails, save the UCI `.xls` as `data/default of credit card clients.xls` and re-run.

## Layout
| Path | Content |
|---|---|
| `src/` | data, models, tuning, final training, explanation code (shared by app and evaluation) |
| `app.py` | Streamlit app (loads `artifacts/`, never trains) |
| `artifacts/` | `model.joblib`, `shap_explainer.pkl`, `lime_explainer.pkl`, background data, examples, `metadata.json` |
| `experiments/` | CV logs, test metrics, explanation evaluation, seed stability, case studies |
| `figures/` | EDA, performance and explanation figures |

## Method summary
- Split: stratified 80/20, seed 42; exact duplicate rows removed before splitting; undocumented codes
  (EDUCATION 0/5/6 → 4, MARRIAGE 0 → 3) recoded. Scaling/encoding sit inside sklearn Pipelines (fitted per CV fold).
- Selection: highest mean 5-fold CV ROC-AUC among black boxes (RF, XGBoost, LightGBM, MLP); baseline = logistic regression.
  The F1 decision threshold comes from out-of-fold *training* predictions. The test set is used once.
- Explanations: both methods explain **P(default)** (probability scale) on the 23 original features.
  SHAP = permutation explainer with a 200-row background (additive: baseline + Σφ = f(x)); LIME = tabular, 5000 samples,
  PAY_* and demographics treated as categorical. Agreement = |top-3 ∩ top-3| / 3 plus sign agreement on shared features.

## Deploy (Streamlit Community Cloud)
Push the repo (including `artifacts/`) to GitHub → share.streamlit.io → New app → main file `app.py` →
Advanced settings: pick the **same Python version** you trained with (`artifacts/metadata.json`).
`requirements.txt` has exact versions after the pipeline runs (library versions must match the saved artifacts).
