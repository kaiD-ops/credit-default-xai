# Where each number for the report comes from

| Report section | File |
|---|---|
| Dataset, cleaning, EDA | `experiments/eda_stats.json`, `eda_describe_train.csv`, `figures/eda_overview.png` |
| Experiments / hyperparameter selection | `experiments/cv_*.csv` (all configs), `cv_summary.csv` |
| Final performance (test) | `experiments/test_metrics_all_models.csv`, `artifacts/metadata.json`, `figures/model_performance.png` |
| Accuracy vs interpretability | AUC gain + bootstrap CI in train_final output / `metadata.json` (`auc_gain_over_logreg_bootstrap`); `experiments/logreg_coefficients.csv` |
| LIME/SHAP summary over **30** obs | `experiments/explanation_eval_summary.json`, `explanation_eval_30.csv`, `explanation_eval_report.md`, `figures/explanation_eval.png` |
| Three cases | `experiments/cases/*.json`, `figures/case*.png` (write the *why*: see hints below) |
| Seed stability | `experiments/seed_stability.csv`, `figures/seed_stability.png`, `explanation_eval_summary.json` → `seed_stability` |
| Deployment / MLOps | `app.py`, `artifacts/`, `requirements.txt`, README |

Case-analysis hints (check against your own numbers, don't copy blindly): low LIME R² → the model is highly non-linear
around that client (e.g. near a PAY_1 step), the neighbourhood sampled by LIME crosses decision regions, or the client sits
near the threshold; disagreement → correlated features (BILL_AMT1–6, PAY_1–6) share credit differently under SHAP
(interventional, additive) vs LIME (discretised bins, local linear fit); LIME's categorical treatment of PAY_* vs
SHAP's treatment of them as ordinal numbers; LIME randomness (see stability results).

Remember: AI-tool declaration, individual contributions, and both links belong in the report. The assignment text mentions
"50" in one place and "30" in another; this project uses 30.
