"""Central configuration: paths, feature lists, seeds. Every script imports from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA, ART, EXP, FIG = ROOT / "data", ROOT / "artifacts", ROOT / "experiments", ROOT / "figures"

SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
TARGET = "DEFAULT"

PAY_STATUS = [f"PAY_{i}" for i in range(1, 7)]       # repayment status, 1 = Sep 2005 ... 6 = Apr 2005
BILL_AMT = [f"BILL_AMT{i}" for i in range(1, 7)]     # bill statement amount (NT$)
PAY_AMT = [f"PAY_AMT{i}" for i in range(1, 7)]       # amount paid (NT$)
DEMOGRAPHIC = ["SEX", "EDUCATION", "MARRIAGE"]       # nominal codes
FEATURES = ["LIMIT_BAL", *DEMOGRAPHIC, "AGE", *PAY_STATUS, *BILL_AMT, *PAY_AMT]   # 23 input features
AMOUNTS = ["LIMIT_BAL", *BILL_AMT, *PAY_AMT]

N_EVAL = 30            # observations used to evaluate the explanation pipeline
LIME_SAMPLES = 5000    # perturbation samples per LIME explanation
SHAP_BG = 200          # background rows for SHAP (defines the baseline / expected value)
SHAP_MAX_EVALS = 500   # model evaluations per SHAP permutation explanation (>= 2*23+1)
STABILITY_SEEDS = [0, 1, 2, 3, 4]

MONTHS = {1: "Sep", 2: "Aug", 3: "Jul", 4: "Jun", 5: "May", 6: "Apr"}
SEX_LABELS = {1: "Male", 2: "Female"}
EDU_LABELS = {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"}
MAR_LABELS = {1: "Married", 2: "Single", 3: "Other"}
PAY_LABELS = {-2: "-2: no credit used", -1: "-1: paid in full", 0: "0: revolving (min. paid)",
              **{k: f"{k}: {k} month{'s' if k > 1 else ''} late" for k in range(1, 9)}}

READABLE = {"LIMIT_BAL": "Credit limit", "SEX": "Sex", "EDUCATION": "Education", "MARRIAGE": "Marital status",
            "AGE": "Age",
            **{f"PAY_{i}": f"Repayment status ({MONTHS[i]})" for i in range(1, 7)},
            **{f"BILL_AMT{i}": f"Bill amount ({MONTHS[i]})" for i in range(1, 7)},
            **{f"PAY_AMT{i}": f"Amount paid ({MONTHS[i]})" for i in range(1, 7)}}
