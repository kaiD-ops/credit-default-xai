"""Load saved artifacts for inference. Nothing is (re)trained here."""
import json

import cloudpickle
import joblib
import pandas as pd

from .config import ART
from .explain import build_lime_explainer, build_shap_explainer


def load_artifacts():
    meta = json.loads((ART / "metadata.json").read_text())
    model = joblib.load(ART / "model.joblib")
    try:
        shap_exp = cloudpickle.loads((ART / "shap_explainer.pkl").read_bytes())
    except Exception:            # e.g. library version mismatch -> rebuild from the saved background (no training)
        shap_exp = build_shap_explainer(model, pd.read_csv(ART / "shap_background.csv"))
    try:
        lime_exp = cloudpickle.loads((ART / "lime_explainer.pkl").read_bytes())
    except Exception:
        lime_exp = build_lime_explainer(pd.read_csv(ART / "lime_training_data.csv.gz"))
    examples = pd.read_csv(ART / "examples.csv")
    return dict(meta=meta, model=model, shap=shap_exp, lime=lime_exp, examples=examples)
