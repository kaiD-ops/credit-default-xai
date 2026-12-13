"""Shared explanation code used by BOTH the Streamlit app and the evaluation script.

Both LIME and SHAP explain exactly the same function: f(x) = P(default = 1 | x) on the PROBABILITY scale,
taking the 23 original input features. So weights from both methods refer to the same output and
the same feature names.
"""
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr
from sklearn.utils import check_random_state

from .config import DEMOGRAPHIC, FEATURES, LIME_SAMPLES, PAY_STATUS, SHAP_MAX_EVALS

LIME_CATEGORICAL = DEMOGRAPHIC + PAY_STATUS     # sampled from training frequencies, shown as "PAY_1=2"


class ProbaFn:
    """Picklable wrapper: f(X) -> P(default) on the original features."""

    def __init__(self, model):
        self.model = model

    def __call__(self, X):
        X = pd.DataFrame(np.asarray(X, dtype=float).reshape(-1, len(FEATURES)), columns=FEATURES)
        return self.model.predict_proba(X)[:, 1]

    def two_class(self, X):                       # LIME wants an (n, 2) probability matrix
        p = self(X)
        return np.column_stack([1 - p, p])


def build_shap_explainer(model, background: pd.DataFrame):
    """Model-agnostic permutation SHAP with an interventional (independent) background.
    Works for any final model and satisfies additivity: base + sum(phi) = f(x)."""
    masker = shap.maskers.Independent(background[FEATURES], max_samples=len(background))
    return shap.explainers.Permutation(ProbaFn(model), masker, feature_names=FEATURES)


def build_lime_explainer(Xtr: pd.DataFrame, seed: int = 0):
    return LimeTabularExplainer(
        Xtr[FEATURES].values.astype(float), feature_names=FEATURES, class_names=["No default", "Default"],
        categorical_features=[FEATURES.index(c) for c in LIME_CATEGORICAL], mode="classification",
        discretize_continuous=True, discretizer="quartile", random_state=seed)


def reseed_lime(explainer, seed: int):
    """Make one LIME call reproducible: reset the sampler and the discretizer RNGs."""
    explainer.random_state = check_random_state(seed)
    if getattr(explainer, "discretizer", None) is not None:
        explainer.discretizer.random_state = check_random_state(seed)


def shap_explain(model, shap_exp, x: pd.DataFrame, seed=0):
    np.random.seed(seed)                          # permutation order of the SHAP sampler
    sv = shap_exp(x[FEATURES], max_evals=SHAP_MAX_EVALS, silent=True)
    phi = np.asarray(sv.values[0], dtype=float)
    base = float(np.ravel(sv.base_values)[0])
    p = float(ProbaFn(model)(x)[0])
    recon = base + phi.sum()
    return dict(phi=phi, base=base, model_output=p, reconstructed=recon, abs_error=abs(recon - p))


def lime_explain(model, lime_exp, x: pd.DataFrame, seed=0, num_samples=LIME_SAMPLES):
    reseed_lime(lime_exp, seed)
    exp = lime_exp.explain_instance(x[FEATURES].values[0].astype(float), ProbaFn(model).two_class, labels=(1,),
                                    num_features=len(FEATURES), num_samples=num_samples)
    local = exp.local_exp[1]                                   # [(feature_index, weight)] sorted by |weight|
    w = np.zeros(len(FEATURES))
    for i, v in local:
        w[i] = v
    conditions = {FEATURES[i]: c for (i, _), (c, _) in zip(local, exp.as_list(label=1))}
    return dict(weights=w, conditions=conditions, fidelity_r2=float(exp.score),
                surrogate_pred=float(np.ravel(exp.local_pred)[0]), intercept=float(exp.intercept[1]),
                blackbox_pred=float(ProbaFn(model)(x)[0]))


def agreement(phi, lime_w, k=3):
    s_top = [int(i) for i in np.argsort(-np.abs(phi), kind="stable")[:k]]
    l_top = [int(i) for i in np.argsort(-np.abs(lime_w), kind="stable")[:k]]
    shared = [i for i in s_top if i in l_top]
    same_sign = [bool(np.sign(phi[i]) == np.sign(lime_w[i])) for i in shared]
    rho = spearmanr(np.abs(phi), np.abs(lime_w)).statistic
    return dict(shap_top=[FEATURES[i] for i in s_top], lime_top=[FEATURES[i] for i in l_top],
                shared=[FEATURES[i] for i in shared], topk_agreement=len(shared) / k,
                directional_agreement=float(np.mean(same_sign)) if shared else float("nan"),
                rank_spearman_abs=float(rho),
                sign_agreement_all=float(np.mean(np.sign(phi) == np.sign(lime_w))))


def explain_one(model, shap_exp, lime_exp, x, seed=0, k=3):
    """Full explanation + diagnostics for a single observation (dict, Series or 1-row DataFrame)."""
    if not isinstance(x, pd.DataFrame):
        x = pd.DataFrame([dict(x)])
    x = x[FEATURES].astype(float)
    s = shap_explain(model, shap_exp, x, seed)
    l = lime_explain(model, lime_exp, x, seed)
    table = pd.DataFrame({"feature": FEATURES, "value": x.values[0], "shap": s["phi"], "lime": l["weights"],
                          "lime_condition": [l["conditions"].get(f, "") for f in FEATURES]})
    return dict(proba=s["model_output"], shap=s, lime=l, agreement=agreement(s["phi"], l["weights"], k), table=table)
