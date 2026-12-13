"""Randomized hyperparameter search with stratified 5-fold CV on the TRAINING split only.
Every configuration tried is logged to experiments/cv_<model>.csv (the experiment record).

    python -m src.tune                 # all five models
    python -m src.tune --models lgbm xgb
    python -m src.tune --fast          # fewer configs if you are short on time
"""
import argparse
import json
import time

import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from .config import CV_FOLDS, EXP, SEED
from .data import get_split
from .models import SPACES, build

SCORING = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "neg_log_loss": "neg_log_loss",
           "accuracy": "accuracy", "f1": "f1"}


def to_json(p):
    return json.dumps(p, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def tune(name, Xtr, ytr, fast=False):
    space, n_iter = SPACES[name]
    n_iter = max(4, n_iter // 3) if fast else n_iter
    t0 = time.time()
    search = RandomizedSearchCV(build(name), space, n_iter=n_iter, scoring=SCORING, refit=False, n_jobs=-1,
                                cv=StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED), random_state=SEED)
    search.fit(Xtr, ytr)
    r = pd.DataFrame(search.cv_results_)
    out = pd.DataFrame({"model": name, "params": r["params"].map(to_json),
                        "fit_time_s": r["mean_fit_time"].round(2)})
    for k in SCORING:
        out[f"cv_{k}_mean"] = r[f"mean_test_{k}"]
        out[f"cv_{k}_std"] = r[f"std_test_{k}"]
    out = out.sort_values("cv_roc_auc_mean", ascending=False)
    EXP.mkdir(exist_ok=True)
    out.to_csv(EXP / f"cv_{name}.csv", index=False)
    print(f"[{name}] {n_iter} configs in {time.time() - t0:.0f}s | best CV AUC "
          f"{out.cv_roc_auc_mean.iloc[0]:.4f} ± {out.cv_roc_auc_std.iloc[0]:.4f}")


def summarize():
    files = sorted(EXP.glob("cv_*.csv"))
    files = [f for f in files if f.name != "cv_summary.csv"]
    d = pd.concat([pd.read_csv(f) for f in files])
    best = d.sort_values("cv_roc_auc_mean", ascending=False).groupby("model").head(1)
    cols = ["model", "cv_roc_auc_mean", "cv_roc_auc_std", "cv_pr_auc_mean", "cv_neg_log_loss_mean",
            "cv_accuracy_mean", "cv_f1_mean", "params"]
    best[cols].to_csv(EXP / "cv_summary.csv", index=False)
    print(f"\n{len(d)} configurations logged\n", best[cols[:-1]].round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(SPACES))
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    Xtr, Xte, ytr, yte = get_split()        # Xte is never used here
    for m in a.models:
        tune(m, Xtr, ytr, a.fast)
    summarize()
