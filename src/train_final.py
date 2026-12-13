"""Pick the final black-box from CV results, refit on the full training split, evaluate ONCE on the
held-out test set, and save all inference artifacts.

Leakage controls: model choice uses only CV scores on the training split; the decision threshold is
chosen from out-of-fold TRAINING predictions; the test set is used only for the final report.
"""
import datetime
import json
import platform
from importlib.metadata import version

import cloudpickle
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, log_loss, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .config import ART, CV_FOLDS, EXP, FEATURES, FIG, SEED, SHAP_BG
from .data import get_split
from .explain import build_lime_explainer, build_shap_explainer
from .models import BLACK_BOX, LABEL, build

PKGS = ["numpy", "pandas", "scikit-learn", "scipy", "lightgbm", "xgboost", "shap", "lime", "streamlit",
        "matplotlib", "joblib", "cloudpickle"]


def _v(p):
    try:
        return version(p)
    except Exception:
        return "not installed"


def load_best():
    s = pd.read_csv(EXP / "cv_summary.csv").set_index("model")
    return s, {m: json.loads(s.loc[m, "params"]) for m in s.index}


def metrics(y, p, thr):
    yh = (p >= thr).astype(int)
    return dict(roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p), brier=brier_score_loss(y, p),
                log_loss=log_loss(y, p), threshold=thr, accuracy=accuracy_score(y, yh),
                precision=precision_score(y, yh, zero_division=0), recall=recall_score(y, yh), f1=f1_score(y, yh))


def main():
    ART.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    Xtr, Xte, ytr, yte = get_split()
    summary, params = load_best()
    candidates = [m for m in BLACK_BOX if m in summary.index]
    final = summary.loc[candidates, "cv_roc_auc_mean"].idxmax()
    print("Final black-box (highest mean CV ROC-AUC):", final, params[final])

    cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED)
    grid = np.linspace(0.05, 0.95, 91)
    rows, fitted, probs = [], {}, {}
    for name in summary.index:
        oof = cross_val_predict(build(name, params[name]), Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
        thr = float(grid[np.argmax([f1_score(ytr, oof >= t) for t in grid])])   # threshold from TRAIN OOF only
        m = build(name, params[name]).fit(Xtr, ytr)
        fitted[name], probs[name] = m, m.predict_proba(Xte)[:, 1]
        for rule, t in [("0.50", 0.5), ("F1-optimal (train OOF)", thr)]:
            rows.append({"model": name, "threshold_rule": rule, **metrics(yte, probs[name], t),
                         "cv_roc_auc": summary.loc[name, "cv_roc_auc_mean"], "cv_roc_auc_std": summary.loc[name, "cv_roc_auc_std"]})
        print(f"{name:7s} CV AUC {summary.loc[name, 'cv_roc_auc_mean']:.4f} | test AUC {roc_auc_score(yte, probs[name]):.4f} | thr {thr:.2f}")
    res = pd.DataFrame(rows)
    res.round(4).to_csv(EXP / "test_metrics_all_models.csv", index=False)
    thr_final = float(res[(res.model == final) & (res.threshold_rule != "0.50")].threshold.iloc[0])

    # Bootstrap 95% CI of the test-AUC gain of the black-box over the interpretable baseline
    rng, yv, gains = np.random.RandomState(SEED), yte.values, []
    for _ in range(1000):
        i = rng.randint(0, len(yv), len(yv))
        gains.append(roc_auc_score(yv[i], probs[final][i]) - roc_auc_score(yv[i], probs["logreg"][i]))
    gain = dict(mean=float(np.mean(gains)), ci95_low=float(np.percentile(gains, 2.5)), ci95_high=float(np.percentile(gains, 97.5)))

    # Interpretable baseline: coefficients (on standardized / one-hot features) for the trade-off discussion
    lr = fitted["logreg"]
    coef = pd.DataFrame({"feature": lr.named_steps["pre"].get_feature_names_out(), "coef": lr.named_steps["clf"].coef_[0]})
    coef.assign(odds_ratio=np.exp(coef.coef)).sort_values("coef", key=abs, ascending=False).round(4) \
        .to_csv(EXP / "logreg_coefficients.csv", index=False)

    # ---------------- figures
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for name in summary.index:
        fpr, tpr, _ = roc_curve(yte, probs[name])
        ax[0].plot(fpr, tpr, lw=2.4 if name == final else 1.2, label=f"{LABEL[name]} ({roc_auc_score(yte, probs[name]):.3f})")
    ax[0].plot([0, 1], [0, 1], "k:", lw=0.8); ax[0].legend(fontsize=8, loc="lower right")
    ax[0].set(title="ROC curves (held-out test)", xlabel="False-positive rate", ylabel="True-positive rate")
    cm = confusion_matrix(yte, probs[final] >= thr_final)
    ax[1].imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax[1].text(j, i, v, ha="center", va="center", fontsize=13, color="w" if v > cm.max() / 2 else "k")
    ax[1].set_xticks([0, 1], ["No default", "Default"]); ax[1].set_yticks([0, 1], ["No default", "Default"])
    ax[1].set(title=f"{LABEL[final]} confusion matrix (thr={thr_final:.2f})", xlabel="Predicted", ylabel="Actual")
    for name in ["logreg", final]:
        g = pd.DataFrame({"p": probs[name], "y": yv}).groupby(pd.qcut(probs[name], 10, duplicates="drop"), observed=True).mean()
        ax[2].plot(g.p, g.y, "o-", label=LABEL[name])
    ax[2].plot([0, 1], [0, 1], "k:", lw=0.8); ax[2].legend(fontsize=8)
    ax[2].set(title="Calibration by decile (test)", xlabel="Mean predicted probability", ylabel="Observed default rate")
    fig.tight_layout(); fig.savefig(FIG / "model_performance.png", dpi=130); plt.close(fig)

    # ---------------- artifacts (everything the app needs; the app never trains)
    model = fitted[final]
    bg = Xtr.sample(SHAP_BG, random_state=SEED)
    joblib.dump(model, ART / "model.joblib", compress=3)
    (ART / "shap_explainer.pkl").write_bytes(cloudpickle.dumps(build_shap_explainer(model, bg)))
    (ART / "lime_explainer.pkl").write_bytes(cloudpickle.dumps(build_lime_explainer(Xtr)))
    bg.to_csv(ART / "shap_background.csv", index=False)
    Xtr.to_csv(ART / "lime_training_data.csv.gz", index=False)      # fallback to rebuild LIME if unpickling fails
    test = Xte.assign(DEFAULT=yte.values)
    ex = pd.concat([test[test.DEFAULT == 1].sample(5, random_state=1), test[test.DEFAULT == 0].sample(5, random_state=1)])
    ex.reset_index(drop=True).to_csv(ART / "examples.csv", index=False)

    final_rows = res[res.model == final]
    meta = {"final_model": final, "final_model_label": LABEL[final], "params": params[final],
            "selection_rule": "highest mean 5-fold CV ROC-AUC among black-box models (training split only)",
            "threshold": thr_final, "threshold_rule": "maximises F1 on out-of-fold training predictions",
            "base_rate_train": float(ytr.mean()), "features": FEATURES,
            "ranges": {c: [float(Xtr[c].min()), float(Xtr[c].max())] for c in FEATURES},
            "p01_p99": {c: [float(Xtr[c].quantile(0.01)), float(Xtr[c].quantile(0.99))] for c in FEATURES},
            "cv_roc_auc": float(summary.loc[final, "cv_roc_auc_mean"]), "cv_roc_auc_std": float(summary.loc[final, "cv_roc_auc_std"]),
            "test": {r["threshold_rule"]: {k: float(r[k]) for k in ["roc_auc", "pr_auc", "brier", "log_loss", "threshold",
                                                                     "accuracy", "precision", "recall", "f1"]}
                     for _, r in final_rows.iterrows()},
            "baseline_test_roc_auc": float(roc_auc_score(yte, probs["logreg"])),
            "auc_gain_over_logreg_bootstrap": gain, "shap_background_size": SHAP_BG,
            "n_train": len(Xtr), "n_test": len(Xte),
            "trained_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "versions": {"python": platform.python_version(), **{p: _v(p) for p in PKGS}}}
    (ART / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(res.round(4).to_string(index=False))
    print("Test-AUC gain over logistic regression (bootstrap):", {k: round(v, 4) for k, v in gain.items()})


if __name__ == "__main__":
    main()
