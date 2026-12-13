"""Evaluate the explanation pipeline on 30 random held-out test observations, pick the three
representative cases, and run the LIME seed-stability check. Uses the SAVED artifacts (same code path as the app).

Outputs: experiments/explanation_eval_30.csv, explanation_eval_summary.json, explanation_eval_report.md,
         experiments/cases/*.json, experiments/seed_stability.csv, figures/*.png
"""
import itertools
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .artifacts import load_artifacts
from .config import EXP, FEATURES, FIG, N_EVAL, SEED, STABILITY_SEEDS
from .data import get_split
from .explain import explain_one, lime_explain

METRICS = ["lime_fidelity_r2", "lime_abs_gap", "shap_abs_error", "topk_agreement", "directional_agreement",
           "rank_spearman_abs"]


def bar_compare(table, title, path, top=10):
    t = table.assign(m=np.maximum(table.shap.abs() / max(table.shap.abs().max(), 1e-12),
                                  table.lime.abs() / max(table.lime.abs().max(), 1e-12))).nlargest(top, "m")[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(12, 0.42 * top + 1.5), sharey=True)
    ax[0].barh(t.feature, t.shap, color=np.where(t.shap > 0, "#E45756", "#4C78A8")); ax[0].set_title("SHAP (Δ probability)")
    ax[1].barh(t.feature, t.lime, color=np.where(t.lime > 0, "#E45756", "#4C78A8")); ax[1].set_title("LIME weight")
    for a in ax:
        a.axvline(0, color="k", lw=0.6)
    fig.suptitle(title, fontsize=10); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def investigate(row, x, Xtr, thr):
    """Quantities that help explain WHY a case behaves as it does."""
    rare = []
    for f in FEATURES:
        v = x[f]
        if f.startswith("PAY_") and not f.startswith("PAY_AMT") or f in ("SEX", "EDUCATION", "MARRIAGE"):
            freq = float((Xtr[f] == v).mean())
            if freq < 0.02:
                rare.append(f"{f}={int(v)} (only {freq:.1%} of training rows)")
        else:
            lo, hi = Xtr[f].quantile([0.01, 0.99])
            if v < lo or v > hi:
                rare.append(f"{f}={v:,.0f} (outside train 1–99th pct)")
    return {"p_default": row["p_model"], "distance_to_threshold": round(abs(row["p_model"] - thr), 4),
            "lime_surrogate_gap": row["lime_abs_gap"], "unusual_feature_values": rare,
            "correlated_groups_in_top3": sorted({g for g in ("PAY_", "BILL_AMT", "PAY_AMT")
                                                for f in row["shap_top3"].split("|") + row["lime_top3"].split("|")
                                                if f.startswith(g) and not (g == "PAY_" and f.startswith("PAY_AMT"))})}


def main():
    A = load_artifacts()
    model, shap_exp, lime_exp, meta = A["model"], A["shap"], A["lime"], A["meta"]
    Xtr, Xte, ytr, yte = get_split()
    sample = Xte.sample(N_EVAL, random_state=SEED)
    (EXP / "cases").mkdir(parents=True, exist_ok=True)

    rows, tables = [], {}
    for k, (idx, x) in enumerate(sample.iterrows()):
        r = explain_one(model, shap_exp, lime_exp, x, seed=0)
        ag = r["agreement"]
        rows.append({"test_index": idx, "y_true": int(yte.loc[idx]), "p_model": r["proba"],
                     "lime_surrogate_pred": r["lime"]["surrogate_pred"], "lime_fidelity_r2": r["lime"]["fidelity_r2"],
                     "lime_abs_gap": abs(r["lime"]["surrogate_pred"] - r["proba"]),
                     "shap_base": r["shap"]["base"], "shap_reconstructed": r["shap"]["reconstructed"],
                     "shap_abs_error": r["shap"]["abs_error"], "topk_agreement": ag["topk_agreement"],
                     "n_shared_top3": len(ag["shared"]), "directional_agreement": ag["directional_agreement"],
                     "rank_spearman_abs": ag["rank_spearman_abs"], "shap_top3": "|".join(ag["shap_top"]),
                     "lime_top3": "|".join(ag["lime_top"]), "shared_top3": "|".join(ag["shared"])})
        tables[idx] = r["table"]
        print(f"{k + 1:2d}/{N_EVAL} idx={idx} p={r['proba']:.3f} R2={r['lime']['fidelity_r2']:.3f} "
              f"shap_err={r['shap']['abs_error']:.1e} agree={ag['topk_agreement']:.2f}")
    df = pd.DataFrame(rows)
    df.round(6).to_csv(EXP / "explanation_eval_30.csv", index=False)

    summ = df[METRICS].agg(["mean", "median", "std", "min", "max"]).T
    summ["n"] = df[METRICS].notna().sum()
    agree_dist = df.n_shared_top3.value_counts().sort_index().to_dict()

    # global importance over the 30 observations (mean |value|)
    allt = pd.concat(tables.values())
    glob = allt.groupby("feature")[["shap", "lime"]].apply(lambda g: g.abs().mean()).sort_values("shap", ascending=False)

    # ---------------- representative cases
    used = set()
    strong = df[df.topk_agreement == df.topk_agreement.max()]
    c1 = strong.sort_values(["directional_agreement", "lime_fidelity_r2"], ascending=False).iloc[0]; used.add(c1.test_index)
    c2 = df[~df.test_index.isin(used)].sort_values("lime_fidelity_r2").iloc[0]; used.add(c2.test_index)
    c3 = df[~df.test_index.isin(used)].sort_values(["topk_agreement", "directional_agreement", "rank_spearman_abs"],
                                                    na_position="first").iloc[0]
    cases = {"case1_high_fidelity_strong_agreement": c1, "case2_low_lime_fidelity": c2,
             "case3_lime_shap_disagreement": c3}
    case_info = {}
    for name, row in cases.items():
        idx = row.test_index
        x = Xte.loc[idx]
        info = {"row": {k: (v if isinstance(v, str) else float(v)) for k, v in row.items()},
                "input": {f: float(x[f]) for f in FEATURES},
                "table": tables[idx].round(5).to_dict(orient="records"),
                "investigation": investigate(row, x, Xtr, meta["threshold"])}
        case_info[name] = info
        (EXP / "cases" / f"{name}.json").write_text(json.dumps(info, indent=2, default=float))
        bar_compare(tables[idx], f"{name}: test idx {idx}, p={row.p_model:.3f}, LIME R²={row.lime_fidelity_r2:.3f}, "
                                 f"top-3 agreement={row.topk_agreement:.2f}", FIG / f"{name}.png")

    # ---------------- seed stability (observation with median LIME fidelity = a 'typical' case)
    obs_idx = df.iloc[(df.lime_fidelity_r2 - df.lime_fidelity_r2.median()).abs().argsort().iloc[0]].test_index
    xo = Xte.loc[[obs_idx]].astype(float)
    W, stab_rows = {}, []
    for s in STABILITY_SEEDS:
        l = lime_explain(model, lime_exp, xo, seed=s)
        W[s] = l["weights"]
        order = np.argsort(-np.abs(l["weights"]))
        stab_rows.append({"seed": s, "fidelity_r2": l["fidelity_r2"], "surrogate_pred": l["surrogate_pred"],
                          **{f"rank{r + 1}": FEATURES[order[r]] for r in range(5)},
                          **{f"w_{FEATURES[order[r]]}": l["weights"][order[r]] for r in range(5)}})
    stab = pd.DataFrame(stab_rows)
    stab.to_csv(EXP / "seed_stability.csv", index=False)
    top3 = {s: set(np.argsort(-np.abs(w))[:3]) for s, w in W.items()}
    top5 = {s: set(np.argsort(-np.abs(w))[:5]) for s, w in W.items()}
    jac = lambda d: float(np.mean([len(d[a] & d[b]) / len(d[a] | d[b]) for a, b in itertools.combinations(d, 2)]))
    Wm = np.vstack(list(W.values()))
    freq3 = pd.Series([FEATURES[i] for s in top3.values() for i in s]).value_counts()
    sign_consistent = [FEATURES[i] for i in range(len(FEATURES)) if len(set(np.sign(Wm[:, i]))) == 1]
    stability = {"observation_test_index": int(obs_idx), "seeds": STABILITY_SEEDS,
                 "mean_pairwise_jaccard_top3": jac(top3), "mean_pairwise_jaccard_top5": jac(top5),
                 "identical_top3_all_seeds": len({frozenset(v) for v in top3.values()}) == 1,
                 "top3_frequency_across_seeds": freq3.to_dict(),
                 "fidelity_mean": float(stab.fidelity_r2.mean()), "fidelity_std": float(stab.fidelity_r2.std()),
                 "weight_mean_std_top5": {FEATURES[i]: [float(Wm[:, i].mean()), float(Wm[:, i].std())]
                                          for i in np.argsort(-np.abs(Wm.mean(0)))[:5]},
                 "n_features_with_consistent_sign": len(sign_consistent)}
    order = np.argsort(-np.abs(Wm.mean(0)))[:8][::-1]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for j, s in enumerate(STABILITY_SEEDS):
        ax.scatter(Wm[j, order], np.arange(len(order)) + (j - 2) * 0.08, s=22, label=f"seed {s}")
    ax.set_yticks(range(len(order)), [FEATURES[i] for i in order]); ax.axvline(0, color="k", lw=0.6)
    ax.set(title=f"LIME weights across 5 seeds (test idx {obs_idx})", xlabel="LIME weight"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "seed_stability.png", dpi=130); plt.close(fig)

    # ---------------- distribution figure
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    ax[0].hist(df.lime_fidelity_r2, bins=12, color="#4C78A8"); ax[0].set(title="LIME fidelity R² (30 obs)", xlabel="R²")
    ax[1].bar([f"{int(k)}/3" for k in agree_dist], list(agree_dist.values()), color="#54A24B")
    ax[1].set(title="Top-3 feature agreement", ylabel="# observations")
    ax[2].scatter(df.lime_fidelity_r2, df.topk_agreement + np.random.RandomState(0).uniform(-.03, .03, len(df)), c=df.p_model, cmap="coolwarm")
    ax[2].set(title="Fidelity vs agreement (colour = P(default))", xlabel="LIME R²", ylabel="Top-3 agreement")
    fig.tight_layout(); fig.savefig(FIG / "explanation_eval.png", dpi=130); plt.close(fig)

    out = {"n_observations": N_EVAL, "summary": summ.round(6).to_dict(orient="index"),
           "top3_agreement_distribution": {f"{int(k)}/3": int(v) for k, v in agree_dist.items()},
           "observations_with_no_shared_feature": int((df.n_shared_top3 == 0).sum()),
           "global_mean_abs_importance": glob.round(5).to_dict(orient="index"),
           "cases": {k: v["row"] | {"investigation": v["investigation"]} for k, v in case_info.items()},
           "seed_stability": stability}
    (EXP / "explanation_eval_summary.json").write_text(json.dumps(out, indent=2, default=float))

    md = ["# Explanation evaluation (30 held-out test observations)\n",
          f"Model: {meta['final_model_label']} — all explanations are on the probability-of-default scale.\n",
          "## Summary statistics\n", "```\n" + summ.round(4).to_string() + "\n```",
          "\n\nTop-3 agreement distribution: " + ", ".join(f"{k}: {v}" for k, v in out["top3_agreement_distribution"].items()),
          "\n\n## Representative cases\n"]
    for k, v in case_info.items():
        r = v["row"]
        md.append(f"### {k}\n- test index {int(r['test_index'])}, true label {int(r['y_true'])}, P(default)={r['p_model']:.3f}\n"
                  f"- LIME R²={r['lime_fidelity_r2']:.3f}, surrogate={r['lime_surrogate_pred']:.3f}\n"
                  f"- SHAP top-3: {r['shap_top3']} | LIME top-3: {r['lime_top3']} | agreement {r['topk_agreement']:.2f}, "
                  f"directional {r['directional_agreement']}\n- investigation: {json.dumps(v['investigation'])}\n")
    md.append(f"## Seed stability\n```\n{stab.round(4).to_string(index=False)}\n```\n\n" + json.dumps(stability, indent=2, default=float))
    (EXP / "explanation_eval_report.md").write_text("\n".join(md))
    print("\n", summ.round(4).to_string(), "\n\nagreement distribution", out["top3_agreement_distribution"])
    print("cases:", {k: int(v["row"]["test_index"]) for k, v in case_info.items()})
    print("seed stability:", {k: stability[k] for k in ["mean_pairwise_jaccard_top3", "identical_top3_all_seeds", "fidelity_std"]})


if __name__ == "__main__":
    main()
