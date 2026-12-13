"""EDA. Data-quality checks use the raw file; every relationship with the target uses the TRAINING split only."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import BILL_AMT, EXP, FEATURES, FIG, PAY_STATUS, TARGET
from .data import get_split, load_raw

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})


def main():
    FIG.mkdir(exist_ok=True); EXP.mkdir(exist_ok=True)
    raw = load_raw()
    Xtr, Xte, ytr, yte = get_split()
    tr = Xtr.assign(**{TARGET: ytr})

    stats = {
        "raw_rows": len(raw), "raw_missing_values": int(raw.isna().sum().sum()),
        "raw_duplicate_rows_excl_ID": int(raw.drop(columns="ID").duplicated().sum()),
        "raw_EDUCATION_undocumented_0_5_6": int(raw.EDUCATION.isin([0, 5, 6]).sum()),
        "raw_MARRIAGE_undocumented_0": int((raw.MARRIAGE == 0).sum()),
        "raw_negative_bill_amounts": int((raw[BILL_AMT] < 0).any(axis=1).sum()),
        "n_train": len(Xtr), "n_test": len(Xte), "n_features": len(FEATURES),
        "default_rate_train": round(float(ytr.mean()), 4), "default_rate_test": round(float(yte.mean()), 4),
        "default_rate_by_PAY_1": tr.groupby("PAY_1")[TARGET].mean().round(3).to_dict(),
        "default_rate_by_SEX": tr.groupby("SEX")[TARGET].mean().round(3).to_dict(),
        "default_rate_by_EDUCATION": tr.groupby("EDUCATION")[TARGET].mean().round(3).to_dict(),
        "default_rate_by_MARRIAGE": tr.groupby("MARRIAGE")[TARGET].mean().round(3).to_dict(),
        "feature_ranges_train": {c: [int(tr[c].min()), int(tr[c].max())] for c in FEATURES},
    }
    corr = tr[FEATURES + [TARGET]].corr()
    stats["top_corr_with_target"] = corr[TARGET].drop(TARGET).sort_values(key=abs, ascending=False).head(10).round(3).to_dict()
    bc = tr[BILL_AMT].corr().values
    stats["mean_pairwise_corr_BILL_AMT"] = round(float(bc[np.triu_indices(6, 1)].mean()), 3)
    pc = tr[PAY_STATUS].corr().values
    stats["mean_pairwise_corr_PAY_status"] = round(float(pc[np.triu_indices(6, 1)].mean()), 3)
    (EXP / "eda_stats.json").write_text(json.dumps(stats, indent=2, default=str))
    tr.describe().T.round(2).to_csv(EXP / "eda_describe_train.csv")

    fig, ax = plt.subplots(2, 3, figsize=(14, 8))
    ax[0, 0].bar(["No default", "Default"], ytr.value_counts().sort_index().values, color=["#4C78A8", "#E45756"])
    ax[0, 0].set_title(f"Target distribution (train, {ytr.mean():.1%} default)")
    r = tr.groupby("PAY_1")[TARGET].mean()
    ax[0, 1].bar(r.index.astype(str), r.values, color="#E45756")
    ax[0, 1].set_title("Default rate by Sep repayment status (PAY_1)"); ax[0, 1].set_xlabel("-2/-1/0 = on time, k = k months late")
    ax[0, 2].hist(np.log10(tr.LIMIT_BAL), bins=30, color="#4C78A8"); ax[0, 2].set_title("Credit limit (log10 NT$)")
    a = tr.groupby(pd.cut(tr.AGE, [20, 25, 30, 35, 40, 50, 60, 80]), observed=True)[TARGET].mean()
    ax[1, 0].bar(a.index.astype(str), a.values, color="#F58518"); ax[1, 0].set_title("Default rate by age band")
    ax[1, 0].tick_params(axis="x", rotation=40)
    lb = tr.groupby(pd.qcut(tr.LIMIT_BAL, 5, duplicates="drop"), observed=True)[TARGET].mean()
    ax[1, 1].bar([f"Q{i + 1}" for i in range(len(lb))], lb.values, color="#54A24B")
    ax[1, 1].set_title("Default rate by credit-limit quintile")
    im = ax[1, 2].imshow(corr.loc[FEATURES, FEATURES].values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax[1, 2].set_xticks(range(len(FEATURES)), FEATURES, rotation=90, fontsize=6)
    ax[1, 2].set_yticks(range(len(FEATURES)), FEATURES, fontsize=6)
    ax[1, 2].set_title("Feature correlation (train)"); fig.colorbar(im, ax=ax[1, 2], fraction=0.046)
    fig.tight_layout(); fig.savefig(FIG / "eda_overview.png"); plt.close(fig)
    print(json.dumps({k: stats[k] for k in ["raw_rows", "raw_duplicate_rows_excl_ID", "n_train", "n_test",
                                            "default_rate_train", "top_corr_with_target",
                                            "mean_pairwise_corr_BILL_AMT"]}, indent=1))


if __name__ == "__main__":
    main()
