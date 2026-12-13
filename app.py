"""Streamlit app: credit-card default risk with LIME + SHAP explanations.
Loads saved artifacts only - the model is never retrained here.   Run:  streamlit run app.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from src.artifacts import load_artifacts
from src.config import (BILL_AMT, EDU_LABELS, FEATURES, MAR_LABELS, MONTHS, PAY_AMT, PAY_LABELS, PAY_STATUS,
                        READABLE, SEX_LABELS)
from src.explain import explain_one
from src.validation import validate

st.set_page_config(page_title="Explainable credit-default risk", page_icon="💳", layout="wide")


@st.cache_resource(show_spinner="Loading model and explainers…")
def artifacts():
    return load_artifacts()


A = artifacts()
meta, ex = A["meta"], A["examples"]
THR = meta["threshold"]

st.title("💳 Will this client default next month?")
st.caption(f"Model: **{meta['final_model_label']}** · CV ROC-AUC {meta['cv_roc_auc']:.3f} · "
           f"test ROC-AUC {meta['test']['0.50']['roc_auc']:.3f} · decision threshold {THR:.2f} · "
           "data: UCI Taiwan credit-card clients (2005). Educational demo — not for real lending decisions.")

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Input")
    mode = st.radio("How do you want to enter a client?", ["Form", "Upload one-row CSV"])
    choice = st.selectbox("Pre-fill form with", ["Typical client (training medians)"] +
                          [f"Test example {i + 1} (actual: {'default' if r.DEFAULT else 'no default'})" for i, r in ex.iterrows()])
    seed = st.number_input("Random seed for LIME / SHAP sampling", 0, 10_000, 0)
    st.markdown("---")
    st.caption("PAY_* codes: −2 no credit used, −1 paid in full, 0 revolving (minimum paid), k = k months late.")

if choice.startswith("Typical"):
    default = {f: int(np.mean(meta["p01_p99"][f])) for f in FEATURES}
    default.update({"SEX": 2, "EDUCATION": 2, "MARRIAGE": 2, "AGE": 34, "LIMIT_BAL": 140000,
                    **{p: 0 for p in PAY_STATUS}, **{b: 20000 for b in BILL_AMT}, **{p: 2000 for p in PAY_AMT}})
    key = "typ"
else:
    i = int(choice.split()[2]) - 1
    default, key = {f: int(ex.loc[i, f]) for f in FEATURES}, f"ex{i}"

obs, submitted = None, False
if mode == "Form":
    with st.form("client"):
        c = st.columns(5)
        o = {"LIMIT_BAL": c[0].number_input("Credit limit (NT$)", 0, 5_000_000, default["LIMIT_BAL"], 10_000, key=f"lb{key}"),
             "AGE": c[1].number_input("Age", 18, 100, default["AGE"], key=f"age{key}"),
             "SEX": c[2].selectbox("Sex", list(SEX_LABELS), list(SEX_LABELS).index(default["SEX"]), format_func=SEX_LABELS.get, key=f"sex{key}"),
             "EDUCATION": c[3].selectbox("Education", list(EDU_LABELS), list(EDU_LABELS).index(default["EDUCATION"]), format_func=EDU_LABELS.get, key=f"edu{key}"),
             "MARRIAGE": c[4].selectbox("Marital status", list(MAR_LABELS), list(MAR_LABELS).index(default["MARRIAGE"]), format_func=MAR_LABELS.get, key=f"mar{key}")}
        st.markdown("**Last 6 months** (1 = September 2005 … 6 = April 2005)")
        cols = st.columns(6)
        for m in range(1, 7):
            with cols[m - 1]:
                st.markdown(f"**{MONTHS[m]}**")
                v = default[f"PAY_{m}"]
                o[f"PAY_{m}"] = st.selectbox("Repayment status", list(PAY_LABELS), list(PAY_LABELS).index(v) if v in PAY_LABELS else 2,
                                             format_func=PAY_LABELS.get, key=f"pay{m}{key}")
                o[f"BILL_AMT{m}"] = st.number_input("Bill (NT$)", -1_000_000, 5_000_000, default[f"BILL_AMT{m}"], 1000, key=f"bill{m}{key}")
                o[f"PAY_AMT{m}"] = st.number_input("Paid (NT$)", 0, 5_000_000, default[f"PAY_AMT{m}"], 1000, key=f"pa{m}{key}")
        submitted = st.form_submit_button("Predict and explain", type="primary")
        obs = o
else:
    st.write("CSV must have one row and these columns:", ", ".join(FEATURES))
    up = st.file_uploader("One-row CSV", type="csv")
    st.download_button("Download a template CSV", pd.DataFrame([default])[FEATURES].to_csv(index=False), "template.csv")
    if up is not None:
        try:
            df = pd.read_csv(up)
            if len(df) != 1:
                st.error(f"The file has {len(df)} rows; exactly one is required.")
            else:
                obs = df.iloc[0].to_dict()
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read the file: {e}")
    submitted = st.button("Predict and explain", type="primary", disabled=obs is None)

if not submitted or obs is None:
    st.info("Enter a client and press **Predict and explain**.")
    st.stop()

errors, warnings = validate(obs, meta)
for e in errors:
    st.error(e)
if errors:
    st.stop()
for w in warnings:
    st.warning(w)
obs = {f: int(float(obs[f])) for f in FEATURES}

with st.spinner("Computing prediction, LIME and SHAP…"):
    R = explain_one(A["model"], A["shap"], A["lime"], obs, seed=int(seed))
p, S, L, G, T = R["proba"], R["shap"], R["lime"], R["agreement"], R["table"]

# ---------------------------------------------------------------- prediction
st.header("1 · Prediction")
c = st.columns(4)
c[0].metric("P(default next month)", f"{p:.1%}")
c[1].metric("P(no default)", f"{1 - p:.1%}")
c[2].metric("Predicted class", "DEFAULT (high risk)" if p >= THR else "No default", help=f"Flagged when P ≥ {THR:.2f}")
c[3].metric("Average client (training)", f"{meta['base_rate_train']:.1%}")
st.progress(min(max(p, 0.0), 1.0))


def bars(values, labels, title, xlabel):
    order = np.argsort(np.abs(values))[-10:]
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    ax.barh([labels[i] for i in order], values[order], color=["#E45756" if v > 0 else "#4C78A8" for v in values[order]])
    ax.axvline(0, color="k", lw=0.7); ax.set_title(title, fontsize=11); ax.set_xlabel(xlabel)
    ax.spines[["top", "right"]].set_visible(False); fig.tight_layout()
    return fig


# ---------------------------------------------------------------- explanations
st.header("2 · Local explanations")
st.caption("Red bars push the default probability **up**, blue bars push it **down**. "
           "Both methods explain the same output: the predicted probability of default (class 1).")
c1, c2 = st.columns(2)
with c1:
    st.subheader("LIME")
    st.pyplot(bars(T.lime.values, [L["conditions"][f] for f in FEATURES], "LIME: top-10 local weights", "weight on P(default)"))
    st.markdown("**LIME diagnostics**")
    st.table(pd.DataFrame({"value": [f"{L['fidelity_r2']:.3f}", f"{L['blackbox_pred']:.4f}", f"{L['surrogate_pred']:.4f}",
                                     f"{abs(L['blackbox_pred'] - L['surrogate_pred']):.4f}"]},
                          index=["Local weighted fidelity (R²)", "Black-box prediction P(default)",
                                 "Local surrogate prediction", "|black-box − surrogate|"]))
with c2:
    st.subheader("SHAP")
    fig = plt.figure()
    shap.plots.waterfall(shap.Explanation(values=S["phi"], base_values=S["base"], data=np.array([obs[f] for f in FEATURES]),
                                          feature_names=FEATURES), max_display=10, show=False)
    plt.gcf().set_size_inches(6.4, 4.6); plt.tight_layout()
    st.pyplot(plt.gcf()); plt.close("all")
    st.markdown("**SHAP diagnostics** — output scale: **probability of default (class 1)**, not log-odds")
    st.table(pd.DataFrame({"value": [f"{S['base']:.4f}", f"{S['phi'].sum():+.4f}", f"{S['reconstructed']:.6f}",
                                     f"{S['model_output']:.6f}", f"{S['abs_error']:.2e}"]},
                          index=["Baseline E[f(x)] (expected value)", "Sum of SHAP values", "Reconstructed output (baseline + sum)",
                                 "Model output f(x)", "Absolute reconstruction error"]))

# ---------------------------------------------------------------- agreement
st.header("3 · Do LIME and SHAP agree?")
c = st.columns(3)
c[0].metric("Top-3 feature agreement", f"{G['topk_agreement']:.2f}", help="|top-3 SHAP ∩ top-3 LIME| / 3, ranked by absolute importance")
c[1].metric("Directional agreement (shared features)", "n/a" if np.isnan(G["directional_agreement"]) else f"{G['directional_agreement']:.2f}")
c[2].metric("Rank correlation of |importance| (all 23)", f"{G['rank_spearman_abs']:.2f}")
st.write(f"**SHAP top-3:** {', '.join(G['shap_top'])}  \n**LIME top-3:** {', '.join(G['lime_top'])}  \n"
         f"**Shared:** {', '.join(G['shared']) or 'none'}")
with st.expander("Full feature-by-feature comparison"):
    st.dataframe(T.assign(feature=T.feature.map(lambda f: f"{f} – {READABLE[f]}")).round(5), use_container_width=True)

# ---------------------------------------------------------------- plain language
st.header("4 · What does this mean? (plain language)")


def phrase(f):
    v = obs[f]
    if f.startswith("PAY_") and not f.startswith("PAY_AMT"):
        return f"{READABLE[f].lower()} was “{PAY_LABELS.get(v, v).split(': ')[1]}”"
    if f in ("SEX", "EDUCATION", "MARRIAGE"):
        return f"{READABLE[f].lower()}: {({'SEX': SEX_LABELS, 'EDUCATION': EDU_LABELS, 'MARRIAGE': MAR_LABELS}[f])[v].lower()}"
    if f == "AGE":
        return f"age {v}"
    return f"{READABLE[f].lower()} of NT${v:,}"


up = T[T.shap > 0].nlargest(3, "shap").feature.tolist()
down = T[T.shap < 0].nsmallest(3, "shap").feature.tolist()
risk = "above" if p >= THR else "below"
st.markdown(
    f"The model estimates a **{p:.0%} chance** that this client misses next month's payment, compared with about "
    f"{meta['base_rate_train']:.0%} for an average client. That is {risk} the cut-off of {THR:.0%}, so the client would be "
    f"**{'flagged as high risk' if p >= THR else 'treated as lower risk'}**.\n\n"
    + (f"- Things that **raised** the estimate most: {'; '.join(phrase(f) for f in up)}.\n" if up else "")
    + (f"- Things that **lowered** it most: {'; '.join(phrase(f) for f in down)}.\n" if down else "")
    + f"- A second, independent method (LIME) agrees on **{len(G['shared'])} of the 3** most important factors"
    + (f", and its local approximation fits the model {'well' if L['fidelity_r2'] >= 0.5 else 'only loosely'} "
       f"(R² = {L['fidelity_r2']:.2f})." ))
st.warning(
    "**Limitations.** These explanations describe how *this model* reacts to the inputs — not what causes default in "
    "real life, and not what the client should change. Bill amounts and repayment statuses of different months are "
    "strongly correlated, so credit can be split between them somewhat arbitrarily. SHAP values are measured relative "
    f"to a reference group of {meta['shap_background_size']} training clients; LIME relies on random perturbations and "
    "a simple local approximation, so its weights can change with the seed and are less trustworthy when its R² is low. "
    "The data come from one Taiwanese bank in 2005 and include sensitive attributes (sex, age, marital status); "
    "the model must not be used for real credit decisions.")

with st.expander("Model card / reproducibility"):
    st.json({k: meta[k] for k in ["final_model", "params", "selection_rule", "threshold", "threshold_rule", "cv_roc_auc",
                                  "cv_roc_auc_std", "test", "baseline_test_roc_auc", "auc_gain_over_logreg_bootstrap",
                                  "trained_utc", "versions"]})
