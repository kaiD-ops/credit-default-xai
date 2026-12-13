"""Write requirements.txt with the EXACT versions installed here (artifacts must be loaded with the same versions)."""
from importlib.metadata import version

from .config import ROOT

PKGS = ["numpy", "pandas", "scikit-learn", "scipy", "lightgbm", "xgboost", "shap", "lime", "streamlit",
        "matplotlib", "joblib", "cloudpickle", "xlrd", "openpyxl"]
lines = []
for p in PKGS:
    try:
        lines.append(f"{p}=={version(p)}")
    except Exception:
        print("skipping (not installed):", p)
(ROOT / "requirements.txt").write_text("\n".join(lines) + "\n")
print((ROOT / "requirements.txt").read_text())
