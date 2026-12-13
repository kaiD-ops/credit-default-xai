"""Model factory + hyperparameter search spaces. Every model takes the 23 ORIGINAL features as input,
so LIME and SHAP explanations always map straight back to what the user typed in.
Scaling / encoding live inside sklearn Pipelines, so they are re-fitted inside every CV fold (no leakage)."""
import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .config import AMOUNTS, DEMOGRAPHIC, FEATURES, SEED

OTHER_NUM = [f for f in FEATURES if f not in AMOUNTS and f not in DEMOGRAPHIC]   # AGE + PAY_*


def signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))          # bill amounts can be negative


def _preprocessor():
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), DEMOGRAPHIC),
        ("amt", make_pipeline(FunctionTransformer(signed_log1p, feature_names_out="one-to-one"), StandardScaler()), AMOUNTS),
        ("num", StandardScaler(), OTHER_NUM)])


def build(name: str, params: dict | None = None):
    if name == "logreg":
        m = Pipeline([("pre", _preprocessor()), ("clf", LogisticRegression(max_iter=3000))])
    elif name == "mlp":
        m = Pipeline([("pre", _preprocessor()),
                      ("clf", MLPClassifier(early_stopping=True, max_iter=300, random_state=SEED))])
    elif name == "rf":
        m = RandomForestClassifier(random_state=SEED, n_jobs=1)
    elif name == "xgb":
        from xgboost import XGBClassifier
        m = XGBClassifier(tree_method="hist", eval_metric="logloss", random_state=SEED, n_jobs=1)
    elif name == "lgbm":
        from lightgbm import LGBMClassifier
        m = LGBMClassifier(random_state=SEED, n_jobs=1, verbose=-1)
    else:
        raise ValueError(name)
    if params:
        params = {k: tuple(v) if k.endswith("hidden_layer_sizes") else v for k, v in params.items()}
        m.set_params(**params)
    return m


SPACES = {
    "logreg": ({"clf__C": loguniform(1e-3, 1e2)}, 12),
    "rf": ({"n_estimators": [150, 250, 400], "max_depth": [None, 8, 12, 16], "min_samples_leaf": [1, 5, 10, 20, 40],
            "max_features": ["sqrt", 0.3, 0.5]}, 12),
    "xgb": ({"n_estimators": [100, 200, 300, 400, 600], "learning_rate": loguniform(0.01, 0.3), "max_depth": randint(2, 8),
             "min_child_weight": randint(1, 20), "subsample": uniform(0.6, 0.4), "colsample_bytree": uniform(0.5, 0.5),
             "reg_lambda": loguniform(0.1, 20)}, 25),
    "lgbm": ({"n_estimators": [100, 200, 400, 600, 800], "learning_rate": loguniform(0.01, 0.2), "num_leaves": randint(8, 64),
              "min_child_samples": randint(10, 150), "subsample": uniform(0.6, 0.4), "subsample_freq": [1],
              "colsample_bytree": uniform(0.5, 0.5), "reg_lambda": loguniform(0.1, 20)}, 25),
    "mlp": ({"clf__hidden_layer_sizes": [(32,), (64,), (64, 32), (128, 64)], "clf__alpha": loguniform(1e-5, 1e-1),
             "clf__learning_rate_init": loguniform(1e-4, 1e-2), "clf__batch_size": [128, 256]}, 10),
}
BLACK_BOX = ["rf", "xgb", "lgbm", "mlp"]
LABEL = {"logreg": "Logistic regression (baseline)", "rf": "Random forest", "xgb": "XGBoost", "lgbm": "LightGBM", "mlp": "MLP"}
