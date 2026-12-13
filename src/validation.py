"""Input validation for a single observation. Errors block prediction; warnings are shown but allowed."""
import math

from .config import BILL_AMT, EDU_LABELS, FEATURES, MAR_LABELS, PAY_AMT, PAY_LABELS, SEX_LABELS

ALLOWED = {"SEX": set(SEX_LABELS), "EDUCATION": set(EDU_LABELS), "MARRIAGE": set(MAR_LABELS),
           **{f"PAY_{i}": set(PAY_LABELS) for i in range(1, 7)}}


def validate(obs: dict, meta: dict):
    errors, warnings = [], []
    missing = [f for f in FEATURES if f not in obs]
    if missing:
        return [f"Missing features: {', '.join(missing)}"], []
    clean = {}
    for f in FEATURES:
        try:
            v = float(obs[f])
        except (TypeError, ValueError):
            errors.append(f"{f}: '{obs[f]}' is not a number"); continue
        if math.isnan(v) or math.isinf(v):
            errors.append(f"{f}: value is missing / not finite"); continue
        if v != int(v):
            errors.append(f"{f}: must be a whole number (got {v})"); continue
        clean[f] = int(v)
    if errors:
        return errors, warnings
    for f, allowed in ALLOWED.items():
        if clean[f] not in allowed:
            errors.append(f"{f}: {clean[f]} is not a valid code (allowed: {sorted(allowed)})")
    if clean["LIMIT_BAL"] <= 0:
        errors.append("LIMIT_BAL: credit limit must be positive")
    if not 18 <= clean["AGE"] <= 100:
        errors.append("AGE: must be between 18 and 100")
    for f in PAY_AMT:
        if clean[f] < 0:
            errors.append(f"{f}: payment amount cannot be negative")
    lo_hi = meta.get("ranges", {})
    for f in FEATURES:
        if f in lo_hi and not lo_hi[f][0] <= clean[f] <= lo_hi[f][1]:
            warnings.append(f"{f}={clean[f]:,} is outside the training range {lo_hi[f][0]:,.0f}–{lo_hi[f][1]:,.0f}; "
                            "the model is extrapolating, so treat the prediction with caution.")
    if max(clean[f] for f in BILL_AMT) > 3 * clean["LIMIT_BAL"]:
        warnings.append("A bill amount is more than 3× the credit limit — unusual; please double-check.")
    return errors, warnings if not errors else []
