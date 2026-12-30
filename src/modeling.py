"""Random Forest pipeline, joint-stratified folds and group fairness metrics."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from design import CATEGORICAL, FEATURES, NUMERIC


def build_pipeline(config: dict, seed: int, params: dict | None = None) -> Pipeline:
    """Unfitted pipeline. RF uses one thread: parallelism lives outside the model."""
    encode = ColumnTransformer(
        [("numeric", "passthrough", NUMERIC),
         ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
          CATEGORICAL)], remainder="drop", sparse_threshold=0)
    forest = RandomForestClassifier(**config["rf_fixed"], **(params or {}),
                                    random_state=seed, n_jobs=1)
    return Pipeline([("encode", encode), ("rf", forest)])


def joint_folds(pool: pd.DataFrame, config: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    """Positional CV folds stratified by SEX x Y; SEX is never a model input."""
    joint = pool["group"] + pool["y"].astype(str)
    folds = StratifiedKFold(config["tuning"]["n_splits"], shuffle=True,
                            random_state=config["tuning"]["seed"])
    return list(folds.split(np.zeros(len(pool)), joint))


def predict(model: Pipeline, data: pd.DataFrame) -> tuple[np.ndarray, int]:
    """Class 1 iff p(1) > 0.5, using sklearn's own predict as GridSearchCV does.

    Also returns how many rows differ from the explicit rule (rounding at a tie).
    """
    predicted = model.predict(data[FEATURES])
    explicit = model.predict_proba(data[FEATURES])[:, 1] > 0.5
    return predicted, int((predicted != explicit).sum())


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else float("nan")


def evaluate(y: np.ndarray, predicted: np.ndarray, group: np.ndarray) -> dict:
    """Counts, rates and signed gaps (B - A). Undefined rates are NaN and flagged."""
    y, predicted, group = map(np.asarray, (y, predicted, group))
    if not len(y) == len(predicted) == len(group):
        raise ValueError("Length mismatch")
    if not (set(y) | set(predicted)) <= {0, 1} or not set(group) <= {"A", "B"}:
        raise ValueError("Labels must be 0/1 and groups A/B")
    out, total = {}, dict.fromkeys(("tp", "fn", "fp", "tn"), 0)
    for g in "AB":
        m = group == g
        n = {"tp": int((m & (y == 1) & (predicted == 1)).sum()),
             "fn": int((m & (y == 1) & (predicted == 0)).sum()),
             "fp": int((m & (y == 0) & (predicted == 1)).sum()),
             "tn": int((m & (y == 0) & (predicted == 0)).sum())}
        total = {k: total[k] + v for k, v in n.items()}
        out.update({f"{k}_{g}": v for k, v in n.items()})
        out[f"n_positive_{g}"], out[f"n_negative_{g}"] = n["tp"] + n["fn"], n["fp"] + n["tn"]
        out[f"tpr_{g}"] = _rate(n["tp"], n["tp"] + n["fn"])
        out[f"fpr_{g}"] = _rate(n["fp"], n["fp"] + n["tn"])
        out[f"ba_{g}"] = (out[f"tpr_{g}"] + 1 - out[f"fpr_{g}"]) / 2
    tpr = _rate(total["tp"], total["tp"] + total["fn"])
    fpr = _rate(total["fp"], total["fp"] + total["tn"])
    out["ba"] = (tpr + 1 - fpr) / 2
    out["eod"], out["fprd"] = out["tpr_B"] - out["tpr_A"], out["fpr_B"] - out["fpr_A"]
    out["abs_eod"], out["abs_fprd"] = abs(out["eod"]), abs(out["fprd"])
    out["undefined_rate"] = bool(np.isnan([out["ba"], out["eod"], out["fprd"]]).any())
    return out
