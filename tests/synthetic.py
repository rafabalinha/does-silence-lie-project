"""Invented data and a stub model, so that tests never score the real test set."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import design                                                          # noqa: E402

SMALL = {"n_estimators": 4, "max_depth": 4}


def synthetic_data() -> pd.DataFrame:
    """30,000 invented rows with the real stratum sizes; no real value or label is used."""
    rng = np.random.default_rng(0)
    strata = [("A", 1, 3763), ("A", 0, 14349), ("B", 1, 2873), ("B", 0, 9015)]
    rows = rng.permutation([(g, y) for g, y, n in strata for _ in range(n)])
    df = pd.DataFrame({name: rng.integers(1, 1000, 30000).astype(float)
                       for name in design.NUMERIC}, index=pd.RangeIndex(1, 30001, name="ID"))
    for name in design.CATEGORICAL:
        df[name] = rng.integers(0, 4, 30000)
    df["group"], df["y"] = rows[:, 0], rows[:, 1].astype(int)
    return df


class StubModel:
    """Deterministic predictions that depend on seed and mask; records what it saw."""
    seen = []

    def __init__(self, config, seed, params):
        self.seed = seed

    def fit(self, x, y):
        self.shift = self.seed + int(x["LIMIT_BAL"].isna().sum())
        return self

    def predict(self, x):
        StubModel.seen.append(x.index)
        return ((x["AGE"] + self.shift) % 3 == 0).astype(int).to_numpy()

    def predict_proba(self, x):
        p = ((x["AGE"] + self.shift) % 3 == 0).to_numpy() * 0.8 + 0.1
        return np.column_stack([1 - p, p])
