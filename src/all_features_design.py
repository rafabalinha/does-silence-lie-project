"""Missing cells anywhere in the 22 predictors, in training rows only.

The rate r is a fraction of all predictor cells here; in the single-feature design it is a
fraction of LIMIT_BAL. Samples, partition, encoder and model are the same in both designs.
"""
from fractions import Fraction

import numpy as np
import pandas as pd

import integrity
from design import CATEGORICAL, FEATURES
from integrity import require, stratum_counts

MASK_STREAM = 3                     # design.STREAMS already uses 0-2


def cell_quotas(n_a: int, n_b: int, rate: float, gap: float) -> dict:
    """Exact missing cells per group, gap = r_B - r_A. Never rounds or clips."""
    w_a, r, d = Fraction(n_a, n_a + n_b), Fraction(str(rate)), Fraction(str(gap))
    rates = {"A": r - (1 - w_a) * d, "B": r + w_a * d}
    out = {}
    for g, n in (("A", n_a), ("B", n_b)):
        quota = n * len(FEATURES) * rates[g]
        require(0 <= rates[g] <= 1 and quota.denominator == 1,
                f"Quota not an exact feasible integer: group {g}, rate {rate}, gap {gap}")
        out[g] = int(quota)
    return out


def mask_cells(sample: pd.DataFrame, rate: float, gap: float, seed: int) -> pd.DataFrame:
    """Copy of `sample` with cells drawn uniformly without replacement within each group.

    One permutation of the group's row x column positions (rows by ID, columns in FEATURES
    order) per seed, representation and group; every quota takes a prefix, so masks nest.
    Feature values and labels are never read. Categorical codes become floats to hold NaN.
    """
    require(sample.index.is_unique and sample.index.is_monotonic_increasing,
            "Sample IDs must be unique and ascending")
    require(set(sample["group"]) == {"A", "B"} and not sample.isna().any().any(),
            "Sample already masked, or unexpected groups")
    rows = {g: np.flatnonzero(sample["group"] == g) for g in "AB"}
    quotas = cell_quotas(len(rows["A"]), len(rows["B"]), rate, gap)
    missing = np.zeros((len(sample), len(FEATURES)), dtype=bool)
    for k, g in enumerate("AB"):
        stream = np.random.SeedSequence(seed, spawn_key=(MASK_STREAM, len(rows["A"]), k))
        order = np.random.default_rng(stream).permutation(len(rows[g]) * len(FEATURES))
        row, column = np.divmod(order[:quotas[g]], len(FEATURES))
        missing[rows[g][row], column] = True
    out = sample.astype({name: float for name in CATEGORICAL})
    out[FEATURES] = out[FEATURES].mask(missing)
    return out


def expected_design(cell: dict, config: dict) -> dict:
    """Counts of the matching single-feature cell, with 22 eligible cells per row."""
    out = integrity.expected_design(cell, config)
    for g in "AB":
        out[f"n_cells_{g}"] = (out[f"n_train_{g}1"] + out[f"n_train_{g}0"]) * len(FEATURES)
        out[f"n_masked_{g}"] *= len(FEATURES)
    out["whole_matrix_rate"] = (out["n_masked_A"] + out["n_masked_B"]) / (
        out["n_cells_A"] + out["n_cells_B"])
    return out


def check_training(train: pd.DataFrame, pool: pd.DataFrame, cell: dict, config: dict) -> None:
    """Pool rows, exact quotas, complete group and label, observed cells unaltered."""
    require(train.index.is_unique and train.index.isin(pool.index).all(),
            "Repeated training IDs, or rows from outside the pool")
    source = pool.loc[train.index]
    require(list(train.columns) == list(pool.columns), "Unexpected training columns")
    require(train[["group", "y"]].equals(source[["group", "y"]]), "Group or label altered")
    missing = train[FEATURES].isna().to_numpy()
    values, original = (x[FEATURES].to_numpy(float) for x in (train, source))
    require(np.array_equal(values[~missing], original[~missing]), "Observed values altered")
    expected, strata = expected_design(cell, config), stratum_counts(train)
    require(all(n == expected[f"n_train_{s}"] for s, n in strata.items()),
            "Training quota differs")
    for g in "AB":
        require(int(missing[train["group"] == g].sum()) == expected[f"n_masked_{g}"],
                f"Mask quota differs for group {g}")


def mask_counts(train: pd.DataFrame) -> list[dict]:
    """Realized missing cells per group and feature. Not forced to be equal."""
    by_group = train[FEATURES].isna().groupby(train["group"]).sum()
    return [{"group": g, "n_rows": int((train["group"] == g).sum()),
             **{f: int(by_group.loc[g, f]) for f in FEATURES}} for g in "AB"]


def encoding(train: pd.DataFrame, sample: pd.DataFrame) -> dict:
    """What the existing encoder will produce: width, and codes that masking removed.

    A code absent from training becomes all zeros at evaluation (handle_unknown="ignore").
    """
    width = len(FEATURES) - len(CATEGORICAL) + sum(
        train[c].nunique(dropna=False) for c in CATEGORICAL)
    lost = sum(sample[c].nunique() - train[c].nunique() for c in CATEGORICAL)
    return {"n_encoded": int(width), "n_codes_lost": int(lost)}
