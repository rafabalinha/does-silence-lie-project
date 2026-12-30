"""Data, fixed partition, training samples and single-feature masks.

Group A = female (SEX=2), group B = male (SEX=1); y=1 is default next month.
Every random draw has its own named stream, so changing one never shifts another.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config.json"
RESULTS = ROOT / "results"
DATA = ROOT / "data"
RAW_DATA = DATA / "data.csv"
RAW_SHA256 = "45bcf4df62ff2e237a74eb155cabfb4bbbc171219a0637daef44fdad07503dd0"
STRATA = [("A", 1), ("A", 0), ("B", 1), ("B", 0)]
PARTITIONS = ("train_pool", "validation", "test")
STREAMS = {"partition": 0, "sample": 1, "mask": 2}
PAY_STATUS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
CATEGORICAL = ["EDUCATION", "MARRIAGE", *PAY_STATUS]
NUMERIC = ["LIMIT_BAL", "AGE", *[f"BILL_AMT{i}" for i in range(1, 7)],
           *[f"PAY_AMT{i}" for i in range(1, 7)]]
FEATURES = NUMERIC + CATEGORICAL        # 22 predictors: no ID, SEX or target
# Documented order of X1-X23, to catch a changed metadata file.
RAW_ORDER = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE", *PAY_STATUS, *NUMERIC[2:]]


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def load_config(path: Path = CONFIG_PATH) -> dict:
    return json.loads(Path(path).read_text())


def rng(seed: int, stream: str, *key: int) -> np.random.Generator:
    return np.random.default_rng(
        np.random.SeedSequence(seed, spawn_key=(STREAMS[stream], *key)))


def read_dataset() -> tuple[pd.DataFrame, list[dict]]:
    metadata = json.loads((DATA / "uci_metadata.json").read_text())["data"]
    df = pd.read_csv(RAW_DATA)
    assert list(df.columns) == [v["name"] for v in metadata["variables"]]
    return df, metadata["variables"]


def load_data() -> pd.DataFrame:
    """Verified raw data indexed by ID: the 22 features plus `group` and `y`."""
    if sha256(RAW_DATA.read_bytes()) != RAW_SHA256:
        raise ValueError("UCI 350 checksum mismatch")
    df, variables = read_dataset()
    names = {v["name"]: v["description"] for v in variables if v["role"] == "Feature"}
    if names != {f"X{i}": name for i, name in enumerate(RAW_ORDER, start=1)}:
        raise ValueError("UCI 350 metadata does not match the documented column names")
    df = df.rename(columns=names).set_index("ID").sort_index()
    df["group"] = df["SEX"].map({2: "A", 1: "B"})
    df = df.rename(columns={"Y": "y"})
    if not df.index.is_unique or df.isna().any().any() or set(df["y"]) != {0, 1}:
        raise ValueError("Unexpected IDs, missing values or labels in UCI 350")
    df[NUMERIC] = df[NUMERIC].astype(float)
    return df[FEATURES + ["group", "y"]]


def stratum_ids(df: pd.DataFrame, group: str, y: int) -> np.ndarray:
    return df.index[(df["group"] == group) & (df["y"] == y)].to_numpy()


def make_partition(df: pd.DataFrame, config: dict) -> pd.Series:
    """Fixed split: one permutation per stratum, cut into disjoint slices."""
    partition = pd.Series("train_pool", index=df.index, name="partition")
    for k, (group, y) in enumerate(STRATA):
        n = config["holdout_counts"][f"{group}{y}"]
        order = rng(config["split_seed"], "partition", k).permutation(stratum_ids(df, group, y))
        if len(order) <= 2 * n:
            raise ValueError(f"Stratum {group}{y} too small")
        partition[order[:n]] = "validation"
        partition[order[n:2 * n]] = "test"
    return partition


def quotas(n: int, share_a: float, rate: dict) -> dict:
    """Integer stratum quotas; n must be a multiple of 10 so group sizes are exact."""
    size = {"A": round(n * share_a)}
    size["B"] = n - size["A"]
    positive = {g: round(size[g] * rate[g]) for g in size}
    return {(g, y): positive[g] if y else size[g] - positive[g] for g, y in STRATA}


def train_quotas(share_a: float, config: dict) -> dict:
    rate = {g: pos / total for g, (pos, total) in config["population_positive"].items()}
    return quotas(config["train_n"], share_a, rate)


def draw_sample(pool: pd.DataFrame, share_a: float, seed: int, config: dict) -> pd.DataFrame:
    """Training sample without replacement; prefixes maximise overlap across shares."""
    wanted, chosen = train_quotas(share_a, config), []
    for k, (group, y) in enumerate(STRATA):
        order = rng(seed, "sample", k).permutation(stratum_ids(pool, group, y))
        if wanted[group, y] > len(order):
            raise ValueError(f"Infeasible quota for {group}{y} at share {share_a}")
        chosen.append(order[:wanted[group, y]])
    return pool.loc[np.sort(np.concatenate(chosen))]


def mask_quotas(n_a: int, n_b: int, rate: float, gap: float) -> dict:
    """Missing cells per group, with gap = r_B - r_A; B takes any rounding residual."""
    w_a = n_a / (n_a + n_b)
    r = {"A": rate - (1 - w_a) * gap, "B": rate + w_a * gap}
    if any(not -1e-9 <= x <= 1 + 1e-9 for x in r.values()):
        raise ValueError(f"Infeasible group rates {r}")
    masked_a = round(n_a * r["A"])
    masked = {"A": masked_a, "B": round((n_a + n_b) * rate) - masked_a}
    if not (0 <= masked["A"] <= n_a and 0 <= masked["B"] <= n_b):
        raise ValueError(f"Infeasible mask quotas {masked}")
    return masked


def apply_mask(sample: pd.DataFrame, rate: float, gap: float, seed: int,
               feature: str) -> pd.DataFrame:
    """Copy of `sample` with `feature` masked at random within each group.

    The order depends only on seed and representation, so masks are nested.
    """
    if feature not in FEATURES or not sample.index.is_unique:
        raise ValueError("Mask needs a model feature and unique IDs")
    if sample[feature].isna().any() or not set(sample["group"]) <= {"A", "B"}:
        raise ValueError("Sample already masked, or unknown group")
    ids = {g: sample.index[sample["group"] == g].to_numpy() for g in "AB"}
    masked = mask_quotas(len(ids["A"]), len(ids["B"]), rate, gap)
    out = sample.copy()
    for k, g in enumerate("AB"):
        order = rng(seed, "mask", len(ids["A"]), k).permutation(ids[g])
        out.loc[order[:masked[g]], feature] = np.nan
    return out
