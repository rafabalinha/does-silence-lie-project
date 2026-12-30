"""Integrity checks for the experiment. Every check raises ValueError on failure.

Expected quotas and metrics are derived here with exact fractions or directly from
confusion counts, not with the functions in design.py and modeling.py they verify.
"""
import ast
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid

from design import FEATURES, PARTITIONS, load_config, make_partition, sha256
from modeling import joint_folds

TOL = 1e-12
VERSION_KEYS = ("python", "numpy", "pandas", "scikit_learn", "scipy", "joblib")
MASK_FEATURE = "LIMIT_BAL"          # the only feature masked in this design
# Every stage must run on the code recorded when the parameters were selected.
SOURCES = ("design.py", "modeling.py", "pipeline.py", "integrity.py")
EXECUTION_ONLY = {"n_jobs"}         # config keys that cannot change any result
CELL_KEYS = ["seed", "share_a", "scenario", "rate", "gap"]
COUNT_KEYS = [f"{k}_{g}" for g in "AB" for k in ("tp", "fn", "fp", "tn")]
METRIC_KEYS = [f"{k}_{g}" for g in "AB" for k in ("tpr", "fpr", "ba")] + [
    "ba", "eod", "fprd", "abs_eod", "abs_fprd"]
DELTA_KEYS = [f"delta_{m}_vs_{ref}" for ref in ("baseline", "equal")
              for m in ("ba", "abs_eod", "abs_fprd")]
DESIGN_COUNTS = ["n_train", "n_train_A1", "n_train_A0", "n_train_B1", "n_train_B0",
                 "n_masked_A", "n_masked_B"]
DENOMINATORS = [f"n_{s}_{g}" for g in "AB" for s in ("positive", "negative")]
DESIGN_KEYS = [*DESIGN_COUNTS, "rate_A", "rate_B", "whole_matrix_rate", "train_prevalence"]
RESULT_COLUMNS = ["evaluation_partition", *CELL_KEYS, *DESIGN_KEYS, *COUNT_KEYS,
                  *DENOMINATORS, *METRIC_KEYS, "undefined_rate", "tie_rounding_mismatches",
                  "fit_predict_seconds", *DELTA_KEYS]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_csv(path: Path, **kwargs) -> pd.DataFrame:
    require(Path(path).is_file(), f"Missing artifact: {path}")
    return pd.read_csv(path, **kwargs)


def read_json(path: Path) -> dict:
    require(Path(path).is_file(), f"Missing artifact: {path}")
    return json.loads(Path(path).read_text())


def stratum_counts(df: pd.DataFrame) -> dict:
    return {f"{g}{y}": int(((df["group"] == g) & (df["y"] == y)).sum())
            for g in "AB" for y in (1, 0)}


def require_counts(row: dict, names: list[str]) -> None:
    """Finite, non-negative, integer-valued; checked before any int() conversion."""
    for name in names:
        value = float(row[name])
        require(np.isfinite(value) and value >= 0 and value.is_integer(),
                f"{name}={row[name]} is not a valid count")


def check_config(config: dict) -> None:
    """The configuration in use is the persisted one, except execution-only keys."""
    def scientific(c: dict) -> dict:
        return {k: v for k, v in c.items() if k not in EXECUTION_ONLY}
    require(scientific(config) == scientific(load_config()),
            "Configuration differs from config.json")


# --- data and partition ---------------------------------------------------------

def check_partition(df: pd.DataFrame, partition: pd.Series, config: dict) -> None:
    """Complete, disjoint, exact per stratum and equal to the seeded definition."""
    require(df.index.is_unique and partition.index.is_unique, "Duplicate IDs")
    require(set(partition.index) == set(df.index), "Partition IDs differ from the data")
    require(set(partition) == set(PARTITIONS), "Unexpected partition labels")
    total = stratum_counts(df)
    for name in PARTITIONS:
        n = stratum_counts(df[partition.reindex(df.index) == name])
        for s, held in config["holdout_counts"].items():
            expected = total[s] - 2 * held if name == "train_pool" else held
            require(n[s] == expected, f"{name}/{s}: {n[s]} rows, expected {expected}")
    require(partition.equals(make_partition(df, config)),
            "Partition differs from the seeded definition")


def check_evaluation(evaluation: pd.DataFrame, pool: pd.DataFrame, config: dict) -> None:
    require(evaluation.index.is_unique, "Duplicate evaluation IDs")
    require(not evaluation.index.isin(pool.index).any(), "Evaluation overlaps training pool")
    require(list(evaluation.columns) == FEATURES + ["group", "y"], "Unexpected columns")
    require(not evaluation.isna().any().any(), "Evaluation data must be complete")
    require(stratum_counts(evaluation) == config["holdout_counts"], "Evaluation counts differ")


def check_evaluation_rows(evaluation: pd.DataFrame, source: pd.DataFrame,
                          partition: pd.Series, name: str) -> None:
    """Exactly the rows of partition `name`: same IDs, order, features, groups, labels.

    `source` should be a fresh load_data(), so altered values cannot go unnoticed.
    """
    expected = source[partition.reindex(source.index) == name]
    require(evaluation.index.equals(expected.index), f"Evaluation IDs are not those of {name}")
    require(evaluation.equals(expected), f"Evaluation values differ from the {name} data")


# --- training design ------------------------------------------------------------

def expected_design(cell: dict, config: dict) -> dict:
    """Exact training and mask counts of one cell, from the design formulas."""
    n, w_a = config["train_n"], Fraction(str(cell["share_a"]))
    r, d = Fraction(str(cell["rate"])), Fraction(str(cell["gap"]))
    size = {"A": n * w_a, "B": n * (1 - w_a)}
    masked = {"A": size["A"] * (r - (1 - w_a) * d), "B": size["B"] * (r + w_a * d)}
    out = {"n_train": n}
    for g in "AB":
        require(size[g].denominator == 1 and masked[g].denominator == 1
                and 0 <= masked[g] <= size[g], f"Quota not an exact feasible integer: {cell}")
        positive = round(size[g] * Fraction(*config["population_positive"][g]))
        out.update({f"n_train_{g}1": positive, f"n_train_{g}0": int(size[g]) - positive,
                    f"n_masked_{g}": int(masked[g]), f"rate_{g}": float(masked[g] / size[g])})
    out["whole_matrix_rate"] = float(r / len(FEATURES))
    out["train_prevalence"] = (out["n_train_A1"] + out["n_train_B1"]) / n
    return out


def check_training(train: pd.DataFrame, pool: pd.DataFrame, cell: dict, config: dict) -> None:
    """Exact quotas, pool rows only, and nothing altered except masked LIMIT_BAL."""
    require(config["mask_feature"] == MASK_FEATURE, "Only LIMIT_BAL may be masked")
    require(train.index.is_unique, "Duplicate training IDs")
    require(train.index.isin(pool.index).all(), "Training rows from outside the pool")
    source = pool.loc[train.index]
    rest = [c for c in pool.columns if c != MASK_FEATURE]
    require(list(train.columns) == list(pool.columns) and train[rest].equals(source[rest]),
            "Training data altered outside LIMIT_BAL")
    missing = train[MASK_FEATURE].isna()
    require(train.loc[~missing, MASK_FEATURE].equals(source.loc[~missing, MASK_FEATURE]),
            "Observed LIMIT_BAL values altered")
    expected, n = expected_design(cell, config), stratum_counts(train)
    for s, count in n.items():
        require(count == expected[f"n_train_{s}"], f"Training quota differs for {s}")
    for g in "AB":
        require(int(missing[train["group"] == g].sum()) == expected[f"n_masked_{g}"],
                f"Mask quota differs for group {g}")


# --- tuning artifacts -----------------------------------------------------------

def check_provenance(manifest: dict, current: dict) -> None:
    """Recorded hashes and versions against `current`, computed from the actual files."""
    for key in ("config_sha256", "partition_sha256", "raw_data_sha256", "source_sha256",
                *VERSION_KEYS):
        require(key in manifest, f"Missing provenance: {key}")
        require(manifest[key] == current[key],
                f"{key} changed since run: {manifest[key]} -> {current[key]}")


def check_tuning(folder: Path, pool: pd.DataFrame, config: dict, current: dict) -> dict:
    """Verify the stored grid search end to end and return its frozen parameters."""
    tuning, manifest = config["tuning"], read_json(folder / "manifest.json")
    check_provenance(manifest, current)
    grid = [{k.removeprefix("rf__"): v for k, v in p.items()}
            for p in ParameterGrid({f"rf__{k}": v for k, v in tuning["param_grid"].items()})]
    for key, value in {"n_rows": len(pool), "n_candidates": len(grid), "refit": False,
                       "n_splits": tuning["n_splits"], "scoring": tuning["scoring"],
                       "cv_seed": tuning["seed"], "model_seed": tuning["seed"]}.items():
        require(manifest.get(key) == value, f"Tuning manifest: unexpected {key}")

    cv = read_csv(folder / "cv_results.csv")
    stored = [{k.removeprefix("rf__"): v for k, v in ast.literal_eval(p).items()}
              for p in cv["params"]]
    require(list(cv["candidate"]) == list(range(len(grid))) and stored == grid,
            "Candidate count, order or values differ from the configured grid")
    columns = [f"split{k}_test_score" for k in range(tuning["n_splits"])]
    require([c for c in cv if c.startswith("split")] == columns, "Unexpected fold columns")
    scores = cv[columns].to_numpy(float)
    require(np.isfinite(scores).all(), "Non-finite fold scores")
    mean = cv["mean_test_score"].to_numpy(float)
    require(np.allclose(scores.mean(axis=1), mean, rtol=0, atol=TOL)
            and np.allclose(scores.std(axis=1), cv["std_test_score"], rtol=0, atol=TOL),
            "CV mean or SD does not match the fold scores")
    winner = int(np.argmax(mean))               # first candidate among exact ties
    best = read_json(folder / "best_params.json")
    require(manifest.get("best_candidate") == winner and cv["rank_test_score"][winner] == 1,
            "Recorded winner is not the first best candidate")
    require(best == manifest.get("best_params") == grid[winner],
            "best_params.json, manifest and winning candidate disagree")
    require(abs(manifest["best_mean_cv_balanced_accuracy"] - mean[winner]) <= TOL,
            "Recorded best score differs")
    check_folds(read_csv(folder / "folds.csv"), pool, config)
    return best


def check_folds(stored: pd.DataFrame, pool: pd.DataFrame, config: dict) -> None:
    require(list(stored.columns) == ["ID", "fold"] and stored["ID"].is_unique,
            "Malformed fold file or duplicate IDs")
    require(set(stored["ID"]) == set(pool.index), "Fold IDs differ from the training pool")
    fold_of = stored.set_index("ID")["fold"].reindex(pool.index)
    k = config["tuning"]["n_splits"]
    require(set(fold_of) == set(range(k)), "Unexpected fold labels")
    total = stratum_counts(pool)
    for fold in range(k):
        for s, n in stratum_counts(pool[fold_of == fold]).items():
            require(abs(n - total[s] / k) <= 1, f"Fold {fold} is not stratified for {s}")
    for fold, (_, held_out) in enumerate(joint_folds(pool, config)):
        require((fold_of.iloc[held_out] == fold).all(), "Folds differ from the seeded definition")


# --- experiment output ----------------------------------------------------------

def metrics_from_counts(row: dict) -> dict:
    """All metrics straight from the confusion counts."""
    require_counts(row, COUNT_KEYS)
    out = {}
    for g in "AB":
        tp, fn, fp, tn = (int(row[f"{k}_{g}"]) for k in ("tp", "fn", "fp", "tn"))
        require(tp + fn > 0 and fp + tn > 0, f"Undefined rate for group {g}")
        out[f"tpr_{g}"], out[f"fpr_{g}"] = tp / (tp + fn), fp / (fp + tn)
        out[f"ba_{g}"] = (tp / (tp + fn) + tn / (fp + tn)) / 2
    both = {k: int(row[f"{k}_A"]) + int(row[f"{k}_B"]) for k in ("tp", "fn", "fp", "tn")}
    out["ba"] = (both["tp"] / (both["tp"] + both["fn"])
                 + both["tn"] / (both["tn"] + both["fp"])) / 2
    out["eod"], out["fprd"] = out["tpr_B"] - out["tpr_A"], out["fpr_B"] - out["fpr_A"]
    out["abs_eod"], out["abs_fprd"] = abs(out["eod"]), abs(out["fprd"])
    return out


def check_results(results: pd.DataFrame, config: dict, seeds: list[int], rates: list[float],
                  evaluation_partition: str) -> None:
    """Expected cells only, exact design counts, and recomputed metrics and contrasts."""
    require(set(results.columns) == set(RESULT_COLUMNS) and results.columns.is_unique,
            f"Unexpected columns: {set(results.columns) ^ set(RESULT_COLUMNS)}")
    require((results["evaluation_partition"] == evaluation_partition).all(),
            f"Rows not evaluated on {evaluation_partition}")
    cells = {(s, w, "baseline", 0.0, 0.0) for s in seeds for w in config["shares_a"]} | {
        (s, w, name, r, gap) for s in seeds for w in config["shares_a"] for r in rates
        for name, gap in config["scenarios"].items()}
    keys = list(results[CELL_KEYS].itertuples(index=False, name=None))
    require(len(keys) == len(set(keys)), "Duplicate configurations")
    require(set(keys) == cells, "Configurations differ from the schedule")
    rows = results.to_dict("records")
    recomputed = {}
    for key, row in zip(keys, rows):
        def same(name: str, value: float) -> None:
            require(bool(abs(row[name] - value) <= TOL), f"{key}: {name}={row[name]}, not {value}")

        require_counts(row, [*DESIGN_COUNTS, *DENOMINATORS, *COUNT_KEYS,
                             "tie_rounding_mismatches"])
        for name, value in expected_design(row, config).items():
            same(name, value)
        for g in "AB":
            n_pos, n_neg = config["holdout_counts"][f"{g}1"], config["holdout_counts"][f"{g}0"]
            require(row[f"tp_{g}"] + row[f"fn_{g}"] == row[f"n_positive_{g}"] == n_pos
                    and row[f"fp_{g}"] + row[f"tn_{g}"] == row[f"n_negative_{g}"] == n_neg,
                    f"{key}: wrong denominators for group {g}")
        require(not row["undefined_rate"], f"{key}: undefined rate")
        require(row["tie_rounding_mismatches"] == 0, f"{key}: prediction-rule mismatch")
        require(bool(row["fit_predict_seconds"] >= 0), f"{key}: invalid runtime")
        recomputed[key] = metrics_from_counts(row)
        for name, value in recomputed[key].items():
            same(name, value)
    for key, row in zip(keys, rows):
        seed, share, scenario, rate, _ = key
        references = {"baseline": (seed, share, "baseline", 0.0, 0.0),
                      "equal": (seed, share, "equal", rate, config["scenarios"]["equal"])}
        applies = {"baseline": scenario != "baseline",
                   "equal": scenario not in ("baseline", "equal")}
        for name in DELTA_KEYS:
            metric, ref = name.removeprefix("delta_").split("_vs_")
            if applies[ref]:
                value = recomputed[key][metric] - recomputed[references[ref]][metric]
                require(bool(abs(row[name] - value) <= TOL), f"{key}: wrong {name}")
            else:
                require(bool(np.isnan(row[name])), f"{key}: {name} should be empty")


def check_pilot(out: Path, pool: pd.DataFrame, config: dict, current: dict) -> dict:
    """Verify tuning and pilot artifacts in `out` together; return the frozen parameters."""
    params = check_tuning(out / "tuning", pool, config, current)
    manifest, pilot = read_json(out / "pilot" / "manifest.json"), config["pilot"]
    check_provenance(manifest, current)
    require("tuning_sha256" in manifest, "Missing provenance: tuning_sha256")
    actual = {p.name: sha256(p.read_bytes()) for p in (out / "tuning").iterdir()}
    require(manifest["tuning_sha256"] == actual, "Tuning files differ from the pilot manifest")
    require(manifest.get("params") == params, "Pilot parameters are not the frozen ones")
    check_config(manifest.get("config", {}))
    results = read_csv(out / "pilot" / "pilot_results.csv")
    for key, value in {"evaluation_partition": "validation", "seeds": pilot["seeds"],
                       "n_fits": len(results),
                       "n_evaluation": sum(config["holdout_counts"].values())}.items():
        require(manifest.get(key) == value, f"Pilot manifest: unexpected {key}")
    check_results(results, config, pilot["seeds"], pilot["rates"], "validation")
    return params
