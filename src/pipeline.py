"""Setup stages and the fitting code shared by both experiments.

Usage: python src/pipeline.py {partition,tune,pilot}

partition  fixed split into training pool, validation and test
tune       grid search on the training pool; its parameters are used by every later model
pilot      12 models scored on validation only
A stage never overwrites its results and publishes nothing unless its checks pass.
"""
import argparse
import json
import platform
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.model_selection import GridSearchCV

from design import (CONFIG_PATH, FEATURES, RAW_DATA, RESULTS, ROOT, apply_mask, draw_sample,
                    load_config, load_data, make_partition, sha256)
from integrity import (SOURCES, check_config, check_evaluation, check_evaluation_rows,
                       check_partition, check_results, check_training, check_tuning, read_csv,
                       require)
from modeling import build_pipeline, evaluate, joint_folds, predict

DELTAS = ("ba", "abs_eod", "abs_fprd")
SETUP = RESULTS / "setup"


def write_json(path: Path, content: dict) -> None:
    path.write_text(json.dumps(content, indent=2) + "\n")


def provenance(out: Path) -> dict:
    return {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__, "joblib": joblib.__version__,
            "config_sha256": sha256(CONFIG_PATH.read_bytes()),
            "partition_sha256": sha256((out / "partition" / "partition.csv").read_bytes()),
            "raw_data_sha256": sha256(RAW_DATA.read_bytes()),
            "source_sha256": {name: sha256((ROOT / "src" / name).read_bytes())
                              for name in SOURCES}}


def require_empty(path: Path) -> Path:
    if path.exists() and any(path.iterdir()):
        raise SystemExit(f"{path} already has results; not overwriting")
    return path


@contextmanager
def publish(folder: Path):
    """Write to a temporary sibling and rename it only if the block succeeds."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".tmp_") as tmp:
        draft = Path(tmp) / folder.name
        draft.mkdir()
        yield draft
        require_empty(folder)
        draft.rename(folder)


def load_partition(out: Path, df: pd.DataFrame, config: dict) -> pd.Series:
    """Stored ID assignment, fully checked against data, config and seed."""
    stored = read_csv(out / "partition" / "partition.csv")
    require(list(stored.columns) == ["ID", "partition"], "Malformed partition file")
    stored = stored.set_index("ID")["partition"]
    check_partition(df, stored, config)
    return stored


def run_partition(out: Path, config: dict) -> None:
    check_config(config)
    folder = require_empty(out / "partition")
    df = load_data()
    partition = make_partition(df, config)
    check_partition(df, partition, config)
    counts = df.groupby([partition, "group", "y"]).size().rename("n").reset_index()
    with publish(folder) as draft:
        partition.to_csv(draft / "partition.csv")
        counts.to_csv(draft / "partition_counts.csv", index=False)
    print(counts.to_string(index=False))


def run_tune(out: Path, config: dict) -> None:
    check_config(config)
    folder = require_empty(out / "tuning")
    df = load_data()
    pool = df[load_partition(out, df, config) == "train_pool"]
    folds, tuning = joint_folds(pool, config), config["tuning"]
    grid = {f"rf__{name}": values for name, values in tuning["param_grid"].items()}
    search = GridSearchCV(build_pipeline(config, tuning["seed"]), grid, cv=folds,
                          scoring=tuning["scoring"], refit=False, error_score="raise",
                          n_jobs=config["n_jobs"])
    start = time.perf_counter()
    search.fit(pool[FEATURES], pool["y"])
    seconds = time.perf_counter() - start

    # sklearn gives equal means the same rank and best_index_ is the first of them.
    best = {k.removeprefix("rf__"): v for k, v in search.best_params_.items()}
    fold_of = pd.Series(-1, index=pool.index, name="fold")
    for k, (_, held_out) in enumerate(folds):
        fold_of.iloc[held_out] = k
    versions = provenance(out)
    with publish(folder) as draft:
        pd.DataFrame(search.cv_results_).to_csv(draft / "cv_results.csv",
                                                index_label="candidate")
        write_json(draft / "best_params.json", best)
        fold_of.to_csv(draft / "folds.csv")
        write_json(draft / "manifest.json", {
            **versions, "data": "train_pool only, complete, natural composition",
            "n_rows": len(pool), "n_candidates": len(search.cv_results_["params"]),
            "n_splits": len(folds), "cv_seed": tuning["seed"], "model_seed": tuning["seed"],
            "scoring": tuning["scoring"], "refit": False, "best_params": best,
            "best_candidate": int(search.best_index_),
            "best_mean_cv_balanced_accuracy": float(search.best_score_),
            "candidates_tied_for_best": int((search.cv_results_["rank_test_score"] == 1).sum()),
            "n_jobs": config["n_jobs"], "wall_seconds": round(seconds, 1)})
        check_tuning(draft, pool, config, versions)
    print(f"Best {best}, CV BA {search.best_score_:.4f}, {seconds:.0f} s")


def configurations(config: dict, rates: list[float]) -> list[dict]:
    """Baseline plus every rate x scenario, for each representation."""
    cells = [("baseline", 0.0, 0.0)] + [(name, r, gap) for r in rates
                                        for name, gap in config["scenarios"].items()]
    return [{"share_a": share, "scenario": name, "rate": r, "gap": gap}
            for share in config["shares_a"] for name, r, gap in cells]


def run_cell(cell: dict, seed: int, pool: pd.DataFrame, evaluation: pd.DataFrame,
             params: dict, config: dict, capture: dict | None = None) -> dict:
    """Fit and score one cell. `capture`, if given, receives the very objects used."""
    sample = draw_sample(pool, cell["share_a"], seed, config)
    feature = config["mask_feature"]
    train = apply_mask(sample, cell["rate"], cell["gap"], seed, feature)
    check_training(train, pool, cell, config)
    check_evaluation(evaluation, pool, config)
    before = evaluation.copy()
    start = time.perf_counter()
    model = build_pipeline(config, seed, params).fit(train[FEATURES], train["y"])
    predicted, mismatches = predict(model, evaluation)
    seconds = time.perf_counter() - start
    require(evaluation.equals(before), "Evaluation data changed while predicting")
    if capture is not None:
        capture.update(train=train, evaluation_ids=evaluation.index, predicted=predicted)
    row = {"seed": seed, **cell, "n_train": len(train)}
    for g in "AB":
        in_group = train[train["group"] == g]
        n_masked = int(in_group[feature].isna().sum())
        row.update({f"n_train_{g}1": int((in_group["y"] == 1).sum()),
                    f"n_train_{g}0": int((in_group["y"] == 0).sum()),
                    f"n_masked_{g}": n_masked, f"rate_{g}": n_masked / len(in_group)})
    row["whole_matrix_rate"] = float(train[FEATURES].isna().to_numpy().mean())
    row["train_prevalence"] = float(train["y"].mean())
    return {**row, **evaluate(evaluation["y"], predicted, evaluation["group"]),
            "tie_rounding_mismatches": mismatches, "fit_predict_seconds": round(seconds, 2)}


def add_paired_changes(results: pd.DataFrame) -> pd.DataFrame:
    """Differences from the same seed and representation's baseline and Equal cells."""
    results = results.copy()
    baseline = results[results.scenario == "baseline"].set_index(["seed", "share_a"])
    equal = results[results.scenario == "equal"].set_index(["seed", "share_a", "rate"])
    for i, row in results.iterrows():
        for name in DELTAS:
            if row.scenario != "baseline":
                reference = baseline.loc[(row.seed, row.share_a), name]
                results.loc[i, f"delta_{name}_vs_baseline"] = row[name] - reference
            if row.scenario in ("moderate", "high"):
                reference = equal.loc[(row.seed, row.share_a, row.rate), name]
                results.loc[i, f"delta_{name}_vs_equal"] = row[name] - reference
    return results


def run_pilot(out: Path, config: dict) -> None:
    pilot = config["pilot"]
    if pilot["evaluation_partition"] != "validation":
        raise ValueError("The pilot may only be evaluated on validation")
    check_config(config)
    folder = require_empty(out / "pilot")
    df = load_data()
    partition = load_partition(out, df, config)
    pool, validation = df[partition == "train_pool"], df[partition == "validation"]
    versions = provenance(out)
    params = check_tuning(out / "tuning", pool, config, versions)
    check_evaluation_rows(validation, load_data(), partition, "validation")
    start = time.perf_counter()
    rows = joblib.Parallel(n_jobs=config["n_jobs"])(
        joblib.delayed(run_cell)(cell, seed, pool, validation, params, config)
        for seed in pilot["seeds"] for cell in configurations(config, pilot["rates"]))
    seconds = time.perf_counter() - start
    results = add_paired_changes(pd.DataFrame(rows))
    results.insert(0, "evaluation_partition", "validation")
    check_results(results, config, pilot["seeds"], pilot["rates"], "validation")
    tuning_sha256 = {p.name: sha256(p.read_bytes()) for p in sorted((out / "tuning").iterdir())}
    with publish(folder) as draft:
        results.to_csv(draft / "pilot_results.csv", index=False)
        write_json(draft / "manifest.json", {
            **versions, "tuning_sha256": tuning_sha256,
            "evaluation_partition": "validation", "n_evaluation": len(validation),
            "n_fits": len(results), "params": params, "seeds": pilot["seeds"],
            "model_seed": "equal to the repetition seed", "n_jobs": config["n_jobs"],
            "wall_seconds": round(seconds, 1), "config": config})
    print(results[["share_a", "scenario", "ba", "tpr_A", "tpr_B", "fpr_A", "fpr_B",
                   "eod", "fprd"]].round(4).to_string(index=False))


STAGES = {"partition": run_partition, "tune": run_tune, "pilot": run_pilot}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=STAGES)
    STAGES[parser.parse_args().stage](SETUP, load_config())


if __name__ == "__main__":
    main()
