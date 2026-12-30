"""Single-feature experiment: missing values in LIMIT_BAL only, 300 models.

Usage: python src/single_feature_experiment.py {plan,run}

`plan` fits nothing: it checks the setup results and saves the 300 cells with the hash of
every training sample and mask. `run` repeats those checks, requires the same plan, code,
data and versions, fits the models, scores the test set and publishes the results only if
they pass the independent verification.
"""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from design import (RAW_DATA, RESULTS, ROOT, apply_mask, draw_sample, load_config, load_data,
                    sha256)
from integrity import (CELL_KEYS, check_config, check_evaluation, check_evaluation_rows,
                       check_pilot, check_results, check_training, expected_design, read_csv,
                       read_json, require)
from pipeline import (SETUP, add_paired_changes, configurations, load_partition, provenance,
                      publish, require_empty, run_cell, write_json)
from verify_single_feature import bits, encode_cell, encode_rows, id_list, text_sha256, verify

SEEDS = list(range(2027, 2037))
PLAN = RESULTS / "single_feature" / "plan"
MODELS = RESULTS / "single_feature" / "models"
SOURCES = ("single_feature_experiment.py", "verify_single_feature.py")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def make_schedule(pool: pd.DataFrame, config: dict) -> pd.DataFrame:
    """All 300 cells with exact quotas and hashes of the planned samples and masks."""
    rows = []
    for seed in SEEDS:
        for cell in configurations(config, config["rates"]):
            sample = draw_sample(pool, cell["share_a"], seed, config)
            train = apply_mask(sample, cell["rate"], cell["gap"], seed, config["mask_feature"])
            check_training(train, pool, cell, config)
            rows.append({"seed": seed, **cell, **expected_design(cell, config),
                         "sample_sha256": text_sha256(id_list(train.index)),
                         "mask_sha256": text_sha256(bits(train[config["mask_feature"]].isna()))})
    schedule = pd.DataFrame(rows)
    require(len(schedule) == 300 and not schedule.duplicated(CELL_KEYS).any()
            and (schedule.groupby("seed").size() == 30).all(),
            "Schedule must have 300 unique cells, 30 per seed")
    return schedule


def prepare(config: dict, setup: Path = SETUP) -> dict:
    """Everything that must hold before any model is fitted. Fits and predicts nothing."""
    check_config(config)
    df = load_data()
    partition = load_partition(setup, df, config)
    pool, test = df[partition == "train_pool"], df[partition == "test"]
    versions = provenance(setup)
    params = check_pilot(setup, pool, config, versions)
    check_evaluation_rows(test, load_data(), partition, "test")
    check_evaluation(test, pool, config)
    files = sorted(p for d in ("partition", "tuning", "pilot") for p in (setup / d).iterdir())
    identity = {k: v for k, v in versions.items() if k != "created_utc"}
    identity["single_feature_source_sha256"] = {
        name: sha256((ROOT / "src" / name).read_bytes()) for name in SOURCES}
    identity["setup_sha256"] = {str(p.relative_to(setup)): sha256(p.read_bytes()) for p in files}
    return {"pool": pool, "evaluation": test, "params": params, "identity": identity,
            "schedule": make_schedule(pool, config),
            "partition_path": setup / "partition" / "partition.csv", "raw": RAW_DATA}


def save_plan(context: dict, folder: Path) -> None:
    """Record what the run must use."""
    with publish(require_empty(folder)) as draft:
        context["schedule"].to_csv(draft / "schedule.csv", index=False)
        write_json(draft / "plan.json", {
            "created_utc": now(), "evaluation_partition": "test",
            "n_evaluation": len(context["evaluation"]), "n_train_pool": len(context["pool"]),
            "evaluation_ids_sha256": text_sha256(id_list(context["evaluation"].index)),
            "params": context["params"], "seeds": SEEDS, "n_cells": len(context["schedule"]),
            "schedule_sha256": sha256((draft / "schedule.csv").read_bytes()),
            "identity": context["identity"]})


def check_plan(context: dict, plan_folder: Path) -> None:
    """The run must use exactly what the plan recorded."""
    saved = read_json(plan_folder / "plan.json")
    path = plan_folder / "schedule.csv"
    schedule = read_csv(path)
    require(sha256(path.read_bytes()) == saved["schedule_sha256"], "Planned schedule altered")
    require(saved["identity"].keys() == context["identity"].keys(), "Identity fields differ")
    for key, value in context["identity"].items():
        require(saved["identity"][key] == value, f"{key} changed since the plan")
    require(saved["params"] == context["params"], "Parameters changed since the plan")
    require(schedule.equals(context["schedule"]), "Schedule differs from the planned one")


def fit_one(seed: int, cell: dict, context: dict, config: dict) -> tuple[dict, dict]:
    capture = {}
    row = run_cell(cell, seed, context["pool"], context["evaluation"], context["params"], config,
                   capture)
    return row, encode_cell(capture, config["mask_feature"])


def write_outputs(folder: Path, results: pd.DataFrame, encoded: list[dict], context: dict,
                  plan_folder: Path, config: dict, seconds: float) -> None:
    results.to_csv(folder / "results.csv", index=False)
    (folder / "records").mkdir()
    rows = {"evaluation": encode_rows(context["evaluation"]),
            "train_pool": encode_rows(context["pool"])}
    (folder / "records" / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    cells = results[CELL_KEYS].to_dict("records")
    for seed in SEEDS:
        samples, saved = {}, []
        for cell, item in zip(cells, encoded):
            if cell["seed"] != seed:
                continue
            ids = samples.setdefault(str(cell["share_a"]), item["train_ids"])
            require(ids == item["train_ids"], f"Seed {seed}: training IDs differ between cells")
            saved.append({**{k: cell[k] for k in CELL_KEYS if k != "seed"},
                          **{k: item[k] for k in ("evaluation_ids_sha256", "mask", "predicted")}})
        (folder / "records" / f"seed_{seed}.json").write_text(
            json.dumps({"seed": seed, "samples": samples, "cells": saved}, indent=1) + "\n")
    write_json(folder / "manifest.json", {
        "created_utc": now(), "evaluation_partition": "test",
        "n_evaluation": len(context["evaluation"]), "n_fits": len(results), "seeds": SEEDS,
        "rates": config["rates"], "model_seed": "equal to the repetition seed",
        "params": context["params"], "prediction_rule": "class 1 iff p(1) > 0.5",
        "schedule_sha256": sha256((plan_folder / "schedule.csv").read_bytes()),
        "plan_sha256": sha256((plan_folder / "plan.json").read_bytes()), **context["identity"],
        "files_sha256": {str(p.relative_to(folder)): sha256(p.read_bytes())
                         for p in sorted(folder.rglob("*")) if p.is_file()},
        "wall_seconds": round(seconds, 1), "config": config})


def run(config: dict, folder: Path = MODELS, plan_folder: Path = PLAN) -> None:
    require_empty(folder)
    context = prepare(config)
    check_plan(context, plan_folder)
    start = time.perf_counter()
    done = joblib.Parallel(n_jobs=config["n_jobs"])(
        joblib.delayed(fit_one)(seed, cell, context, config)
        for seed in SEEDS for cell in configurations(config, config["rates"]))
    seconds = time.perf_counter() - start
    results = add_paired_changes(pd.DataFrame([row for row, _ in done]))
    results.insert(0, "evaluation_partition", "test")
    with publish(folder) as draft:
        write_outputs(draft, results, [item for _, item in done], context, plan_folder, config,
                      seconds)
        check_results(results, config, SEEDS, config["rates"], "test")
        summary = verify(draft, plan_folder / "schedule.csv", context["partition_path"],
                         raw=context["raw"])
    print(f"Verified {json.dumps(summary)}\n{seconds:.0f} s, results in {folder}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("plan", "run"))
    config = load_config()
    if parser.parse_args().stage == "plan":
        save_plan(prepare(config), PLAN)
        print(f"Plan saved, nothing fitted: {PLAN}")
    else:
        run(config)


if __name__ == "__main__":
    main()
