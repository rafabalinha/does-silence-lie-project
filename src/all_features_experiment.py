"""All-features experiment: missing cells anywhere in the 22 predictors, 270 models.

Usage: python src/all_features_experiment.py {plan,run}

Runs after the single-feature experiment and reuses its training samples, its parameters and
its 30 complete baselines. `plan` fits nothing: it verifies the single-feature results and
saves the 270 cells with the hash of every mask. `run` repeats those checks, requires the
same plan, code, data and versions, fits the models, scores the test set and publishes the
results only if they pass the independent verification.
"""
import argparse
import base64
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import single_feature_experiment as single_feature
from all_features_design import (check_training, encoding, expected_design, mask_cells,
                                 mask_counts)
from design import FEATURES, RESULTS, ROOT, draw_sample, load_config, sha256
from integrity import CELL_KEYS, check_evaluation, read_csv, read_json, require
from modeling import build_pipeline, evaluate, predict
from pipeline import configurations, publish, require_empty, write_json
from single_feature_experiment import SEEDS, now
from verify_all_features import PRIMARY, SINGLE_FEATURE, verify_all_features
from verify_single_feature import bits, id_list, text_sha256, verify

PLAN = RESULTS / "all_features" / "plan"
MODELS = RESULTS / "all_features" / "models"
SOURCES = ("all_features_design.py", "all_features_experiment.py", "verify_all_features.py")


def packed(train: pd.DataFrame) -> bytes:
    """Row-major bits of the missingness matrix, most significant bit first."""
    return np.packbits(train[FEATURES].isna().to_numpy().ravel(), bitorder="big").tobytes()


def cells(config: dict) -> list[dict]:
    return [c for c in configurations(config, config["rates"]) if c["scenario"] != "baseline"]


def make_schedule(pool: pd.DataFrame, config: dict, models: Path) -> tuple:
    """270 planned cells and their mask counts, on the samples stored by the single-feature run."""
    rows, counts = [], []
    for seed in SEEDS:
        stored = read_json(models / "records" / f"seed_{seed}.json")["samples"]
        for cell in cells(config):
            sample = draw_sample(pool, cell["share_a"], seed, config)
            require(id_list(sample.index) == stored[str(cell["share_a"])],
                    f"Seed {seed}, share {cell['share_a']}: sample is not the stored one")
            train = mask_cells(sample, cell["rate"], cell["gap"], seed)
            check_training(train, pool, cell, config)
            key = {"seed": seed, **cell}
            rows.append({**key, **expected_design(cell, config), **encoding(train, sample),
                         "sample_sha256": text_sha256(id_list(train.index)),
                         "mask_sha256": sha256(packed(train))})
            counts += [{**key, **c} for c in mask_counts(train)]
    schedule = pd.DataFrame(rows)
    require(len(schedule) == 270 and not schedule.duplicated(CELL_KEYS).any()
            and schedule["mask_sha256"].is_unique, "Schedule must have 270 distinct cells")
    return schedule, pd.DataFrame(counts)


def check_single_feature(models: Path, single: dict) -> dict:
    """The stored models used the current code, data, versions, parameters and plan."""
    manifest = read_json(models / "manifest.json")
    for key, value in {**single["identity"], "params": single["params"]}.items():
        require(manifest.get(key) == value, f"Single-feature results: {key} differs")
    require(manifest["plan_sha256"] == sha256((single_feature.PLAN / "plan.json").read_bytes()),
            "Single-feature results: plan differs")
    return verify(models, raw=single["raw"])


def prepare(config: dict) -> dict:
    """Everything that must hold before any model is fitted. Fits and predicts nothing."""
    single = single_feature.prepare(config)
    single_feature.check_plan(single, single_feature.PLAN)
    models = SINGLE_FEATURE["models"]
    verified = check_single_feature(models, single)
    schedule, counts = make_schedule(single["pool"], config, models)
    identity = {**single["identity"], "single_feature_schedule_sha256":
                sha256((single_feature.PLAN / "schedule.csv").read_bytes()),
                "single_feature_manifest_sha256": sha256((models / "manifest.json").read_bytes()),
                "all_features_source_sha256": {n: sha256((ROOT / "src" / n).read_bytes())
                                               for n in SOURCES}}
    return {"pool": single["pool"], "evaluation": single["evaluation"],
            "params": single["params"], "raw": single["raw"], "identity": identity,
            "schedule": schedule, "mask_counts": counts, "single_verified": verified,
            "sources": SINGLE_FEATURE}


def save_plan(context: dict, folder: Path) -> None:
    """Record what the run must use."""
    with publish(require_empty(folder)) as draft:
        context["schedule"].to_csv(draft / "schedule.csv", index=False)
        context["mask_counts"].to_csv(draft / "mask_counts.csv", index=False)
        write_json(draft / "plan.json", {
            "created_utc": now(), "evaluation_partition": "test",
            "n_evaluation": len(context["evaluation"]), "n_cells": len(context["schedule"]),
            "seeds": SEEDS, "features": FEATURES, "params": context["params"],
            "mask_rng": "numpy default_rng(SeedSequence(seed, spawn_key=(3, N_A, 0 for A or 1 "
                        "for B))).permutation(N_g * 22); position = row * 22 + column",
            "single_feature_verified": context["single_verified"],
            "schedule_sha256": sha256((draft / "schedule.csv").read_bytes()),
            "mask_counts_sha256": sha256((draft / "mask_counts.csv").read_bytes()),
            "identity": context["identity"]})


def check_plan(context: dict, plan_folder: Path) -> None:
    """The run must use exactly what the plan recorded."""
    saved = read_json(plan_folder / "plan.json")
    for name in ("schedule", "mask_counts"):
        path = plan_folder / f"{name}.csv"
        require(path.is_file() and sha256(path.read_bytes()) == saved[f"{name}_sha256"],
                f"Planned {name} altered")
        require(read_csv(path).equals(context[name]), f"{name} differs from the planned one")
    require(saved["identity"].keys() == context["identity"].keys(), "Identity fields differ")
    for key, value in context["identity"].items():
        require(saved["identity"][key] == value, f"{key} changed since the plan")
    require(saved["params"] == context["params"], "Parameters changed since the plan")


def fit_one(plan: dict, context: dict, config: dict) -> tuple[dict, dict, list]:
    """Fit and score one cell; the record comes from the frames this very fit used."""
    cell, seed = {k: plan[k] for k in CELL_KEYS if k != "seed"}, plan["seed"]
    pool, evaluation = context["pool"], context["evaluation"]
    train = mask_cells(draw_sample(pool, cell["share_a"], seed, config), cell["rate"],
                       cell["gap"], seed)
    check_training(train, pool, cell, config)
    check_evaluation(evaluation, pool, config)
    require(sha256(packed(train)) == plan["mask_sha256"], f"{plan}: mask not planned")
    before = evaluation.copy()
    start = time.perf_counter()
    model = build_pipeline(config, seed, context["params"]).fit(train[FEATURES], train["y"])
    predicted, mismatches = predict(model, evaluation)
    seconds = time.perf_counter() - start
    require(evaluation.equals(before), "Evaluation data changed while predicting")
    counts = [{"seed": seed, **cell, **c} for c in mask_counts(train)]
    masked = {c["group"]: sum(c[f] for f in FEATURES) for c in counts}
    row = {"evaluation_partition": "test", "seed": seed, **cell, **expected_design(cell, config)}
    for g in "AB":                          # what the frame has, not what was planned
        row[f"n_masked_{g}"] = masked[g]
        row[f"rate_{g}"] = masked[g] / row[f"n_cells_{g}"]
    row.update(n_encoded=int(model[-1].n_features_in_),
               **evaluate(evaluation["y"], predicted, evaluation["group"]),
               tie_rounding_mismatches=mismatches, fit_predict_seconds=round(seconds, 2))
    return row, {"sample_sha256": text_sha256(id_list(train.index)),
                 "evaluation_ids_sha256": text_sha256(id_list(evaluation.index)),
                 "mask": base64.b64encode(packed(train)).decode(),
                 "predicted": bits(predicted)}, counts


def add_changes(results: pd.DataFrame, single: pd.DataFrame) -> pd.DataFrame:
    """Paired changes vs the reused baseline, Equal in this design, and the single-feature cell."""
    keys = {"baseline": ["seed", "share_a"], "equal": ["seed", "share_a", "rate"],
            "single": CELL_KEYS}
    source = {"baseline": single[single.scenario == "baseline"], "single": single,
              "equal": results[results.scenario == "equal"]}
    out = results.copy()
    for name, on in keys.items():
        reference = results[on].merge(source[name][[*on, *PRIMARY]], on=on, how="left",
                                      validate="many_to_one")
        require(bool(reference[list(PRIMARY)].notna().all().all()), f"Missing {name} reference")
        for metric in PRIMARY:
            change = results[metric] - reference[metric].to_numpy()
            out[f"delta_{metric}_vs_{name}"] = (
                change.where(results.scenario != "equal") if name == "equal" else change)
    return out


def write_outputs(folder: Path, results: pd.DataFrame, encoded: list[dict], counts: list[dict],
                  context: dict, plan_folder: Path, config: dict, seconds: float) -> None:
    results.to_csv(folder / "results.csv", index=False)
    pd.DataFrame(counts).to_csv(folder / "mask_counts.csv", index=False)
    (folder / "records").mkdir()
    blocks = {}
    for cell, item in zip(results[CELL_KEYS].to_dict("records"), encoded):
        blocks.setdefault((cell.pop("seed"), cell.pop("share_a")), []).append({**cell, **item})
    for (seed, share), saved in blocks.items():
        (folder / "records" / f"seed_{seed}_share_{share}.json").write_text(json.dumps(
            {"seed": seed, "share_a": share, "features": FEATURES, "bitorder": "big",
             "n_bits": config["train_n"] * len(FEATURES), "cells": saved}, indent=1) + "\n")
    write_json(folder / "manifest.json", {
        "created_utc": now(), "evaluation_partition": "test",
        "n_evaluation": len(context["evaluation"]), "n_fits": len(results),
        "baselines_refitted": 0, "seeds": SEEDS, "params": context["params"],
        "model_seed": "equal to the repetition seed", "prediction_rule": "class 1 iff p(1) > 0.5",
        "plan_sha256": {n: sha256((plan_folder / n).read_bytes())
                            for n in ("schedule.csv", "plan.json")},
        "identity": context["identity"],
        "files_sha256": {str(p.relative_to(folder)): sha256(p.read_bytes())
                         for p in sorted(folder.rglob("*")) if p.is_file()},
        "wall_seconds": round(seconds, 1), "config": config})


def run(config: dict, folder: Path = MODELS, plan_folder: Path = PLAN) -> None:
    require_empty(folder)
    context = prepare(config)
    check_plan(context, plan_folder)
    start = time.perf_counter()
    done = joblib.Parallel(n_jobs=config["n_jobs"])(
        joblib.delayed(fit_one)(plan, context, config)
        for plan in context["schedule"].to_dict("records"))
    seconds = time.perf_counter() - start
    results = add_changes(pd.DataFrame([row for row, _, _ in done]),
                          read_csv(context["sources"]["models"] / "results.csv"))
    with publish(folder) as draft:
        write_outputs(draft, results, [item for _, item, _ in done],
                      [c for _, _, part in done for c in part], context, plan_folder, config,
                      seconds)
        summary = verify_all_features(draft, plan_folder, context["sources"], context["raw"])
    print(f"Verified {json.dumps(summary)}\n{seconds:.0f} s, results in {folder}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("plan", "run"))
    config = load_config()
    if parser.parse_args().stage == "plan":
        require_empty(PLAN)
        save_plan(prepare(config), PLAN)
        print(f"Plan saved, nothing fitted: {PLAN}")
    else:
        run(config)


if __name__ == "__main__":
    main()
