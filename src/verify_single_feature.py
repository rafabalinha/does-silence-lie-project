"""Record what each single-feature model used and predicted, and verify it without refitting.

ID lists are space-separated strings in ascending order. "Bits" are strings with one 0/1
character per ID, in the order of the matching ID list.
  records/rows.json       {"evaluation": {ids, group, y}, "train_pool": {ids, group, y}}
                          group is a string of A (female) / B (male), y is bits
  records/seed_SSSS.json  {"seed", "samples": {share_a: training ids},
                           "cells": [{share_a, scenario, rate, gap,
                                      evaluation_ids_sha256, mask, predicted}]}
                          mask: bits over samples[share_a], 1 = LIMIT_BAL masked
                          predicted: bits over evaluation.ids, 1 = default predicted

The verifier uses only the standard library and shares no code with the pipeline.
"""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "results" / "single_feature" / "models"
SCHEDULE = ROOT / "results" / "single_feature" / "plan" / "schedule.csv"
PARTITION = ROOT / "results" / "setup" / "partition" / "partition.csv"
CONFIG = ROOT / "config.json"
KEYS = ("seed", "share_a", "scenario", "rate", "gap")
TOL = 1e-12


# --- encoding -------------------------------------------------------------------

def bits(values) -> str:
    return "".join("1" if v else "0" for v in values)


def id_list(ids) -> str:
    return " ".join(str(int(i)) for i in ids)


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def encode_rows(df) -> dict:
    return {"ids": id_list(df.index), "group": "".join(df["group"]), "y": bits(df["y"])}


def encode_cell(capture: dict, mask_feature: str) -> dict:
    """Record of the objects that run_cell really fitted and predicted."""
    train = capture["train"]
    return {"train_ids": id_list(train.index), "mask": bits(train[mask_feature].isna()),
            "evaluation_ids_sha256": text_sha256(id_list(capture["evaluation_ids"])),
            "predicted": bits(capture["predicted"])}


# --- verification ---------------------------------------------------------------

def need(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_table(path: Path) -> list[dict]:
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def cell_key(row: dict) -> tuple:
    return (int(row["seed"]), float(row["share_a"]), row["scenario"], float(row["rate"]),
            float(row["gap"]))


def decode_rows(rows: dict) -> dict:
    """ID -> (group, label), keeping order."""
    ids = [int(i) for i in rows["ids"].split()]
    need(len(ids) == len(rows["group"]) == len(rows["y"]), "Row mapping lengths differ")
    need(ids == sorted(set(ids)), "IDs are not unique and ascending")
    need(set(rows["group"]) <= {"A", "B"} and set(rows["y"]) <= {"0", "1"}, "Bad row codes")
    return {i: (g, int(y)) for i, g, y in zip(ids, rows["group"], rows["y"])}


def metrics(n: Counter) -> dict:
    """n counts (group, label, predicted)."""
    tpr = {g: n[g, 1, 1] / (n[g, 1, 1] + n[g, 1, 0]) for g in "AB"}
    fpr = {g: n[g, 0, 1] / (n[g, 0, 1] + n[g, 0, 0]) for g in "AB"}
    positive = sum(n[g, 1, p] for g in "AB" for p in (0, 1))
    negative = sum(n[g, 0, p] for g in "AB" for p in (0, 1))
    out = {"ba": ((n["A", 1, 1] + n["B", 1, 1]) / positive
                  + (n["A", 0, 0] + n["B", 0, 0]) / negative) / 2,
           "eod": tpr["B"] - tpr["A"], "fprd": fpr["B"] - fpr["A"]}
    for g in "AB":
        out.update({f"tpr_{g}": tpr[g], f"fpr_{g}": fpr[g], f"ba_{g}": (tpr[g] + 1 - fpr[g]) / 2})
    return {**out, "abs_eod": abs(out["eod"]), "abs_fprd": abs(out["fprd"])}


def verify(models: Path, schedule: Path = SCHEDULE, partition: Path = PARTITION,
           config: Path = CONFIG, raw: Path | None = None) -> dict:
    """Check every saved sample, mask, prediction and metric; raise ValueError on failure."""
    models = Path(models)
    manifest = json.loads((models / "manifest.json").read_text())
    files = {str(p.relative_to(models)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(models.rglob("*")) if p.is_file() and p.name != "manifest.json"}
    need(files == manifest["files_sha256"], "Files differ from the manifest hashes")
    need(hashlib.sha256(Path(schedule).read_bytes()).hexdigest() == manifest["schedule_sha256"],
         "Schedule differs from the one that was run")
    planned = {cell_key(r): r for r in read_table(schedule)}
    results = {cell_key(r): r for r in read_table(models / "results.csv")}
    need(len(planned) == len(read_table(schedule)) == 300, "Schedule is not 300 unique cells")
    need(len(read_table(models / "results.csv")) == 300 and set(results) == set(planned),
         "Results do not match the schedule")

    # Rows: the evaluation is the whole test partition, training only uses the pool.
    parts = {"test": [], "train_pool": [], "validation": []}
    for r in read_table(partition):
        parts[r["partition"]].append(int(r["ID"]))
    rows = json.loads((models / "records" / "rows.json").read_text())
    evaluation, pool = decode_rows(rows["evaluation"]), decode_rows(rows["train_pool"])
    need(list(evaluation) == sorted(parts["test"]), "Evaluation IDs are not the test partition")
    need(list(pool) == sorted(parts["train_pool"]), "Pool IDs are not the training partition")
    strata = Counter(evaluation.values())
    held_out = json.loads(Path(config).read_text())["holdout_counts"]
    need({f"{g}{y}": n for (g, y), n in strata.items()} == held_out, "Test strata differ")
    if raw:
        source = {int(r["ID"]): ({"2": "A", "1": "B"}[r["X2"]], int(r["Y"]))
                  for r in read_table(raw)}
        need(all(source[i] == v for m in (evaluation, pool) for i, v in m.items()),
             "Groups or labels differ from the raw data")
    truth, evaluation_hash = list(evaluation.values()), text_sha256(rows["evaluation"]["ids"])

    recomputed = {}
    for path in sorted((models / "records").glob("seed_*.json")):
        block = json.loads(path.read_text())
        samples = {float(s): [int(i) for i in ids.split()] for s, ids in block["samples"].items()}
        by_stratum = {}
        for share, ids in samples.items():
            need(ids == sorted(set(ids)) and all(i in pool for i in ids),
                 f"{path.name}: sample {share} has repeated or non-pool IDs")
            by_stratum[share] = {s: {i for i in ids if pool[i] == s}
                                 for s in (("A", 1), ("A", 0), ("B", 1), ("B", 0))}
        for s in (("A", 1), ("A", 0), ("B", 1), ("B", 0)):      # maximal overlap by design
            nested = sorted((v[s] for v in by_stratum.values()), key=len)
            need(all(a <= b for a, b in zip(nested, nested[1:])), f"{path.name}: not nested")
        for cell in block["cells"]:
            key = cell_key({**cell, "seed": block["seed"]})
            need(key in planned and key not in recomputed, f"Unexpected or repeated cell {key}")
            plan, ids, mask = planned[key], samples[key[1]], cell["mask"]
            need(len(mask) == len(ids) == int(plan["n_train"]) and set(mask) <= {"0", "1"},
                 f"{key}: bad mask")
            for (g, y), members in by_stratum[key[1]].items():
                need(len(members) == int(plan[f"n_train_{g}{y}"]), f"{key}: quota {g}{y}")
            masked = Counter(pool[i][0] for i, m in zip(ids, mask) if m == "1")
            need(all(masked[g] == int(plan[f"n_masked_{g}"]) for g in "AB"), f"{key}: mask quota")
            need(text_sha256(id_list(ids)) == plan["sample_sha256"], f"{key}: sample not planned")
            need(text_sha256(mask) == plan["mask_sha256"], f"{key}: mask not planned")
            need(cell["evaluation_ids_sha256"] == evaluation_hash, f"{key}: evaluation order")
            predicted = cell["predicted"]
            need(len(predicted) == len(truth) and set(predicted) <= {"0", "1"},
                 f"{key}: bad predictions")
            n = Counter((g, y, int(p)) for (g, y), p in zip(truth, predicted))
            row = results[key]
            need(row["evaluation_partition"] == "test", f"{key}: not a test row")
            for g in "AB":
                for name, y, p in (("tp", 1, 1), ("fn", 1, 0), ("fp", 0, 1), ("tn", 0, 0)):
                    need(row[f"{name}_{g}"] == str(n[g, y, p]), f"{key}: {name}_{g} differs")
            recomputed[key] = metrics(n)
            for name, value in recomputed[key].items():
                need(abs(float(row[name]) - value) <= TOL, f"{key}: {name} differs")
    need(set(recomputed) == set(planned), "Records do not cover every scheduled cell")

    for key, row in results.items():                            # paired changes
        seed, share, scenario, rate, _ = key
        references = {"baseline": None if scenario == "baseline"
                      else (seed, share, "baseline", 0.0, 0.0),
                      "equal": None if scenario in ("baseline", "equal")
                      else (seed, share, "equal", rate, 0.0)}
        for name, other in references.items():
            for metric in ("ba", "abs_eod", "abs_fprd"):
                saved = row[f"delta_{metric}_vs_{name}"]
                need(saved == "" if other is None else abs(
                    float(saved) - recomputed[key][metric] + recomputed[other][metric]) <= TOL,
                    f"{key}: delta_{metric}_vs_{name} differs")
    return {"cells": len(recomputed), "predictions": len(recomputed) * len(truth),
            "evaluation_rows": len(truth), "raw_labels_checked": raw is not None}
