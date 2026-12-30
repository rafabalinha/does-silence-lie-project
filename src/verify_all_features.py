"""Record what each all-features model used and predicted, and verify it without refitting.

records/seed_SSSS_share_W.json (30 files, 9 cells each):
  {"seed", "share_a", "features": [22 names], "bitorder": "big", "n_bits": 308000,
   "cells": [{scenario, rate, gap, sample_sha256, evaluation_ids_sha256, mask, predicted}]}
mask       base64 of the packed bits of the 14,000 x 22 missingness matrix that was fitted,
           row-major: rows by ascending ID, columns as in "features"; the first bit is the
           most significant bit of byte 0; 1 = missing. 308,000 bits need no padding.
predicted  one 0/1 character per test row, 1 = default predicted.
*_sha256   hash of the space-separated ID list; the lists are in the single-feature records.
mask_sha256 in the schedule is the hash of the packed bytes, not of the base64 text.

The verifier uses only the standard library and the readers in verify_single_feature.py.
"""
import base64
import hashlib
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

from verify_single_feature import (CONFIG, MODELS, PARTITION, SCHEDULE, TOL, cell_key, decode_rows,
                                   metrics, need, read_table, text_sha256, verify)

PAY = ("PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6")
COLUMNS = ("LIMIT_BAL", "AGE", *(f"BILL_AMT{i}" for i in range(1, 7)),
           *(f"PAY_AMT{i}" for i in range(1, 7)), "EDUCATION", "MARRIAGE", *PAY)
PRIMARY = ("ba", "abs_eod", "abs_fprd")
REFERENCES = ("baseline", "equal", "single")
SINGLE_FEATURE = {"models": MODELS, "schedule": SCHEDULE,
                  "partition": PARTITION, "config": CONFIG}


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def unpack(text: str, n_bits: int) -> tuple[bytes, int]:
    """Packed bytes and the same bits as one integer (first cell = highest bit)."""
    content = base64.b64decode(text, validate=True)
    need(len(content) * 8 == n_bits, "Bad mask length")
    return content, int.from_bytes(content, "big")


def selectors(groups: str) -> dict:
    """(group, column) -> integer with ones at that group's cells in that column."""
    width, out = len(COLUMNS), {}
    for g in "AB":
        for k, name in enumerate(COLUMNS):
            one = "0" * k + "1" + "0" * (width - k - 1)
            out[g, name] = int("".join(one if x == g else "0" * width for x in groups), 2)
    return out


def quota(n: int, weight: Fraction, rate: float, gap: float) -> Fraction:
    """Design formula: weight is w_A - 1 for group A and w_A for group B."""
    return n * len(COLUMNS) * (Fraction(str(rate)) + weight * Fraction(str(gap)))


def verify_all_features(folder: Path, plan_folder: Path, sources: dict = SINGLE_FEATURE,
                     raw: Path | None = None) -> dict:
    """Check every mask, prediction, metric and contrast; raise ValueError on failure."""
    folder, plan_folder, models = Path(folder), Path(plan_folder), Path(sources["models"])
    single = verify(models, sources["schedule"], sources["partition"], sources["config"], raw)
    manifest = json.loads((folder / "manifest.json").read_text())
    files = {str(p.relative_to(folder)): digest(p.read_bytes())
             for p in sorted(folder.rglob("*")) if p.is_file() and p.name != "manifest.json"}
    need(files == manifest["files_sha256"], "Files differ from the manifest hashes")
    for name in ("schedule.csv", "plan.json"):
        need(digest((plan_folder / name).read_bytes()) == manifest["plan_sha256"][name],
             f"{name} differs from the one that was run")
    saved_plan = json.loads((plan_folder / "plan.json").read_text())
    need(all(manifest[k] == saved_plan[k] for k in ("identity", "params")),
         "Run and plan record different code, data, versions or parameters")
    need(digest((models / "manifest.json").read_bytes())
         == manifest["identity"]["single_feature_manifest_sha256"],
         "Single-feature results are not those reused")

    table, lines = read_table(plan_folder / "schedule.csv"), read_table(folder / "results.csv")
    planned, results = ({cell_key(r): r for r in t} for t in (table, lines))
    single_rows = {cell_key(r): r for r in read_table(models / "results.csv")}
    need(len(planned) == len(table) == 270 and set(planned)
         == {k for k in single_rows if k[2] != "baseline"}, "Schedule is not the 270 cells")
    need(len(lines) == 270 and set(results) == set(planned), "Results do not match the schedule")
    counts = {(cell_key(r), r["group"]): r for r in read_table(folder / "mask_counts.csv")}
    need(len(counts) == 540, "Mask counts are not two groups per cell")

    rows = json.loads((models / "records" / "rows.json").read_text())
    truth, pool = list(decode_rows(rows["evaluation"]).values()), decode_rows(rows["train_pool"])
    evaluation_hash = text_sha256(rows["evaluation"]["ids"])
    recomputed, cells_masked = {}, 0
    for path in sorted((folder / "records").glob("*.json")):
        block = json.loads(path.read_text())
        seed, share = block["seed"], block["share_a"]
        need(tuple(block["features"]) == COLUMNS and block["bitorder"] == "big",
             f"{path.name}: unknown layout")
        ids = json.loads((models / "records" / f"seed_{seed}.json").read_text())[
            "samples"][str(share)]
        groups = "".join(pool[int(i)][0] for i in ids.split())
        n, w_a = Counter(groups), Fraction(str(share))
        need(n["A"] == len(groups) * w_a and block["n_bits"] == len(groups) * len(COLUMNS),
             f"{path.name}: wrong sizes")
        select, masks = selectors(groups), []
        for cell in block["cells"]:
            key = cell_key({**cell, "seed": seed, "share_a": share})
            need(key in planned and key not in recomputed, f"Unexpected or repeated cell {key}")
            plan, row = planned[key], results[key]
            need(cell["sample_sha256"] == plan["sample_sha256"] == text_sha256(ids),
                 f"{key}: training sample is not the stored one")
            need(cell["evaluation_ids_sha256"] == evaluation_hash, f"{key}: evaluation order")
            content, bits = unpack(cell["mask"], block["n_bits"])
            need(digest(content) == plan["mask_sha256"], f"{key}: mask not planned")
            masked = {}
            for g, w in (("A", w_a - 1), ("B", w_a)):
                saved = counts[key, g]
                by_feature = {f: (bits & select[g, f]).bit_count() for f in COLUMNS}
                need(int(saved["n_rows"]) == n[g] and all(
                    int(saved[f]) == v for f, v in by_feature.items()),
                    f"{key}: mask counts of group {g} differ")
                masked[g] = sum(by_feature.values())
                need(masked[g] == quota(n[g], w, key[3], key[4]), f"{key}: mask quota {g}")
                need(int(row[f"n_masked_{g}"]) == masked[g]
                     and int(row[f"n_cells_{g}"]) == n[g] * len(COLUMNS)
                     and abs(float(row[f"rate_{g}"]) - masked[g] / (n[g] * len(COLUMNS))) <= TOL,
                     f"{key}: reported mask totals differ")
            masks.append((masked, bits))
            cells_masked += sum(masked.values())
            strata = Counter(pool[int(i)] for i in ids.split())
            need(all(int(row[f"n_train_{g}{y}"]) == v for (g, y), v in strata.items())
                 and int(row["n_train"]) == len(groups), f"{key}: training counts differ")
            need(abs(float(row["whole_matrix_rate"]) - key[3]) <= TOL and
                 abs(float(row["train_prevalence"]) - (strata["A", 1] + strata["B", 1])
                     / len(groups)) <= TOL, f"{key}: reported rates differ")
            need(row["n_encoded"] == plan["n_encoded"], f"{key}: encoded width not planned")
            need(row["evaluation_partition"] == "test" and row["undefined_rate"] == "False"
                 and row["tie_rounding_mismatches"] == "0", f"{key}: invalid row")
            predicted = cell["predicted"]
            need(len(predicted) == len(truth) and set(predicted) <= {"0", "1"},
                 f"{key}: bad predictions")
            hits = Counter((g, y, int(p)) for (g, y), p in zip(truth, predicted))
            for g in "AB":
                for name, y, p in (("tp", 1, 1), ("fn", 1, 0), ("fp", 0, 1), ("tn", 0, 0)):
                    need(row[f"{name}_{g}"] == str(hits[g, y, p]), f"{key}: {name}_{g} differs")
                for name, y in (("positive", 1), ("negative", 0)):
                    need(row[f"n_{name}_{g}"] == str(hits[g, y, 0] + hits[g, y, 1]),
                         f"{key}: n_{name}_{g} differs")
            recomputed[key] = metrics(hits)
            for name, value in recomputed[key].items():
                need(abs(float(row[name]) - value) <= TOL, f"{key}: {name} differs")
        for g in "AB":                      # one random order per group: prefixes nest
            inside = sum(select[g, f] for f in COLUMNS)
            nested = sorted((m[g], bits & inside) for m, bits in masks)
            need(all(a & b == a for (_, a), (_, b) in zip(nested, nested[1:])),
                 f"{path.name}: masks of group {g} are not nested")
    need(set(recomputed) == set(planned), "Records do not cover every scheduled cell")

    single_metrics = {k: metrics(Counter({(g, y, p): int(r[f"{name}_{g}"]) for g in "AB"
                                        for name, y, p in (("tp", 1, 1), ("fn", 1, 0),
                                                           ("fp", 0, 1), ("tn", 0, 0))}))
                    for k, r in single_rows.items()}
    for key, row in results.items():
        seed, share, scenario, rate, _ = key
        other = {"baseline": single_metrics[seed, share, "baseline", 0.0, 0.0],
                 "equal": None if scenario == "equal" else recomputed[
                     seed, share, "equal", rate, 0.0], "single": single_metrics[key]}
        for name in REFERENCES:
            for metric in PRIMARY:
                saved = row[f"delta_{metric}_vs_{name}"]
                need(saved == "" if other[name] is None else saved != "" and abs(
                    float(saved) - recomputed[key][metric] + other[name][metric]) <= TOL,
                    f"{key}: delta_{metric}_vs_{name} differs")
    return {"cells": len(recomputed), "predictions": len(recomputed) * len(truth),
            "masked_cells": cells_masked, "single_feature": single}
