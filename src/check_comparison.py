"""Independent recomputation of the comparison between designs from the confusion counts.

Standard library and exact fractions only; imports nothing from compare_designs.py or
analyze_all_features.py. Checks every row of scope_by_seed.csv and of the comparison tables.
"""
import csv
import math
from fractions import Fraction as F
from pathlib import Path

from check_tables import METRICS, RATES, SEEDS, SHARES, close, exact_metrics, need, rows

RESULTS = Path(__file__).resolve().parents[1] / "results"
SINGLE_FEATURE = RESULTS / "single_feature" / "models" / "results.csv"
ALL_FEATURES = RESULTS / "all_features" / "models" / "results.csv"
SCOPE = RESULTS / "all_features" / "analysis" / "tables" / "scope_by_seed.csv"
SCENARIOS = ("equal", "moderate", "high")
SHOWN = ("ba", "abs_eod", "abs_fprd", "eod", "fprd", "tpr_A", "tpr_B", "fpr_A", "fpr_B",
         "abs_spd", "eoddsd")


def load(single: Path, every: Path) -> dict:
    """{design: {(seed, share, rate, scenario): exact metrics}}, baselines shared."""
    def read(path):
        return {(int(r["seed"]), float(r["share_a"]), float(r["rate"]), r["scenario"]):
                exact_metrics(r) for r in rows(path)}
    a, b = read(single), read(every)
    need(len(a) == 300 and len(b) == 270, "Expected 300 single-feature and 270 all-features rows")
    return {"single_feature": a, "all_features": {
        **{k: v for k, v in a.items() if k[3] == "baseline"}, **b}}


def effects(cells: dict) -> dict:
    """{(contrast, share, rate, scenario): {seed: {metric: exact change}}}"""
    out = {}
    for w in SHARES:
        for r in RATES:
            for s in SCENARIOS:
                for name, ref in (("vs_baseline", (0.0, "baseline")), ("vs_equal", (r, "equal"))):
                    if name == "vs_equal" and s == "equal":
                        continue
                    out[name, w, r, s] = {k: {m: cells[k, w, r, s][m] - cells[k, w, *ref][m]
                                              for m in METRICS} for k in SEEDS}
    return out


def check_scope(path: Path, data: dict) -> int:
    new, old = data["all_features"], data["single_feature"]
    changes = {d: effects(cells) for d, cells in data.items()}
    seen = set()
    for r in rows(path):
        w, rate, s, k, m = (float(r["share_a"]), float(r["rate"]), r["scenario"], int(r["seed"]),
                            r["metric"])
        key = (r["contrast"], w, rate, s, k, m)
        need(key not in seen, f"scope_by_seed: repeated {key}")
        seen.add(key)
        if r["contrast"] == "scope_level":
            want = new[k, w, rate, s][m] - old[k, w, rate, s][m]
        else:
            need(r["contrast"] == "scope_vs_equal", f"scope_by_seed: unknown {key}")
            want = (changes["all_features"]["vs_equal", w, rate, s][k][m]
                    - changes["single_feature"]["vs_equal", w, rate, s][k][m])
        need(close(r["value"], want), f"scope_by_seed: {key} differs")
    need(len(seen) == (27 + 18) * len(SEEDS) * len(METRICS), "scope_by_seed: missing rows")
    return len(seen)


def mean_sd(values: list) -> tuple:
    mean = sum(values) / len(values)
    return mean, math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))


def expected(data: dict) -> dict:
    """{table: {key columns: {value columns}}}"""
    out = {n: {} for n in ("ranges", "focal", "gap_drops", "joint_moves", "directions")}
    for design, cells in data.items():
        change = effects(cells)
        for contrast in ("vs_baseline", "vs_equal"):
            part = {k[1:]: v for k, v in change.items() if k[0] == contrast}
            pairs = [d for seeds in part.values() for d in seeds.values()]
            for m in SHOWN:
                stats = {k: mean_sd([d[m] for d in v.values()]) for k, v in part.items()}
                for share in ("all", *SHARES):
                    x = [v for k, v in stats.items() if share in ("all", k[0])]
                    out["ranges"][design, contrast, m, str(share)] = {
                        "n_cells": len(x), "min_mean": min(a for a, _ in x),
                        "max_mean": max(a for a, _ in x), "cells_positive": sum(
                            a > 0 for a, _ in x), "cells_mean_below_sd": sum(
                            abs(a) < sd for a, sd in x)}
            for gap, rate, sign in (("abs_eod", "tpr", -1), ("abs_fprd", "fpr", 1)):
                worse = [sum(sign * d[f"{rate}_{g}"] > 0 for g in "AB") for d in pairs
                         if d[gap] < 0]
                out["gap_drops"][design, contrast, gap] = {
                    "n_pairs": len(pairs), "n_fell": len(worse),
                    **{f"worse_{k}": worse.count(k) for k in (0, 1, 2)}}
            for rate in ("tpr", "fpr"):
                signs = [(d[f"{rate}_A"] > 0) - (d[f"{rate}_A"] < 0)
                         + 10 * ((d[f"{rate}_B"] > 0) - (d[f"{rate}_B"] < 0)) for d in pairs]
                n = {"both_up": signs.count(11), "both_down": signs.count(-11),
                     "opposite": signs.count(9) + signs.count(-9)}
                out["joint_moves"][design, contrast, rate] = {
                    "n_pairs": len(pairs), **n,
                    "one_or_both_unchanged": len(pairs) - sum(n.values())}
        for w in SHARES:
            for m in SHOWN:
                v = [d[m] for d in change["vs_equal", w, .2, "high"].values()]
                mean, sd = mean_sd(v)
                out["focal"][design, str(w), m] = {
                    "mean": mean, "sd": sd, "n_positive": sum(x > 0 for x in v),
                    "n_negative": sum(x < 0 for x in v), "n_zero": sum(x == 0 for x in v)}
        for name, keep in (("complete", True), ("incomplete", False)):
            for m in ("eod", "fprd", "spd"):
                v = [c[m] for k, c in cells.items() if (k[3] == "baseline") == keep]
                out["directions"][design, name, m] = {
                    "n_models": len(v), "n_positive": sum(x > 0 for x in v),
                    "n_negative": sum(x < 0 for x in v), "min": min(v), "max": max(v)}
    return out


KEYS = {"ranges": ("design", "contrast", "metric", "share_a"),
        "focal": ("design", "share_a", "metric"), "gap_drops": ("design", "contrast", "gap"),
        "joint_moves": ("design", "contrast", "rate"),
        "directions": ("design", "training", "metric")}


def check(folder: Path, single: Path = SINGLE_FEATURE, every: Path = ALL_FEATURES,
          scope: Path = SCOPE) -> dict:
    data = load(single, every)
    done = {"scope_by_seed": check_scope(scope, data)}
    for name, want in expected(data).items():
        found = set()
        with open(Path(folder) / f"{name}.csv", newline="") as handle:
            for r in csv.DictReader(handle):
                key = tuple(r[k] for k in KEYS[name])
                need(key in want and key not in found, f"{name}: unexpected {key}")
                need(set(r) == {*KEYS[name], *want[key]}, f"{name}: unexpected columns")
                found.add(key)
                for column, value in want[key].items():
                    need(close(r[column], value), f"{name}: {key} {column}={r[column]}")
        need(found == set(want), f"{name}: missing rows")
        done[name] = sum(len(v) for v in want.values())
    # Independent of any table: who has a higher FPR, in all distinct models.
    models = [*data["single_feature"].values(),
              *(v for k, v in data["all_features"].items() if k[3] != "baseline")]
    return {"status": "all values match", "values_checked": done, "distinct_models": len(models),
            "fprd_positive": sum(m["fprd"] > F(0) for m in models),
            "eoddsd_equals_abs_fprd": sum(m["eoddsd"] == m["abs_fprd"] for m in models)}
