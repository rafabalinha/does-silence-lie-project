"""Compact comparison of the single-feature and all-features experiments.

Usage: python src/compare_designs.py

Reads only the analysis tables of both; fits and predicts nothing. Writes to
results/comparison/ the CSV files below (proportions) and comparison.md (percentage points),
then recomputes them independently.
  ranges.csv       spread of the cell means of each paired change, overall and per share
  focal.csv        High minus Equal at rate 0.2, mean, sample SD and seed directions
  gap_drops.csv    seed pairs where |EOD| or |FPRD| fell, by how many groups got a worse rate
                   (TPR down for |EOD|, FPR up for |FPRD|); a count, not a metric
  joint_moves.csv  seed pairs where both groups' TPR (or FPR) rose, both fell, or neither
  directions.csv   models with positive, negative and zero signed gaps
single_feature: rate = share of LIMIT_BAL; all_features: rate = share of all cells of the 22
predictors. Both designs use the same samples, baselines and test set.
"""
import json
from pathlib import Path

import pandas as pd

import check_comparison
from analyze_all_features import ANALYSIS as ALL_FEATURES
from analyze_single_feature import ANALYSIS as SINGLE_FEATURE, md, share_name
from design import RESULTS
from integrity import read_csv
from pipeline import publish

COMPARISON = RESULTS / "comparison"
FOLDERS = {"single_feature": SINGLE_FEATURE, "all_features": ALL_FEATURES}
METRICS = ["ba", "abs_eod", "abs_fprd", "eod", "fprd", "tpr_A", "tpr_B", "fpr_A", "fpr_B",
           "abs_spd", "eoddsd"]
GAPS = {"abs_eod": ("tpr", -1), "abs_fprd": ("fpr", 1)}     # sign that means a worse rate
ZERO = 1e-12


def ranges(effects: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (contrast, metric), part in effects.groupby(["contrast", "metric"], sort=False):
        for share in ["all", *part.share_a.unique()]:
            x = part if share == "all" else part[part.share_a == share]
            rows.append({"contrast": contrast, "metric": metric, "share_a": str(share),
                         "n_cells": len(x), "min_mean": x["mean"].min(),
                         "max_mean": x["mean"].max(),
                         "cells_positive": int((x["mean"] > ZERO).sum()),
                         "cells_mean_below_sd": int((x["mean"].abs() < x["sd"]).sum())})
    return pd.DataFrame(rows)


def gap_drops(by_seed: pd.DataFrame) -> pd.DataFrame:
    keys, rows = ["contrast", "seed", "share_a", "rate", "scenario"], []
    wide = by_seed.pivot(index=keys, columns="metric", values="value").reset_index()
    for contrast, part in wide.groupby("contrast", sort=False):
        for gap, (rate, sign) in GAPS.items():
            fell = part[part[gap] < -ZERO]
            worse = sum((sign * fell[f"{rate}_{g}"] > ZERO).astype(int) for g in "AB")
            rows.append({"contrast": contrast, "gap": gap, "n_pairs": len(part),
                         "n_fell": len(fell), **{f"worse_{k}": int((worse == k).sum())
                                                 for k in (0, 1, 2)}})
    return pd.DataFrame(rows)


def joint_moves(by_seed: pd.DataFrame) -> pd.DataFrame:
    keys, rows = ["contrast", "seed", "share_a", "rate", "scenario"], []
    wide = by_seed.pivot(index=keys, columns="metric", values="value").reset_index()
    for contrast, part in wide.groupby("contrast", sort=False):
        for rate in ("tpr", "fpr"):
            a, b = part[f"{rate}_A"], part[f"{rate}_B"]
            up, down = ((a > ZERO) & (b > ZERO)).sum(), ((a < -ZERO) & (b < -ZERO)).sum()
            opposite = (((a > ZERO) & (b < -ZERO)) | ((a < -ZERO) & (b > ZERO))).sum()
            rows.append({"contrast": contrast, "rate": rate, "n_pairs": len(part),
                         "both_up": int(up), "both_down": int(down), "opposite": int(opposite),
                         "one_or_both_unchanged": int(len(part) - up - down - opposite)})
    return pd.DataFrame(rows)


def directions(seeds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for data, part in (("complete", seeds[seeds.scenario == "baseline"]),
                       ("incomplete", seeds[seeds.scenario != "baseline"])):
        for metric in ("eod", "fprd", "spd"):
            v = part[metric]
            rows.append({"training": data, "metric": metric, "n_models": len(v),
                         "n_positive": int((v > ZERO).sum()), "n_negative": int((v < -ZERO).sum()),
                         "min": v.min(), "max": v.max()})
    return pd.DataFrame(rows)


def build(folders: dict = FOLDERS) -> dict[str, pd.DataFrame]:
    parts = {"ranges": [], "focal": [], "gap_drops": [], "joint_moves": [],
             "directions": []}
    for design, folder in folders.items():
        read = lambda name: read_csv(Path(folder) / "tables" / f"{name}.csv")    # noqa: E731,B023
        effects = read("effects_summary")
        effects = effects[effects.metric.isin(METRICS)]
        focal = effects[(effects.contrast == "vs_equal") & (effects.scenario == "high")
                        & (effects.rate == .2)]
        for name, table in {"ranges": ranges(effects), "gap_drops":
                            gap_drops(read("effects_by_seed")), "joint_moves":
                            joint_moves(read("effects_by_seed")), "directions":
                            directions(read("seed_metrics")), "focal": focal[
                                ["share_a", "metric", "mean", "sd", "n_positive", "n_negative",
                                 "n_zero"]]}.items():
            table = table.copy()
            table.insert(0, "design", design)
            parts[name].append(table)
    return {name: pd.concat(tables, ignore_index=True) for name, tables in parts.items()}


def readable(t: dict[str, pd.DataFrame]) -> str:
    pp = lambda v: f"{100 * v:+.2f}".replace("-0.00", "0.00").replace("+0.00", "0.00")  # noqa: E731
    r = t["ranges"].set_index(["contrast", "metric", "share_a", "design"])
    lines = []
    for contrast in ("vs_baseline", "vs_equal"):
        for m in METRICS:
            cells = [r.loc[contrast, m, "all", d] for d in FOLDERS]
            lines.append([contrast, m, *(x for c in cells for x in (
                f"{pp(c.min_mean)} to {pp(c.max_mean)}", f"{int(c.cells_positive)}/{int(c.n_cells)}",
                f"{int(c.cells_mean_below_sd)}/{int(c.n_cells)}"))])
    by_share = [[contrast, m, d, *(
        f"{int(r.loc[contrast, m, s, d].cells_positive)}/{int(r.loc[contrast, m, s, d].n_cells)} "
        f"({pp(r.loc[contrast, m, s, d].min_mean)} to {pp(r.loc[contrast, m, s, d].max_mean)})"
        for s in ("0.7", "0.6", "0.5"))] for contrast in ("vs_baseline", "vs_equal")
        for m in METRICS for d in FOLDERS]
    f = t["focal"].set_index(["metric", "design", "share_a"])
    focal = []
    for m in METRICS:
        for d in FOLDERS:
            focal.append([m, d])
            for w in (.7, .6, .5):
                c = f.loc[m, d, w]
                zero = f"/{int(c.n_zero)}" if c.n_zero else ""
                focal[-1].append(f"{pp(c['mean'])} ({100 * c['sd']:.2f}) "
                                 f"{int(c.n_positive)}/{int(c.n_negative)}{zero}")
    shares = [share_name(w) for w in (.7, .6, .5)]
    plain = lambda x: md(list(x.columns), [[str(v) for v in row] for row in  # noqa: E731
                                           x.itertuples(index=False)])
    signs = t["directions"].assign(**{c: (100 * t["directions"][c]).map("{:.2f}".format)
                                      for c in ("min", "max")})
    return "\n\n".join([
        "# Single-feature vs all-features missingness", "Percentage points. "
        "single_feature: rate = share of LIMIT_BAL; all_features: rate = share of all cells of the "
        "22 predictors. Cells share references and one test set: counts are not independent "
        "confirmations.",
        "## 1. Range of mean paired changes over the full grid", md(
            ["contrast", "metric", *(f"{d} {x}" for d in FOLDERS for x in (
                "range", ">0", "mean<SD"))], lines),
        "## 2. Same, by representation: cells with positive mean (range)",
        md(["contrast", "metric", "design", *shares], by_share),
        "## 3. High minus Equal, rate 20%. Mean (sample SD) up/down[/zero]",
        md(["metric", "design", *shares], focal),
        "## 4. Seed pairs where a gap fell, by number of groups with a worse rate",
        plain(t["gap_drops"]), "## 5. Seed pairs by joint movement of the two groups' rates",
        plain(t["joint_moves"]), "## 6. Direction of signed gaps, all models", plain(signs)]) + "\n"


def main() -> None:
    if COMPARISON.exists():
        raise SystemExit(f"{COMPARISON} already exists; not overwriting")
    built = build(FOLDERS)
    with publish(COMPARISON) as draft:
        for name, table in built.items():
            table.to_csv(draft / f"{name}.csv", index=False)
        (draft / "comparison.md").write_text(readable(built))
        report = check_comparison.check(draft)
        (draft / "checks.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Verified {json.dumps(report)}\nComparison in {COMPARISON}")


if __name__ == "__main__":
    main()
