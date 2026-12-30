"""Tables of the all-features experiment. Fits and predicts nothing.

Usage: python src/analyze_all_features.py

Joins the 30 reused baselines with the 270 all-features cells and applies the same table code
and independent recomputation as the single-feature analysis. Adds the paired comparison
between designs:
  scope_level      all-features cell minus the single-feature cell of the same configuration
  scope_vs_equal   change from Equal in this design minus the same single-feature change
Scope and amount of missingness change together (r of the matrix vs r/22): these are not
isolated scope effects. Same units and sign conventions as analyze_single_feature.py.
"""
import json

import pandas as pd

from all_features_experiment import MODELS, PLAN
from analyze_single_feature import (CELL, PRIMARY, add_complementary, paired, pivot_md, readable,
                                    summarize, tables, to_long)
from check_tables import METRICS, check, check_summary, exact_metrics, need
from design import RAW_DATA, RESULTS
from integrity import read_csv
from pipeline import publish
from verify_all_features import SINGLE_FEATURE, verify_all_features

ANALYSIS = RESULTS / "all_features" / "analysis"
SHARED = ["seed", *CELL, *[f"{k}_{g}" for g in "AB" for k in ("tp", "fn", "fp", "tn")],
          "ba", "eod", "fprd", "abs_eod", "abs_fprd",
          *[f"{k}_{g}" for g in "AB" for k in ("tpr", "fpr", "ba")]]


def combine(every: pd.DataFrame, single: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([single.loc[single.scenario == "baseline", SHARED], every[SHARED]],
                     ignore_index=True)


def scope_contrasts(combined: pd.DataFrame, single: pd.DataFrame) -> pd.DataFrame:
    new, old = (to_long(add_complementary(df[SHARED])) for df in (combined, single))
    parts = {"scope_level": [x[x.scenario != "baseline"] for x in (new, old)],
             "scope_vs_equal": [paired(x, "equal").drop(columns="contrast") for x in (new, old)]}
    keys, out = ["seed", *CELL, "metric"], []
    for name, (a, b) in parts.items():
        both = a.merge(b, on=keys, suffixes=("", "_single"), validate="one_to_one")
        need(len(both) == len(a) == len(b), f"{name}: unmatched cells")
        both["value"] -= both.pop("value_single")
        both.insert(0, "contrast", name)
        out.append(both)
    return pd.concat(out, ignore_index=True)


def check_scope(summary: pd.DataFrame, combined: pd.DataFrame, single: pd.DataFrame) -> int:
    """Recompute the scope summary from counts with exact fractions."""
    new, old = ({(r["share_a"], r["rate"], r["scenario"], r["seed"]): exact_metrics(r)
                 for r in df.to_dict("records")} for df in (combined, single))
    seeds, checked = sorted(single.seed.unique()), 0
    need(len(summary) == len(METRICS) * (27 + 18), "Scope summary: missing rows")
    for r in summary.to_dict("records"):
        w, rate, s, m = r["share_a"], r["rate"], r["scenario"], r["metric"]
        values = [new[w, rate, s, k][m] - old[w, rate, s, k][m] for k in seeds]
        if r["contrast"] == "scope_vs_equal":
            values = [v - new[w, rate, "equal", k][m] + old[w, rate, "equal", k][m]
                      for v, k in zip(values, seeds)]
        checked += check_summary(r, values, f"{r['contrast']} {w} {rate} {s} {m}")
    return checked


def main() -> None:
    if ANALYSIS.exists():
        raise SystemExit(f"{ANALYSIS} already exists; not overwriting")
    verified = verify_all_features(MODELS, PLAN, raw=RAW_DATA)
    single = read_csv(SINGLE_FEATURE["models"] / "results.csv")
    combined = combine(read_csv(MODELS / "results.csv"), single)
    built = tables(combined)
    built["scope_by_seed"] = scope_contrasts(combined, single)
    built["scope_summary"] = summarize(built["scope_by_seed"])
    scope = built["scope_summary"]
    with publish(ANALYSIS) as draft:
        (draft / "tables").mkdir()
        combined.to_csv(draft / "combined_results.csv", index=False)
        for name, table in built.items():
            table.to_csv(draft / "tables" / f"{name}.csv", index=False)
        (draft / "tables.md").write_text(
            "# Missing values across all 22 predictors (exploratory)\n\nr is a fraction of all "
            "predictor cells. Baselines are those of the single-feature experiment.\n\n"
            + readable(built)
            + "".join(f"\n## Against the single-feature experiment: {name}\n\n"
                      + pivot_md(scope[scope.contrast == name], PRIMARY, True, True) + "\n"
                      for name in ("scope_level", "scope_vs_equal")))
        report = {"inputs": verified, "tables": check(draft, draft / "combined_results.csv"),
                  "scope_values_checked": check_scope(
                      read_csv(draft / "tables" / "scope_summary.csv"), combined, single)}
        (draft / "checks.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Verified {json.dumps(report)}\nTables in {ANALYSIS}")


if __name__ == "__main__":
    main()
