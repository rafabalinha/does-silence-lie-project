"""Tables of the single-feature experiment. Fits and predicts nothing.

Usage: python src/analyze_single_feature.py

Verifies the stored results, writes full-precision tables and recomputes them independently.
Units in every CSV: proportions (0.01 = 1 pp); only tables.md is in percent / percentage
points. SD is the sample SD (ddof=1) over the ten seeds. Positive class = predicted default.
Gaps are group B (male) minus A (female).
"""
import json

import pandas as pd

from check_tables import check
from design import RAW_DATA, RESULTS, load_config
from integrity import check_results, read_csv, read_json, require
from pipeline import publish
from verify_single_feature import MODELS, verify

ANALYSIS = RESULTS / "single_feature" / "analysis"
CELL = ["share_a", "rate", "scenario"]
PRIMARY = ["ba", "abs_eod", "abs_fprd"]
CONTEXT = ["eod", "fprd", "tpr_A", "tpr_B", "fpr_A", "fpr_B", "ba_A", "ba_B"]
COMPLEMENTARY = ["spd", "abs_spd", "eoddsd"]            # exploratory
METRICS = PRIMARY + CONTEXT + COMPLEMENTARY + ["ppr_A", "ppr_B"]
# Numerical zero only: separates rounding noise from the smallest changes seen here
# (check_tables.py confirms every sign with exact fractions). Not a practical threshold.
ZERO = 1e-12
SCENARIOS = ["baseline", "equal", "moderate", "high"]


# --- calculations ---------------------------------------------------------------

def add_complementary(df: pd.DataFrame) -> pd.DataFrame:
    """SPD and worst-case Equalized Odds Difference, per cell and seed, from counts."""
    df = df.copy()
    for g in "AB":
        total = df[[f"{k}_{g}" for k in ("tp", "fp", "tn", "fn")]].sum(axis=1)
        df[f"ppr_{g}"] = (df[f"tp_{g}"] + df[f"fp_{g}"]) / total
    df["spd"] = df.ppr_B - df.ppr_A
    df["abs_spd"] = df.spd.abs()
    df["eoddsd"] = df[["abs_eod", "abs_fprd"]].max(axis=1)
    return df


def to_long(df: pd.DataFrame) -> pd.DataFrame:
    return df.melt(["seed", *CELL], METRICS, var_name="metric")


def paired(long: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Change from the reference cell with the same seed, representation (and rate)."""
    keys = ["seed", "share_a", "metric"] + (["rate"] if reference == "equal" else [])
    base = long[long.scenario == reference].set_index(keys).value.rename("reference")
    skip = ["baseline"] if reference == "baseline" else ["baseline", "equal"]
    out = long[~long.scenario.isin(skip)].join(base, on=keys, validate="many_to_one")
    require(bool(out.reference.notna().all()), f"Missing {reference} reference")
    out["value"] = out.value - out.reference
    out.insert(0, "contrast", f"vs_{reference}")
    return out.drop(columns="reference")


def between(effects: pd.DataFrame, column: str, pairs: list[tuple]) -> pd.DataFrame:
    """Difference of paired effects between two levels of column, within each seed."""
    keys = [c for c in ("contrast", "seed", *CELL, "metric") if c != column]
    out = []
    for high, low in pairs:
        a, b = (effects[effects[column] == level].set_index(keys).value for level in (high, low))
        require(a.index.is_unique and set(a.index) == set(b.index), "Unmatched effects")
        diff = (a - b).reset_index()
        diff.insert(0, "comparison", f"{column} {high:g} minus {low:g}")
        out.append(diff)
    return pd.concat(out, ignore_index=True)


def summarize(values: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Mean, sample SD, range and sign counts over seeds."""
    keys = [c for c in values.columns if c not in ("seed", "value")]
    grouped = values.groupby(keys, sort=False)
    require(bool((grouped.seed.nunique() == n).all() and (grouped.size() == n).all()),
            f"Expected {n} distinct seeds per cell")
    v = grouped.value
    out = v.agg(n="count", mean="mean", sd="std", min="min", median="median", max="max")
    out["n_positive"] = v.apply(lambda x: int((x > ZERO).sum()))
    out["n_negative"] = v.apply(lambda x: int((x < -ZERO).sum()))
    out["n_zero"] = out.n - out.n_positive - out.n_negative
    return out.reset_index()


def tables(results: pd.DataFrame, n: int = 10) -> dict[str, pd.DataFrame]:
    df = add_complementary(results)
    order = pd.Categorical(df.scenario, SCENARIOS, ordered=True)
    df = df.assign(_o=order).sort_values(["share_a", "rate", "_o", "seed"],
                                         ascending=[False, True, True, True]).drop(columns="_o")
    long = to_long(df)
    effects = pd.concat([paired(long, "baseline"), paired(long, "equal")], ignore_index=True)
    shares, rates = between(effects, "share_a", [(.5, .7), (.6, .7), (.5, .6)]), \
        between(effects, "rate", [(.3, .15), (.2, .15), (.3, .2)])
    return {"seed_metrics": df[["seed", *CELL, *METRICS]],
            "config_summary": summarize(long, n),
            "effects_by_seed": effects, "effects_summary": summarize(effects, n),
            "representation_contrasts_by_seed": shares,
            "representation_contrasts_summary": summarize(shares, n),
            "rate_contrasts_by_seed": rates, "rate_contrasts_summary": summarize(rates, n)}


# --- readable tables ------------------------------------------------------------

def share_name(w: float) -> str:
    return f"{round(100 * w)}/{round(100 * (1 - w))}"


def md(header: list[str], rows: list[list[str]]) -> str:
    line = lambda cells: "| " + " | ".join(cells) + " |"          # noqa: E731
    return "\n".join([line(header), line(["---"] * len(header)), *map(line, rows)])


def pivot_md(summary: pd.DataFrame, metrics: list[str], signed: bool, counts: bool) -> str:
    """One row per cell; 'mean (SD)' in pp, with positive/negative seed counts."""
    keys = [c for c in ("contrast", "comparison", *CELL) if c in summary]
    rows = []
    for key, part in summary[summary.metric.isin(metrics)].groupby(keys, sort=False):
        part, names = part.set_index("metric"), []
        for column, value in zip(keys, key):
            names.append({"share_a": share_name, "rate": lambda r: f"{r:.0%}"}.get(
                column, str)(value))
        for m in metrics:
            row = part.loc[m]
            cell = f"{100 * row['mean']:{'+' if signed else ''}.2f} ({100 * row['sd']:.2f})"
            cell = cell.replace("-0.00 ", "0.00 ").replace("+0.00 ", "0.00 ")
            if counts:
                cell += f" {row.n_positive}/{row.n_negative}"
                cell += f"/{row.n_zero}" if row.n_zero else ""
            names.append(cell)
        rows.append(names)
    return md([*keys, *metrics], rows)


def readable(t: dict[str, pd.DataFrame]) -> str:
    c, e = t["config_summary"], t["effects_summary"]
    s, r = t["representation_contrasts_summary"], t["rate_contrasts_summary"]
    focal = t["effects_by_seed"].query(
        "contrast == 'vs_equal' and scenario == 'high' and rate == 0.2")
    rows = [[share_name(w), m, *(f"{100 * v:+.2f}" for v in part.sort_values("seed").value)]
            for m in PRIMARY for w, part in focal[focal.metric == m].groupby("share_a", sort=False)]
    seeds = [str(x) for x in sorted(focal.seed.unique())]
    complementary = ["abs_spd", "eoddsd"]
    parts = [
        ("Tables", "Mean (sample SD) over 10 seeds on "
         "one fixed test set. Rates, BA in %; gaps, changes in percentage points. `a/b` or "
         "`a/b/c`: seeds with positive/negative/zero change. Gaps are B (male) minus A (female); "
         "positive class = predicted default. SD is not a standard error."),
        ("1. Configurations: primary metrics", pivot_md(c, PRIMARY + ["eod", "fprd"], False, False)),
        ("2. Configurations: group rates", pivot_md(
            c, ["tpr_A", "tpr_B", "fpr_A", "fpr_B", "ba_A", "ba_B"], False, False)),
        ("3. Change vs complete baseline", pivot_md(
            e[e.contrast == "vs_baseline"], PRIMARY, True, True)),
        ("4. Change vs Equal at the same rate", pivot_md(
            e[e.contrast == "vs_equal"], PRIMARY, True, True)),
        ("5. High minus Equal, r = 20%, each seed (pp)",
         md(["share_a", "metric", *seeds], rows)),
        ("6. Changes in group rates and signed gaps", pivot_md(
            e, ["tpr_A", "tpr_B", "fpr_A", "fpr_B", "eod", "fprd"], True, True)),
        ("7. Difference of effects between representations (vs Equal)", pivot_md(
            s[s.contrast == "vs_equal"], PRIMARY, True, True)),
        ("8. Difference of effects between representations (vs baseline)", pivot_md(
            s[s.contrast == "vs_baseline"], PRIMARY, True, True)),
        ("9. Difference of effects between rates (30% minus 15%)", pivot_md(
            r[r.comparison == "rate 0.3 minus 0.15"], PRIMARY, True, True)),
        ("S1. Complementary metrics (exploratory): configurations",
         pivot_md(c, ["spd", *complementary, "ppr_A", "ppr_B"], False, False)),
        ("S2. Complementary metrics (exploratory): paired changes",
         pivot_md(e, complementary, True, True))]
    return "\n\n".join(f"## {title}\n\n{body}" for title, body in parts) + "\n"


# --- input checks and output ----------------------------------------------------

def load_results() -> tuple[pd.DataFrame, dict]:
    """The published results, only if every hash, count, metric and prediction agrees."""
    verified = verify(MODELS, raw=RAW_DATA)
    manifest, results = read_json(MODELS / "manifest.json"), read_csv(MODELS / "results.csv")
    check_results(results, load_config(), manifest["seeds"], manifest["rates"], "test")
    return results, verified


def main() -> None:
    if ANALYSIS.exists():
        raise SystemExit(f"{ANALYSIS} already exists; not overwriting")
    results, verified = load_results()
    built = tables(results)
    with publish(ANALYSIS) as draft:
        (draft / "tables").mkdir()
        for name, table in built.items():
            table.to_csv(draft / "tables" / f"{name}.csv", index=False)
        (draft / "tables.md").write_text(readable(built))
        report = {"inputs": verified, "tables": check(draft)}
        (draft / "checks.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Verified {json.dumps(report)}\nTables in {ANALYSIS}")


if __name__ == "__main__":
    main()
