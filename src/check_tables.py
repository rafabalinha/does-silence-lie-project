"""Independent recomputation of every analysis table from the confusion counts.

Standard library only, exact fractions, no code shared with analyze_single_feature.py. Checks
every seed value and summary in tables/ and that no expected row is missing. Sign counts
are exact here, so they also show that the numerical zero tolerance changed no sign.
"""
import csv
import math
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "single_feature" / "models" / "results.csv"
TOL = 1e-12
METRICS = ("ba abs_eod abs_fprd eod fprd tpr_A tpr_B fpr_A fpr_B ba_A ba_B "
           "spd abs_spd eoddsd ppr_A ppr_B").split()
SHARES, RATES, SEEDS = (.7, .6, .5), (.15, .2, .3), range(2027, 2037)


def rows(path: Path) -> list[dict]:
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def exact_metrics(r: dict) -> dict:
    m, total = {}, {}
    for g in "AB":
        tp, fp, tn, fn = (int(r[f"{k}_{g}"]) for k in ("tp", "fp", "tn", "fn"))
        m[f"tpr_{g}"], m[f"fpr_{g}"] = F(tp, tp + fn), F(fp, fp + tn)
        m[f"ba_{g}"] = (F(tp, tp + fn) + F(tn, tn + fp)) / 2
        m[f"ppr_{g}"] = F(tp + fp, tp + fp + tn + fn)
        total[g] = (tp, fp, tn, fn)
    tp, fp, tn, fn = (a + b for a, b in zip(total["A"], total["B"]))
    m["ba"] = (F(tp, tp + fn) + F(tn, tn + fp)) / 2
    m["eod"], m["fprd"] = m["tpr_B"] - m["tpr_A"], m["fpr_B"] - m["fpr_A"]
    m["spd"] = m["ppr_B"] - m["ppr_A"]
    for name in ("eod", "fprd", "spd"):
        m[f"abs_{name}"] = abs(m[name])
    m["eoddsd"] = max(m["abs_eod"], m["abs_fprd"])
    return m


def expected(cells: dict) -> dict:
    """{table: {(labels..., metric): {seed: exact value}}}"""
    level = {(w, r, s, m): {seed: cells[seed, w, r, s][m] for seed in SEEDS}
             for (_, w, r, s) in cells for m in METRICS}

    def minus(a, b):
        return {seed: a[seed] - b[seed] for seed in SEEDS}

    effects = {}
    for w, r, s, m in level:
        if s != "baseline":
            effects["vs_baseline", w, r, s, m] = minus(level[w, r, s, m],
                                                       level[w, 0.0, "baseline", m])
        if s in ("moderate", "high"):
            effects["vs_equal", w, r, s, m] = minus(level[w, r, s, m], level[w, r, "equal", m])
    shares, rates = {}, {}
    for c, w, r, s, m in effects:
        for high, low in ((.5, .7), (.6, .7), (.5, .6)):
            if w == high:
                shares[f"share_a {high:g} minus {low:g}", c, r, s, m] = minus(
                    effects[c, high, r, s, m], effects[c, low, r, s, m])
        for high, low in ((.3, .15), (.2, .15), (.3, .2)):
            if r == high:
                rates[f"rate {high:g} minus {low:g}", c, w, s, m] = minus(
                    effects[c, w, high, s, m], effects[c, w, low, s, m])
    return {"seed_metrics": level, "config_summary": level, "effects": effects,
            "representation_contrasts": shares, "rate_contrasts": rates}


KEYS = {"config_summary": ("share_a", "rate", "scenario", "metric"),
        "effects": ("contrast", "share_a", "rate", "scenario", "metric"),
        "representation_contrasts": ("comparison", "contrast", "rate", "scenario", "metric"),
        "rate_contrasts": ("comparison", "contrast", "share_a", "scenario", "metric")}


def key_of(row: dict, names: tuple) -> tuple:
    return tuple(float(row[n]) if n in ("share_a", "rate") else row[n] for n in names)


def close(text: str, value) -> bool:
    return abs(float(text) - float(value)) <= TOL


def need(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def check_summary(row: dict, values: list, where: str) -> int:
    n = len(values)
    mean, ordered = sum(values) / n, sorted(values)
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
    median = (ordered[(n - 1) // 2] + ordered[n // 2]) / 2
    for name, value in (("mean", mean), ("sd", sd), ("min", ordered[0]), ("median", median),
                        ("max", ordered[-1])):
        need(close(row[name], value), f"{where}: {name}={row[name]}, not {float(value)}")
    signs = {"n": n, "n_positive": sum(v > 0 for v in values),
             "n_negative": sum(v < 0 for v in values), "n_zero": sum(v == 0 for v in values)}
    for name, value in signs.items():
        need(int(row[name]) == value, f"{where}: {name}={row[name]}, not {value}")
    return 9


def check(folder: Path, results: Path = RESULTS) -> dict:
    cells = {(int(r["seed"]), float(r["share_a"]), float(r["rate"]), r["scenario"]):
             exact_metrics(r) for r in rows(results)}
    need(len(cells) == 300, "Expected 300 result rows")
    want, tables, done = expected(cells), Path(folder) / "tables", {}
    seen = set()
    for r in rows(tables / "seed_metrics.csv"):
        key = (int(r["seed"]), float(r["share_a"]), float(r["rate"]), r["scenario"])
        need(key in cells and key not in seen, f"seed_metrics: unexpected or repeated {key}")
        seen.add(key)
        need(all(close(r[m], cells[key][m]) for m in METRICS), f"seed_metrics: {key} differs")
    need(seen == set(cells), "seed_metrics: missing cells")
    done["seed_metrics"] = len(seen) * len(METRICS)
    for name, names in KEYS.items():
        summary = "config_summary" if name == "config_summary" else f"{name}_summary"
        found, count = set(), 0
        for r in rows(tables / f"{summary}.csv"):
            key = key_of(r, names)
            need(key in want[name] and key not in found, f"{summary}: unexpected {key}")
            found.add(key)
            count += check_summary(r, list(want[name][key].values()), f"{summary} {key}")
        need(found == set(want[name]), f"{summary}: missing rows")
        done[summary] = count
        if name != "config_summary":
            found = set()
            for r in rows(tables / f"{name}_by_seed.csv"):
                key, seed = key_of(r, names), int(r["seed"])
                need(key in want[name] and (key, seed) not in found, f"{name}: unexpected {key}")
                found.add((key, seed))
                need(close(r["value"], want[name][key][seed]), f"{name}: {key} {seed} differs")
            need(len(found) == 10 * len(want[name]), f"{name}_by_seed: missing rows")
            done[f"{name}_by_seed"] = len(found)
    smallest = min(abs(v) for table in want.values() for series in table.values()
                   for v in series.values() if v != 0)
    return {"status": "all values match", "values_checked": done, "tolerance": TOL,
            "smallest_nonzero_absolute_value": float(smallest)}
