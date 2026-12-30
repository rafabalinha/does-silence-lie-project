"""Hand-worked metrics, paired changes, contrasts, summaries and comparison counts."""
import math
import unittest

import pandas as pd

import synthetic                                 # noqa: F401  puts src/ on the path
import analyze_single_feature as ar
import compare_designs


def counts(a: tuple, b: tuple) -> dict:
    """(tp, fn, fp, tn) for A and B, with the primary metrics worked out from them."""
    row = {f"{k}_{g}": v for g, c in (("A", a), ("B", b))
           for k, v in zip(("tp", "fn", "fp", "tn"), c)}
    row["abs_eod"] = abs(b[0] / (b[0] + b[1]) - a[0] / (a[0] + a[1]))
    row["abs_fprd"] = abs(b[2] / (b[2] + b[3]) - a[2] / (a[2] + a[3]))
    return row


def toy() -> pd.DataFrame:
    """Two seeds, two representations, two rates; value = simple known function."""
    rows = []
    for seed in (1, 2):
        for w in (.7, .5):
            cells = [(0.0, "baseline", 0.0)] + [
                (r, s, 10 * r * k) for r in (.2, .3)
                for s, k in (("equal", 1), ("moderate", 2), ("high", 4))]
            for r, s, add in cells:
                # seed and representation shifts must cancel; the 50/50 effect is doubled
                rows.append((seed, w, r, s, "m", 100 * seed + 10 * w + add * (2 if w == .5 else 1)))
    return pd.DataFrame(rows, columns=["seed", "share_a", "rate", "scenario", "metric", "value"])


class ComplementaryMetrics(unittest.TestCase):
    def test_hand_worked_example(self):
        # A: 100 rows, 20 + 10 = 30 flagged; TPR .5, FPR 1/6. B: 50 rows, 4 + 6 = 10
        # flagged; TPR .4, FPR .15. SPD = .2 - .3; gaps .1 and 1/60.
        row = ar.add_complementary(pd.DataFrame([counts((20, 20, 10, 50), (4, 6, 6, 34))])).iloc[0]
        self.assertAlmostEqual(row.ppr_A, .3)
        self.assertAlmostEqual(row.ppr_B, .2)
        self.assertAlmostEqual(row.spd, -.1)
        self.assertAlmostEqual(row.abs_spd, .1)
        self.assertAlmostEqual(row.eoddsd, .1)

    def test_eoddsd_is_the_worst_gap_not_the_average(self):
        # TPR .5 vs .5; FPR .1 vs .4: the FPR gap wins.
        row = ar.add_complementary(pd.DataFrame([counts((5, 5, 1, 9), (5, 5, 4, 6))])).iloc[0]
        self.assertAlmostEqual(row.eoddsd, .3)

    def test_parity_of_predictions_does_not_imply_equal_errors(self):
        row = ar.add_complementary(pd.DataFrame([counts((10, 0, 0, 10), (5, 5, 5, 5))])).iloc[0]
        self.assertEqual(row.spd, 0)
        self.assertAlmostEqual(row.eoddsd, .5)

    def test_maximum_is_taken_before_averaging(self):
        # Seed gaps (.4, 0) and (0, .4): mean of maxima .4, maximum of means .2.
        rows = [counts((5, 5, 5, 5), (9, 1, 5, 5)), counts((5, 5, 5, 5), (5, 5, 9, 1))]
        self.assertAlmostEqual(ar.add_complementary(pd.DataFrame(rows)).eoddsd.mean(), .4)


class Pairing(unittest.TestCase):
    def test_changes_use_own_seed_representation_and_rate(self):
        long = toy().sample(frac=1, random_state=0)            # order must not matter
        base, equal = ar.paired(long, "baseline"), ar.paired(long, "equal")
        self.assertEqual((len(base), len(equal)), (24, 16))
        k = {"equal": 1, "moderate": 2, "high": 4}
        for r in base.itertuples():
            self.assertAlmostEqual(r.value, 10 * r.rate * k[r.scenario] * (2 if r.share_a == .5 else 1))
        for r in equal.itertuples():
            self.assertAlmostEqual(
                r.value, 10 * r.rate * (k[r.scenario] - 1) * (2 if r.share_a == .5 else 1))

    def test_missing_or_repeated_reference_is_an_error(self):
        long = toy()
        lost = long[~((long.scenario == "baseline") & (long.seed == 1) & (long.share_a == .7))]
        with self.assertRaises(ValueError):
            ar.paired(lost, "baseline")
        with self.assertRaises(ValueError):                    # pandas MergeError
            ar.paired(pd.concat([long, long[long.scenario == "baseline"]]), "baseline")

    def test_differences_between_representations_and_rates(self):
        equal = ar.paired(toy(), "equal")
        shares = ar.between(equal, "share_a", [(.5, .7)])
        high = shares[(shares.scenario == "high") & (shares.rate == .2)]
        self.assertEqual(list(high.seed), [1, 2])
        for value in high.value:                               # 2 * 6 - 6
            self.assertAlmostEqual(value, 6)
        rates = ar.between(equal, "rate", [(.3, .2)])
        for value in rates[(rates.scenario == "high") & (rates.share_a == .7)].value:
            self.assertAlmostEqual(value, 3)                   # 9 - 6


class Summaries(unittest.TestCase):
    def test_known_values(self):
        df = pd.DataFrame({"cell": "x", "seed": [1, 2, 3, 4], "value": [-1, 0, 1e-15, 5]})
        row = ar.summarize(df, n=4).iloc[0]
        self.assertAlmostEqual(row["mean"], 1)
        self.assertAlmostEqual(row.sd, math.sqrt((4 + 1 + 1 + 16) / 3))     # ddof = 1
        self.assertEqual((row.n_positive, row.n_negative, row.n_zero, row.n), (1, 1, 2, 4))

    def test_wrong_or_repeated_seeds_are_an_error(self):
        for seeds in ([1, 2, 3], [1, 2, 3, 3]):
            with self.assertRaises(ValueError):
                ar.summarize(pd.DataFrame({"cell": "x", "seed": seeds, "value": 0.0}), n=4)


def by_seed(**metrics) -> pd.DataFrame:
    """One contrast, one cell, one seed per listed value."""
    return pd.DataFrame([{"contrast": "vs_equal", "seed": i, "share_a": .7, "rate": .2,
                          "scenario": "high", "metric": m, "value": v}
                         for m, values in metrics.items() for i, v in enumerate(values)])


class ComparisonCounts(unittest.TestCase):
    # Seeds: gap falls with no worse group, one, both; gap rises; gap unchanged.
    data = by_seed(abs_fprd=[-.1, -.1, -.1, .1, 0], fpr_A=[-.1, .1, .2, 0, .1],
                   fpr_B=[-.2, 0, .1, .1, .1], abs_eod=[-.1, -.1, .1, .1, -.1],
                   tpr_A=[.1, -.1, 0, 0, -.1], tpr_B=[.2, .1, 0, 0, -.2])

    def test_gap_drops(self):
        t = compare_designs.gap_drops(self.data).set_index("gap")
        columns = ["n_pairs", "n_fell", "worse_0", "worse_1", "worse_2"]
        self.assertEqual(list(t.loc["abs_fprd", columns]), [5, 3, 1, 1, 1])
        self.assertEqual(list(t.loc["abs_eod", columns]), [5, 3, 1, 1, 1])

    def test_joint_moves(self):
        t = compare_designs.joint_moves(self.data).set_index("rate")
        columns = ["both_up", "both_down", "opposite", "one_or_both_unchanged"]
        self.assertEqual(list(t.loc["fpr", columns]), [2, 1, 0, 2])
        self.assertEqual(list(t.loc["tpr", columns]), [1, 1, 1, 2])


if __name__ == "__main__":
    unittest.main()
