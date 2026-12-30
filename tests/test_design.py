"""Data split, samples, single-feature masks, model and metrics."""
import math
import unittest

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier

from synthetic import SMALL                      # also puts src/ on the path
import design
from design import STRATA
from integrity import check_training, expected_design
from modeling import build_pipeline, evaluate, joint_folds, predict
from pipeline import add_paired_changes, configurations

EXPECTED_TRAIN = {0.7: (2036, 7764, 1015, 3185), 0.6: (1745, 6655, 1353, 4247),
                  0.5: (1454, 5546, 1692, 5308)}


def counts(df: pd.DataFrame) -> tuple:
    return tuple(int(((df["group"] == g) & (df["y"] == y)).sum()) for g, y in STRATA)


class ExperimentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = design.load_config()
        cls.df = design.load_data()
        cls.partition = design.make_partition(cls.df, cls.config)
        cls.pool = cls.df[cls.partition == "train_pool"]
        cls.validation = cls.df[cls.partition == "validation"]
        cls.held_out = set(cls.df.index[cls.partition != "train_pool"])

    def sample(self, share=0.7, seed=2027):
        return design.draw_sample(self.pool, share, seed, self.config)

    def mask(self, sample, rate=0.2, gap=-0.2, seed=2027):
        return design.apply_mask(sample, rate, gap, seed, "LIMIT_BAL")


class PartitionTest(ExperimentTest):
    def test_counts_per_stratum(self):
        expected = {"train_pool": (2257, 8609, 1723, 5409),
                    "validation": (753, 2870, 575, 1803), "test": (753, 2870, 575, 1803)}
        for name, n in expected.items():
            self.assertEqual(counts(self.df[self.partition == name]), n)
        self.assertEqual(len(self.partition), 30000)
        self.assertTrue(self.partition.index.is_unique)

    def test_deterministic_and_seeded(self):
        again = design.make_partition(self.df, self.config)
        pd.testing.assert_series_equal(self.partition, again)
        other = design.make_partition(self.df, {**self.config, "split_seed": 1})
        self.assertFalse(self.partition.equals(other))

    def test_streams_are_distinct_and_repeatable(self):
        draws = [tuple(design.rng(2027, s, k).integers(0, 2**31, 5))
                 for s in design.STREAMS for k in (0, 1)]
        self.assertEqual(len(set(draws)), len(draws))
        self.assertEqual(draws[0], tuple(design.rng(2027, "partition", 0).integers(0, 2**31, 5)))


class SampleTest(ExperimentTest):
    def test_quotas_ids_and_overlap_in_all_repetitions(self):
        for seed in range(2027, 2037):
            samples = {s: self.sample(s, seed) for s in self.config["shares_a"]}
            for share, sample in samples.items():
                self.assertEqual(counts(sample), EXPECTED_TRAIN[share])
                self.assertTrue(sample.index.is_unique)
                self.assertFalse(set(sample.index) & self.held_out)
            for k, (g, y) in enumerate(STRATA):      # smaller quota nested in larger
                ids = [set(design.stratum_ids(s, g, y)) for s in samples.values()]
                ids.sort(key=len)
                self.assertTrue(ids[0] <= ids[1] <= ids[2])

    def test_seed_controls_sample(self):
        self.assertTrue(self.sample().equals(self.sample()))
        self.assertFalse(self.sample().index.equals(self.sample(seed=2028).index))

    def test_infeasible_quota_raises(self):
        with self.assertRaises(ValueError):
            design.draw_sample(self.pool.iloc[:5000], 0.7, 2027, self.config)


class MaskTest(ExperimentTest):
    def test_all_27_cells_exact(self):
        cells = 0
        for share in self.config["shares_a"]:
            sample = self.sample(share)
            n = sample["group"].value_counts()
            for rate in self.config["rates"]:
                for gap in self.config["scenarios"].values():
                    train = self.mask(sample, rate, gap)
                    missing = train["LIMIT_BAL"].isna()
                    r_a, r_b = rate - (1 - share) * gap, rate + share * gap
                    self.assertEqual(missing.sum(), round(14000 * rate))
                    for g, r in (("A", r_a), ("B", r_b)):
                        self.assertAlmostEqual(missing[train["group"] == g].sum(), n[g] * r, 6)
                    cells += 1
        self.assertEqual(cells, 27)

    def test_only_limit_bal_changes_and_input_not_mutated(self):
        sample = self.sample()
        before = sample.copy()
        train = self.mask(sample)
        pd.testing.assert_frame_equal(sample, before)
        pd.testing.assert_frame_equal(train.drop(columns="LIMIT_BAL"),
                                      sample.drop(columns="LIMIT_BAL"))
        kept = train["LIMIT_BAL"].notna()
        self.assertTrue((train["LIMIT_BAL"][kept] == sample["LIMIT_BAL"][kept]).all())
        self.assertFalse(self.df.isna().any().any())

    def masked_ids(self, sample, group, **kwargs):
        train = self.mask(sample, **kwargs)
        return set(train.index[train["LIMIT_BAL"].isna() & (train["group"] == group)])

    def test_exact_and_nested_in_all_seeds_shares_rates_gaps(self):
        rates = self.config["rates"]
        gaps = list(self.config["scenarios"].values())           # 0, -0.1, -0.2
        for seed in range(2027, 2037):
            for share in self.config["shares_a"]:
                sample = self.sample(share, seed)
                before = sample.copy()
                ids = {}
                for rate in rates:
                    for gap in gaps:
                        train = self.mask(sample, rate, gap, seed)
                        check_training(train, self.pool, {"share_a": share, "rate": rate,
                                                          "gap": gap}, self.config)
                        missing = train["LIMIT_BAL"].isna()
                        for g in "AB":
                            ids[g, rate, gap] = set(
                                train.index[missing & (train["group"] == g)])
                self.assertTrue(sample.equals(before))
                for rate in rates:       # wider gap: A gains and B loses masked rows
                    for less, more in zip(gaps, gaps[1:]):
                        self.assertLess(ids["A", rate, less], ids["A", rate, more])
                        self.assertGreater(ids["B", rate, less], ids["B", rate, more])
                for gap in gaps:         # higher rate: both groups gain
                    for g in "AB":
                        for low, high in zip(rates, rates[1:]):
                            self.assertLess(ids[g, low, gap], ids[g, high, gap])

    def test_deterministic_and_seeded(self):
        sample = self.sample()
        for g in "AB":
            self.assertEqual(self.masked_ids(sample, g), self.masked_ids(sample, g))
            self.assertNotEqual(self.masked_ids(sample, g), self.masked_ids(sample, g, seed=2028))

    def test_invalid_mask_inputs_raise(self):
        sample = self.sample()
        for bad in (self.mask(sample), sample.assign(group="C"),
                    pd.concat([sample, sample.iloc[:1]])):
            with self.assertRaises(ValueError):
                self.mask(bad)
        with self.assertRaises(ValueError):
            design.apply_mask(sample, 0.2, 0.0, 2027, "SEX")

    def test_expected_design_agrees_with_generator(self):
        for share in self.config["shares_a"]:
            quota = design.train_quotas(share, self.config)
            expected = expected_design({"share_a": share, "rate": 0.2, "gap": -0.2}, self.config)
            self.assertEqual([quota[s] for s in STRATA],
                             [expected[f"n_train_{g}{y}"] for g, y in STRATA])

    def test_mask_ignores_features_and_label(self):
        sample = self.sample()
        changed = sample.assign(y=1 - sample["y"], AGE=0.0, LIMIT_BAL=sample["LIMIT_BAL"][::-1].values)
        self.assertTrue(self.mask(sample)["LIMIT_BAL"].isna().equals(
            self.mask(changed)["LIMIT_BAL"].isna()))

    def test_baseline_and_infeasible(self):
        sample = self.sample()
        pd.testing.assert_frame_equal(self.mask(sample, 0.0, 0.0), sample)
        with self.assertRaises(ValueError):          # r=10%, d=-20 pp gives r_B < 0
            design.mask_quotas(9800, 4200, 0.1, -0.2)


class ModelTest(ExperimentTest):
    def test_features_exclude_id_sex_target(self):
        self.assertEqual(len(design.FEATURES), 22)
        self.assertEqual(len(set(design.FEATURES)), 22)
        self.assertFalse({"ID", "SEX", "y", "Y", "group"} & set(design.FEATURES))

    def test_folds_jointly_stratified_inside_pool(self):
        folds = joint_folds(self.pool, self.config)
        self.assertEqual(len(folds), 5)
        held = np.concatenate([v for _, v in folds])
        self.assertEqual(sorted(held), list(range(len(self.pool))))
        total = np.array(counts(self.pool))
        for fit, val in folds:
            self.assertFalse(set(fit) & set(val))
            self.assertFalse(set(self.pool.index[np.r_[fit, val]]) & self.held_out)
            self.assertTrue((np.abs(np.array(counts(self.pool.iloc[val])) - total / 5) <= 1).all())

    def test_encoding_is_dense_train_fitted_and_keeps_nan(self):
        train = self.mask(self.sample())
        train = train[train["EDUCATION"] != 0]       # code 0 becomes unseen
        model = build_pipeline(self.config, 1, SMALL).fit(train[design.FEATURES], train["y"])
        encode = model.named_steps["encode"]
        matrix = encode.transform(train[design.FEATURES])
        self.assertIsInstance(matrix, np.ndarray)
        np.testing.assert_array_equal(np.isnan(matrix[:, 0]), train["LIMIT_BAL"].isna())
        self.assertFalse(np.isnan(matrix[:, 1:]).any())
        categories = encode.named_transformers_["categorical"].categories_
        for name, seen in zip(design.CATEGORICAL, categories):
            self.assertEqual(set(seen), set(train[name]))
        unseen = self.df[self.df["EDUCATION"] == 0].iloc[:1][design.FEATURES]
        n_num, n_edu = len(design.NUMERIC), len(categories[0])
        self.assertEqual(encode.transform(unseen)[0, n_num:n_num + n_edu].sum(), 0)

    def test_fit_is_deterministic_and_follows_threshold(self):
        train = self.mask(self.sample())
        fit = lambda: build_pipeline(self.config, 1, SMALL).fit(train[design.FEATURES], train["y"])
        first, mismatches = predict(fit(), self.validation)
        np.testing.assert_array_equal(first, predict(fit(), self.validation)[0])
        self.assertEqual(mismatches, 0)

    def test_random_forest_exact_tie_is_class_0(self):
        # Identical rows with balanced labels and no bootstrap: every tree is a single
        # leaf with p = 0.5, so the forest ties exactly whatever the seed.
        data = pd.concat([self.pool.iloc[[0]]] * 8, ignore_index=True)
        x, y = data[design.FEATURES], np.array([0, 1] * 4)
        for seed in (1, 2027):
            model = build_pipeline(self.config, seed, {"n_estimators": 100, "bootstrap": False})
            model.fit(x, y)
            self.assertTrue((model.predict_proba(x) == 0.5).all())
            predicted, mismatches = predict(model, data)
            self.assertEqual((set(predicted), mismatches), ({0}, 0))
        folds = [(np.arange(8), np.arange(8))]
        search = GridSearchCV(model, {"rf__n_estimators": [100]}, cv=folds, refit=False,
                              scoring=lambda m, a, b: float((m.predict(a) == 0).all()))
        self.assertEqual(search.fit(x, y).best_score_, 1.0)

    def test_exact_tie_is_class_0_here_and_in_grid_search(self):
        x, y = np.zeros((8, 1)), np.array([0, 1] * 4)
        tree = DecisionTreeClassifier().fit(x, y)
        self.assertEqual(tree.predict_proba(x)[0, 1], 0.5)
        self.assertEqual(set(tree.predict(x)), {0})
        search = GridSearchCV(DecisionTreeClassifier(), {"max_depth": [1, 2]}, refit=False,
                              scoring="balanced_accuracy", cv=[(np.arange(8), np.arange(8))])
        search.fit(x, y)
        self.assertEqual(search.best_score_, 0.5)
        self.assertEqual(search.best_index_, 0)      # tied candidates: first wins


class MetricTest(unittest.TestCase):
    def test_signs_and_counts(self):
        # A: TPR 1/2, FPR 1/4; B: TPR 1, FPR 0
        y = [1, 1, 0, 0, 0, 0, 1, 1, 0, 0]
        p = [1, 0, 1, 0, 0, 0, 1, 1, 0, 0]
        m = evaluate(y, p, list("AAAAAABBBB"))
        self.assertEqual((m["tp_A"], m["fn_A"], m["fp_A"], m["tn_A"]), (1, 1, 1, 3))
        self.assertEqual((m["eod"], m["fprd"]), (0.5, -0.25))
        self.assertEqual((m["abs_eod"], m["abs_fprd"]), (0.5, 0.25))
        self.assertAlmostEqual(m["ba"], (3 / 4 + 5 / 6) / 2)
        self.assertFalse(m["undefined_rate"])

    def test_undefined_rate_is_nan_not_zero(self):
        m = evaluate([1, 0, 0, 0], [1, 0, 0, 1], list("AABB"))
        self.assertTrue(math.isnan(m["tpr_B"]) and math.isnan(m["eod"]))
        self.assertEqual(m["fprd"], 0.5)
        self.assertTrue(m["undefined_rate"])

    def test_invalid_inputs_raise(self):
        for args in (([1], [1, 0], ["A", "B"]), ([2], [1], ["A"]), ([1], [1], ["C"])):
            with self.assertRaises(ValueError):
                evaluate(*args)


class RunnerTest(unittest.TestCase):
    def test_design_sizes(self):
        config = design.load_config()
        self.assertEqual(len(configurations(config, [0.2])), 12)
        self.assertEqual(len(configurations(config, config["rates"])), 30)
        self.assertEqual(config["pilot"]["evaluation_partition"], "validation")

    def test_paired_changes(self):
        rows = [dict(seed=1, share_a=0.7, scenario=s, rate=r, ba=b, abs_eod=b, abs_fprd=b)
                for s, r, b in (("baseline", 0, 0.5), ("equal", 0.2, 0.6), ("high", 0.2, 0.9))]
        out = add_paired_changes(pd.DataFrame(rows)).set_index("scenario")
        self.assertAlmostEqual(out.loc["high", "delta_ba_vs_baseline"], 0.4)
        self.assertAlmostEqual(out.loc["high", "delta_ba_vs_equal"], 0.3)
        self.assertTrue(math.isnan(out.loc["baseline", "delta_ba_vs_baseline"]))


if __name__ == "__main__":
    unittest.main()
