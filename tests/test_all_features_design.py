"""Masks across all predictors, and how the unchanged pipeline encodes them."""
import math
import unittest

import numpy as np
import pandas as pd

from synthetic import SMALL, synthetic_data      # also puts src/ on the path
import all_features_design as masks
import design
import modeling

CONFIG = design.load_config()
GRID = [(w, r, d) for w in (.7, .6, .5) for r in (.15, .2, .3) for d in (0.0, -.1, -.2)]
F = design.FEATURES


def missing(train):
    return train[F].isna().to_numpy()


class SyntheticData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = synthetic_data()
        cls.partition = design.make_partition(cls.df, CONFIG)
        cls.pool = cls.df[cls.partition == "train_pool"]
        cls.test = cls.df[cls.partition == "test"]

    def sample(self, share=.7, seed=2027):
        return design.draw_sample(self.pool, share, seed, CONFIG)


class MaskTest(SyntheticData):
    def test_hand_computed_quotas(self):
        # N_A*22*r_A and N_B*22*r_B, worked out by hand from the design formulas.
        for args, want in {(9800, 4200, .2, -.2): (56056, 5544), (9800, 4200, .15, -.2): (45276, 924),
                           (8400, 5600, .3, -.1): (62832, 29568), (7000, 7000, .2, 0): (30800, 30800),
                           (7000, 7000, .3, -.2): (61600, 30800)}.items():
            self.assertEqual(tuple(masks.cell_quotas(*args).values()), want)

    def test_every_cell_is_exact_and_changes_nothing_else(self):
        totals = {.15: 46200, .2: 61600, .3: 92400}
        for share, r, d in GRID:
            sample = self.sample(share)
            before = sample.copy()
            train = masks.mask_cells(sample, r, d, 2027)
            cell = {"share_a": share, "rate": r, "gap": d}
            masks.check_training(train, self.pool, cell, CONFIG)
            self.assertEqual(int(missing(train).sum()), totals[r])
            pd.testing.assert_frame_equal(sample, before)

    def test_matches_a_plain_loop_over_the_documented_stream(self):
        sample = self.sample(.6, 2031)
        train = masks.mask_cells(sample, .2, -.1, 2031)
        want = set()
        for k, (g, n) in enumerate((("A", 8400), ("B", 5600))):
            ids = [i for i in sample.index if sample.at[i, "group"] == g]
            self.assertEqual(len(ids), n)
            seq = np.random.SeedSequence(2031, spawn_key=(3, 8400, k))
            order = np.random.default_rng(seq).permutation(n * 22)
            rate = .2 + .4 * .1 if g == "A" else .2 - .6 * .1
            for p in order[:round(n * 22 * rate)]:
                want.add((ids[p // 22], F[p % 22]))
        rows, columns = np.nonzero(missing(train))
        self.assertEqual({(train.index[i], F[j]) for i, j in zip(rows, columns)}, want)

    def test_nested_deterministic_and_seeded(self):
        sample = self.sample()
        a_first = sorted(((r, d) for _, r, d in GRID[:9]), key=lambda x: x[0] - .3 * x[1])
        for g, order in (("A", a_first), ("B", sorted(a_first, key=lambda x: x[0] + .7 * x[1]))):
            rows = (sample["group"] == g).to_numpy()
            chain = [missing(masks.mask_cells(sample, r, d, 2027))[rows] for r, d in order]
            self.assertTrue(all((~b[a]).sum() == 0 for a, b in zip(chain, chain[1:])))
        one, two, other = (missing(masks.mask_cells(sample, .2, 0, s)) for s in (2027, 2027, 2028))
        self.assertTrue(np.array_equal(one, two))
        self.assertFalse(np.array_equal(one, other))

    def test_ignores_values_and_labels(self):
        sample = self.sample()
        other = sample.copy()
        other[F] = 1
        other["y"] = 1 - other["y"]
        self.assertTrue(np.array_equal(missing(masks.mask_cells(sample, .3, -.2, 2027)),
                                       missing(masks.mask_cells(other, .3, -.2, 2027))))

    def test_spreads_over_all_features_without_fixed_quotas(self):
        train = masks.mask_cells(self.sample(), .2, 0, 2027)
        counts = masks.mask_counts(train)
        for c in counts:
            values = np.array([c[f] for f in F])
            # Hypergeometric draws around 20%: near the mean, but not forced to be equal.
            spread = math.sqrt(c["n_rows"] * .2 * .8)
            self.assertLess(abs(values - .2 * c["n_rows"]).max(), 5 * spread)
            self.assertGreater(len(set(values)), 1)

    def test_rejects_bad_input_and_infeasible_or_inexact_quotas(self):
        sample = self.sample()
        masked = masks.mask_cells(sample, .2, 0, 2027)
        for frame in (masked, sample.iloc[::-1], sample[sample["group"] == "A"]):
            with self.assertRaises(ValueError):
                masks.mask_cells(frame, .2, 0, 2027)
        for r, d in ((.1, -.2), (.123456, 0)):
            with self.assertRaisesRegex(ValueError, "exact feasible"):
                masks.mask_cells(sample, r, d, 2027)

    def test_guard_rejects_altered_training_data(self):
        cell = {"share_a": .7, "rate": .2, "gap": -.2}
        train = masks.mask_cells(self.sample(), .2, -.2, 2027)
        i, j = np.argwhere(~missing(train))[0]
        for column, value, message in ((F[j], 12345.0, "Observed"), (F[j], np.nan, "Mask quota"),
                                       ("y", 1 - train["y"].iloc[i], "Group or label"),
                                       ("group", "Z", "Group or label")):
            bad = train.copy()
            bad.loc[train.index[i], column] = value
            with self.subTest(column=column, message=message), \
                    self.assertRaisesRegex(ValueError, message):
                masks.check_training(bad, self.pool, cell, CONFIG)
        with self.assertRaisesRegex(ValueError, "outside the pool"):
            masks.check_training(self.test, self.pool, cell, CONFIG)


class EncodingTest(SyntheticData):
    """The unchanged pipeline: numeric NaN reaches the forest, categorical NaN is a code."""

    def setUp(self):
        self.sample_ = self.sample()
        self.train = masks.mask_cells(self.sample_, .2, -.2, 2027)
        self.model = modeling.build_pipeline(CONFIG, 2027, SMALL).fit(self.train[F],
                                                                     self.train["y"])
        self.encoder = self.model.named_steps["encode"]
        self.names = [n.split("__")[1] for n in self.encoder.get_feature_names_out()]

    def test_training_encoding(self):
        x = pd.DataFrame(self.encoder.transform(self.train[F]), columns=self.names)
        numeric = self.train[design.NUMERIC].to_numpy()
        self.assertTrue(np.array_equal(x[design.NUMERIC], numeric, equal_nan=True))
        self.assertGreater(np.isnan(numeric).sum(), 0)
        for c in design.CATEGORICAL:
            hidden = self.train[c].isna().to_numpy()
            self.assertTrue(np.array_equal(x[f"{c}_nan"], hidden))
            for code in range(4):           # observed codes keep the meaning of the raw code
                want = (self.sample_[c] == code).to_numpy() & ~hidden
                self.assertTrue(np.array_equal(x[f"{c}_{float(code)}"], want))
        self.assertFalse(any(n.startswith(("group", "y", "SEX", "ID")) for n in self.names))
        self.assertEqual(masks.encoding(self.train, self.sample_)["n_encoded"], len(self.names))

    def test_complete_evaluation_is_transformed_not_fitted(self):
        fitted = [list(map(str, c)) for c in
                  self.encoder.named_transformers_["categorical"].categories_]
        evaluation = self.test.copy()
        evaluation.iloc[0, evaluation.columns.get_loc("EDUCATION")] = 9
        x = pd.DataFrame(self.encoder.transform(evaluation[F]), columns=self.names)
        self.assertFalse(np.isnan(x).any().any())
        self.assertEqual(x[[n for n in self.names if n.endswith("_nan")]].to_numpy().sum(), 0)
        for c in design.CATEGORICAL:
            for code in range(4):
                self.assertTrue(np.array_equal(x[f"{c}_{float(code)}"], evaluation[c] == code))
        self.assertEqual(x.filter(like="EDUCATION").iloc[0].sum(), 0)     # unknown code: zeros
        self.model.predict(evaluation[F])
        self.assertEqual(fitted, [list(map(str, c)) for c in
                                  self.encoder.named_transformers_["categorical"].categories_])

    def test_float_codes_alone_change_no_prediction(self):
        # The reused baselines were fitted on integer codes, the all-features models on float codes.
        fit = lambda x: modeling.build_pipeline(CONFIG, 2027, SMALL).fit(    # noqa: E731
            x, self.sample_["y"]).predict_proba(self.test[F])
        self.assertTrue(np.array_equal(fit(self.sample_[F]), fit(self.sample_[F].astype(float))))

    def test_lost_codes_are_counted(self):
        sample = self.sample_.copy()
        sample.iloc[0, sample.columns.get_loc("MARRIAGE")] = 7
        train = masks.mask_cells(sample, .2, 0, 2027)
        train.iloc[0, train.columns.get_loc("MARRIAGE")] = np.nan
        self.assertEqual(masks.encoding(train, sample)["n_codes_lost"], 1)


if __name__ == "__main__":
    unittest.main()
