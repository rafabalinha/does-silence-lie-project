"""Both experiments, their verification and their tables, on invented data and small models."""
import base64
import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from synthetic import SMALL, StubModel, synthetic_data       # also puts src/ on the path
import all_features_design as masks
import all_features_experiment as every
import analyze_all_features
import analyze_single_feature
import check_comparison
import check_tables
import compare_designs
import design
import modeling
import pipeline
import plot_figures
import single_feature_experiment as single
import verify_all_features
import verify_single_feature
from design import sha256

CONFIG = {**design.load_config(), "n_jobs": 4}
F = design.FEATURES


def missing(train):
    return train[F].isna().to_numpy()


def quietly(function, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args)


class ExperimentsTest(unittest.TestCase):
    """One complete run of each experiment, then changes to copies of the results."""

    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.base = Path(folder.name)
        df = synthetic_data()
        partition = design.make_partition(df, CONFIG)
        partition.to_csv(cls.base / "partition.csv")
        cls.pool, cls.test = df[partition == "train_pool"], df[partition == "test"]
        cls.validation = df[partition == "validation"]
        cls.single, cls.single_plan = cls.base / "single", cls.base / "single_plan"
        cls.models, cls.plan = cls.base / "models", cls.base / "plan"
        common = {"pool": cls.pool, "evaluation": cls.test, "params": SMALL, "raw": None}
        cls.single_context = {
            **common, "identity": {"config_sha256": "synthetic"},
            "schedule": single.make_schedule(cls.pool, CONFIG),
            "partition_path": cls.base / "partition.csv"}
        single.save_plan(cls.single_context, cls.single_plan)
        cls.replace(single, "prepare", lambda config: cls.single_context)
        StubModel.seen.clear()
        with mock.patch.object(pipeline, "build_pipeline", StubModel):
            quietly(single.run, {**CONFIG, "n_jobs": 1}, cls.single, cls.single_plan)
        cls.seen = list(StubModel.seen)

        cls.sources = {"models": cls.single, "partition": cls.base / "partition.csv",
                       "schedule": cls.single_plan / "schedule.csv", "config": design.CONFIG_PATH}
        schedule, counts = every.make_schedule(cls.pool, CONFIG, cls.single)
        cls.context = {
            **common, "schedule": schedule, "mask_counts": counts, "single_verified": {},
            "sources": cls.sources, "identity": {
                "config_sha256": "synthetic", "single_feature_manifest_sha256":
                sha256((cls.single / "manifest.json").read_bytes())}}
        every.save_plan(cls.context, cls.plan)
        cls.replace(every, "prepare", lambda config: cls.context)
        quietly(every.run, CONFIG, cls.models, cls.plan)

    @classmethod
    def replace(cls, module, name, value):
        patch = mock.patch.object(module, name, value)
        patch.start()
        cls.addClassCleanup(patch.stop)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)

    def sample(self, share, seed):
        return design.draw_sample(self.pool, share, seed, CONFIG)

    def verify(self, folder):
        return verify_single_feature.verify(folder, self.single_plan / "schedule.csv",
                                            self.base / "partition.csv")

    def verify_all(self, folder):
        return verify_all_features.verify_all_features(folder, self.plan, self.sources)

    def tampered(self, source, name, edit, rehash=True):
        """Copy a run, edit one file and, by default, forge the manifest hash too."""
        folder = Path(tempfile.mkdtemp(dir=self.out)) / "models"
        shutil.copytree(source, folder)
        path = folder / name
        if path.suffix == ".json":
            content = json.loads(path.read_text())
            edit(content)
            path.write_text(json.dumps(content))
        else:
            table = pd.read_csv(path)
            edit(table)
            table.to_csv(path, index=False)
        if rehash:
            manifest = json.loads((folder / "manifest.json").read_text())
            manifest["files_sha256"][name] = sha256(path.read_bytes())
            (folder / "manifest.json").write_text(json.dumps(manifest))
        return folder

    def test_schedules_follow_the_design(self):
        grid = {(seed, w, s, r, d) for seed in range(2027, 2037) for w in (.7, .6, .5)
                for r in (.15, .2, .3) for s, d in (("equal", 0.0), ("moderate", -.1),
                                                    ("high", -.2))}
        baselines = {(seed, w, "baseline", 0.0, 0.0) for seed in range(2027, 2037)
                     for w in (.7, .6, .5)}
        for table, want in ((self.single_context["schedule"], grid | baselines),
                            (self.context["schedule"], grid)):
            keys = table[["seed", "share_a", "scenario", "rate", "gap"]]
            self.assertEqual(set(keys.itertuples(index=False, name=None)), want)
            self.assertEqual(table.groupby(["seed", "share_a"])["sample_sha256"].nunique().max(), 1)
        self.assertEqual(set(self.context["schedule"]["sample_sha256"]),
                         set(self.single_context["schedule"]["sample_sha256"]))

    def test_published_runs_verify(self):
        self.assertEqual(self.verify(self.single)["predictions"], 300 * 6001)
        summary = self.verify_all(self.models)
        self.assertEqual((summary["cells"], summary["predictions"], summary["masked_cells"]),
                         (270, 270 * 6001, 18_018_000))

    def test_models_only_scored_test_rows(self):
        self.assertEqual(len(self.seen), 300)
        self.assertTrue(all(i.equals(self.test.index) for i in self.seen))

    def test_never_overwrites(self):
        for module, folder, plan in ((single, self.single, self.single_plan),
                                     (every, self.models, self.plan)):
            with self.assertRaisesRegex(SystemExit, "not overwriting"):
                module.run(CONFIG, folder, plan)

    def test_changes_since_the_plan_stop_the_run_before_any_fit(self):
        for module, plan, context in ((single, self.single_plan, self.single_context),
                                      (every, self.plan, self.context)):
            identity, schedule = context["identity"], context["schedule"]
            for change, message in (
                    ({"identity": {**identity, "config_sha256": "x"}}, "config_sha256 changed"),
                    ({"identity": {**identity, "new": "x"}}, "Identity fields"),
                    ({"params": {"n_estimators": 1}}, "Parameters changed"),
                    ({"schedule": schedule.iloc[::-1]}, "(?i)schedule differs")):
                with self.subTest(module=module.__name__, message=message), \
                        mock.patch.object(module, "prepare", lambda config: {**context, **change}), \
                        mock.patch.object(module, "fit_one") as fit:
                    with self.assertRaisesRegex(ValueError, message):
                        module.run(CONFIG, self.out / "models", plan)
                    fit.assert_not_called()
        self.assertEqual(list(self.out.iterdir()), [])

    def test_failed_verification_publishes_nothing(self):
        for module, name, plan in ((single, "verify", self.single_plan),
                                   (every, "verify_all_features", self.plan)):
            with mock.patch.object(module, name, side_effect=ValueError("bad metric")), \
                    mock.patch.object(pipeline, "build_pipeline", StubModel), \
                    mock.patch.object(every, "build_pipeline", StubModelWithWidth):
                with self.assertRaisesRegex(ValueError, "bad metric"):
                    module.run({**CONFIG, "n_jobs": 1}, self.out / "models", plan)
        self.assertEqual(list(self.out.iterdir()), [])

    def test_changed_single_feature_results_are_not_reused(self):
        context = {**self.single_context, "raw": None}
        with mock.patch.object(single, "PLAN", self.single_plan), \
                mock.patch.object(every, "verify", lambda models, raw: self.verify(models)):
            self.assertEqual(every.check_single_feature(self.single, context)["cells"], 300)
            for change, message in (({"params": {"n_estimators": 1}}, "params differs"),
                                    ({"identity": {"config_sha256": "x"}}, "config_sha256")):
                with self.assertRaisesRegex(ValueError, message):
                    every.check_single_feature(self.single, {**context, **change})
            folder = self.tampered(self.single, "results.csv", lambda t: None, rehash=False)
            (folder / "results.csv").write_text((folder / "results.csv").read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "manifest hashes"):
                every.check_single_feature(folder, context)

    def test_single_feature_verifier_rejects_changes(self):
        flip = lambda text, i: text[:i] + ("0" if text[i] == "1" else "1") + text[i + 1:]
        seed = "records/seed_2030.json"

        def prediction(e): e["cells"][5]["predicted"] = flip(e["cells"][5]["predicted"], 17)
        def mask(e): e["cells"][5]["mask"] = flip(e["cells"][5]["mask"], 17)

        def move_mask(e):           # same group and quota, different rows
            groups, bits_ = self.pool["group"], list(e["cells"][5]["mask"])
            ids = [int(i) for i in e["samples"]["0.7"].split()]
            a = [k for k, i in enumerate(ids) if groups[i] == "A"]
            on, off = (next(k for k in a if bits_[k] == b) for b in "10")
            bits_[on], bits_[off] = "0", "1"
            e["cells"][5]["mask"] = "".join(bits_)

        def leak(e):
            ids = e["samples"]["0.7"].split()
            ids[0] = str(self.test.index[0])
            e["samples"]["0.7"] = " ".join(sorted(ids, key=int))

        def label(e): e["evaluation"]["y"] = flip(e["evaluation"]["y"], 3)
        def drop(e): e["cells"].pop()
        def order(e): e["cells"][0]["evaluation_ids_sha256"] = "x"
        def count(t): t.loc[7, ["tp_A", "fn_A"]] += [1, -1]
        def delta(t): t.loc[7, "delta_ba_vs_baseline"] += 1e-9
        def part(t): t["evaluation_partition"] = "validation"

        for name, edit, message in (
                (seed, prediction, "differs"), (seed, mask, "mask quota"),
                (seed, move_mask, "mask not planned"), (seed, leak, "non-pool"),
                (seed, drop, "every scheduled cell"), (seed, order, "evaluation order"),
                ("records/rows.json", label, "strata"), ("results.csv", count, "differs"),
                ("results.csv", delta, "delta_ba"), ("results.csv", part, "test row")):
            with self.subTest(edit.__name__), self.assertRaisesRegex(ValueError, message):
                self.verify(self.tampered(self.single, name, edit))
        with self.assertRaisesRegex(ValueError, "manifest hashes"):
            self.verify(self.tampered(self.single, seed, prediction, rehash=False))

    def test_raw_labels_are_checked(self):
        rows = pd.concat([self.pool, self.test, self.validation]).sort_index()
        raw = pd.DataFrame({"ID": rows.index, "X2": rows["group"].map({"A": 2, "B": 1}),
                            "Y": rows["y"]})
        arguments = (self.single, self.single_plan / "schedule.csv", self.base / "partition.csv")
        raw.to_csv(self.out / "raw.csv", index=False)
        self.assertTrue(verify_single_feature.verify(
            *arguments, raw=self.out / "raw.csv")["raw_labels_checked"])
        raw.assign(Y=1 - raw["Y"]).to_csv(self.out / "raw.csv", index=False)
        with self.assertRaisesRegex(ValueError, "raw data"):
            verify_single_feature.verify(*arguments, raw=self.out / "raw.csv")

    def test_single_feature_record_is_what_the_model_used(self):
        pool, evaluation = self.pool, self.test
        cell = {"share_a": 0.6, "scenario": "high", "rate": 0.3, "gap": -0.2}
        fitted, build = [], pipeline.build_pipeline

        def recording(*args):
            model = build(*args)
            fit = model.fit
            model.fit = lambda x, y: (fitted.append((x, model)), fit(x, y))[1]
            return model

        capture = {}
        with mock.patch.object(pipeline, "build_pipeline", recording):
            row = pipeline.run_cell(cell, 2031, pool, evaluation, SMALL, CONFIG, capture)
        plain = pipeline.run_cell(cell, 2031, pool, evaluation, SMALL, CONFIG)
        for r in (row, plain):
            r.pop("fit_predict_seconds")
        self.assertEqual(row, plain)
        x, model = fitted[0]
        saved = verify_single_feature.encode_cell(capture, "LIMIT_BAL")
        self.assertEqual(saved["train_ids"], verify_single_feature.id_list(x.index))
        self.assertEqual(saved["mask"], verify_single_feature.bits(np.isnan(x["LIMIT_BAL"])))
        self.assertEqual(saved["predicted"],
                         verify_single_feature.bits(model.predict(evaluation[design.FEATURES])))

    def test_layout_and_packing_agree_with_numpy(self):
        self.assertEqual(list(verify_all_features.COLUMNS), F)
        block = json.loads((self.models / "records/seed_2030_share_0.6.json").read_text())
        cell = block["cells"][5]
        train = masks.mask_cells(self.sample(.6, 2030), cell["rate"], cell["gap"], 2030)
        content = base64.b64decode(cell["mask"])
        text = "".join("1" if v else "0" for v in missing(train).ravel())   # as documented
        self.assertEqual(content, bytes(int(text[i:i + 8], 2) for i in range(0, len(text), 8)))
        decoded = np.unpackbits(np.frombuffer(content, np.uint8)).reshape(14000, 22)
        self.assertTrue(np.array_equal(decoded.astype(bool), missing(train)))

    def test_record_is_what_the_model_used(self):
        plan = self.context["schedule"].to_dict("records")[5]
        fitted, build = [], modeling.build_pipeline

        def recording(*args):
            model = build(*args)
            fit = model.fit
            model.fit = lambda x, y: (fitted.append((x.copy(), y.copy(), model)), fit(x, y))[1]
            return model

        with mock.patch.object(every, "build_pipeline", recording):
            row, item, _ = every.fit_one(plan, self.context, CONFIG)
        (x, y, model), = fitted
        self.assertEqual(list(x.columns), F)
        self.assertEqual(base64.b64decode(item["mask"]),
                         np.packbits(x.isna().to_numpy().ravel()).tobytes())
        self.assertTrue(y.equals(self.pool.loc[x.index, "y"]))
        self.assertEqual(item["predicted"], "".join(map(str, model.predict(self.test[F]))))
        published = pd.read_csv(self.models / "results.csv").iloc[5]
        self.assertTrue(all(row[k] == published[k] for k in row if k != "fit_predict_seconds"))

    def test_baselines_are_reused_not_refitted(self):
        results = pd.read_csv(self.models / "results.csv")
        single_rows = pd.read_csv(self.single / "results.csv")
        self.assertNotIn("baseline", set(results.scenario))
        r = results.iloc[100]
        same = single_rows[(single_rows.seed == r.seed) & (single_rows.share_a == r.share_a)]
        base = same[same.scenario == "baseline"].iloc[0]
        single = same[(same.scenario == r.scenario) & (same.rate == r.rate)].iloc[0]
        self.assertAlmostEqual(r.delta_abs_fprd_vs_baseline, r.abs_fprd - base.abs_fprd, places=14)
        self.assertAlmostEqual(r.delta_abs_fprd_vs_single, r.abs_fprd - single.abs_fprd, places=14)

    def test_all_features_verifier_rejects_changes(self):
        block = "records/seed_2030_share_0.7.json"

        def flip_mask(e):
            content = bytearray(base64.b64decode(e["cells"][4]["mask"]))
            content[100] ^= 1
            e["cells"][4]["mask"] = base64.b64encode(bytes(content)).decode()

        def swap_masks(e):
            a, b = e["cells"][4], e["cells"][5]
            a["mask"], b["mask"] = b["mask"], a["mask"]

        def flip_prediction(e):
            p = e["cells"][4]["predicted"]
            e["cells"][4]["predicted"] = ("0" if p[0] == "1" else "1") + p[1:]

        def layout(e): e["features"][:2] = e["features"][1::-1]
        def drop(e): e["cells"].pop()
        def sample(e): e["cells"][0]["sample_sha256"] = "x"
        def order(e): e["cells"][0]["evaluation_ids_sha256"] = "x"
        def count(t): t.loc[7, ["tp_A", "fn_A"]] += [1, -1]
        def total(t): t.loc[7, "n_masked_A"] += 1
        def metric(t): t.loc[7, "eod"] += 1e-9
        def baseline(t): t.loc[7, "delta_ba_vs_baseline"] += 1e-9
        def single(t): t.loc[7, "delta_abs_eod_vs_single"] += 1e-9
        def equal(t): t.loc[t.scenario == "equal", "delta_ba_vs_equal"] = 0.0
        def partition(t): t["evaluation_partition"] = "validation"
        def feature(t): t.loc[3, ["AGE", "PAY_0"]] += [1, -1]

        for name, edit, message in (
                (block, flip_mask, "mask not planned"), (block, swap_masks, "mask not planned"),
                (block, flip_prediction, "differs"), (block, layout, "unknown layout"),
                (block, drop, "every scheduled cell"), (block, sample, "not the stored one"),
                (block, order, "evaluation order"), ("results.csv", count, "differs"),
                ("results.csv", total, "mask totals"), ("results.csv", metric, "eod differs"),
                ("results.csv", baseline, "vs_baseline"), ("results.csv", single, "vs_single"),
                ("results.csv", equal, "vs_equal"), ("results.csv", partition, "invalid row"),
                ("mask_counts.csv", feature, "mask counts")):
            with self.subTest(edit.__name__), self.assertRaisesRegex(ValueError, message):
                self.verify_all(self.tampered(self.models, name, edit))
        with self.assertRaisesRegex(ValueError, "manifest hashes"):
            self.verify_all(self.tampered(self.models, block, flip_prediction, rehash=False))
        folder = self.tampered(self.models, block, lambda e: None)
        manifest = json.loads((folder / "manifest.json").read_text())
        manifest["params"] = {"n_estimators": 1}
        (folder / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "different code"):
            self.verify_all(folder)

    def test_quota_and_nesting_hold_without_the_planned_hash(self):
        """A mask moved within a group, with every recorded hash forged, still fails."""
        block = "records/seed_2030_share_0.7.json"
        groups = self.sample(.7, 2030)["group"].to_numpy()
        a = np.repeat(groups == "A", 22)

        def move(e, swap):
            cell = e["cells"][0]
            bits = np.unpackbits(np.frombuffer(base64.b64decode(cell["mask"]), np.uint8))
            # Free position outside every mask: inside a larger one, nesting would still hold.
            used = np.zeros(len(bits), bool)
            for other in e["cells"]:
                used |= np.unpackbits(np.frombuffer(base64.b64decode(other["mask"]),
                                                    np.uint8)).astype(bool)
            on, off = np.flatnonzero(a & (bits == 1)), np.flatnonzero(a & ~used)
            columns = {int(i) % 22: i for i in off}
            bits[on[0]] = 0
            if swap:
                bits[columns[int(on[0]) % 22]] = 1      # same column: all counts still agree
            cell["mask"] = base64.b64encode(np.packbits(bits).tobytes()).decode()

        for swap, message in ((True, "not nested"), (False, "mask counts")):
            folder = self.tampered(self.models, block, lambda e: move(e, swap))
            cell = json.loads((folder / block).read_text())["cells"][0]
            plan_folder = self.out / f"plan_{swap}"
            shutil.copytree(self.plan, plan_folder)
            plan = pd.read_csv(plan_folder / "schedule.csv")
            hit = (plan.seed == 2030) & (plan.share_a == .7) & (plan.rate == cell["rate"]) & (
                plan.scenario == cell["scenario"])
            plan.loc[hit, "mask_sha256"] = verify_all_features.digest(base64.b64decode(cell["mask"]))
            plan.to_csv(plan_folder / "schedule.csv", index=False)
            manifest = json.loads((folder / "manifest.json").read_text())
            manifest["plan_sha256"]["schedule.csv"] = sha256(
                (plan_folder / "schedule.csv").read_bytes())
            (folder / "manifest.json").write_text(json.dumps(manifest))
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                verify_all_features.verify_all_features(folder, plan_folder, self.sources)

    def test_unplanned_mask_is_never_fitted(self):
        plan = {**self.context["schedule"].to_dict("records")[0], "mask_sha256": "x"}
        with mock.patch.object(every, "build_pipeline") as build:
            with self.assertRaisesRegex(ValueError, "mask not planned"):
                every.fit_one(plan, self.context, CONFIG)
            build.assert_not_called()

    def test_tables_comparison_and_figures(self):
        """Every table is recomputed from the counts, and any changed value is rejected."""
        results = self.out / "results"
        one, two = results / "one", results / "two"
        both = {"single_feature": one, "all_features": two}
        with mock.patch.object(analyze_single_feature, "ANALYSIS", one), \
                mock.patch.object(analyze_single_feature, "load_results", lambda: (
                    pd.read_csv(self.single / "results.csv"), {})), \
                mock.patch.object(analyze_single_feature, "check", lambda folder:
                                  check_tables.check(folder, self.single / "results.csv")):
            quietly(analyze_single_feature.main)
        with mock.patch.multiple(analyze_all_features, ANALYSIS=two, MODELS=self.models,
                                 SINGLE_FEATURE=self.sources,
                                 verify_all_features=lambda *a, **k: {}):
            quietly(analyze_all_features.main)
        checked = json.loads((two / "checks.json").read_text())
        self.assertEqual(sum(checked["tables"]["values_checked"].values()), 50160)
        self.assertEqual(checked["scope_values_checked"], 9 * 16 * 45)

        comparison = results / "comparison"
        inputs = (self.single / "results.csv", self.models / "results.csv",
                  two / "tables" / "scope_by_seed.csv")
        real = check_comparison.check
        with mock.patch.object(compare_designs, "COMPARISON", comparison), \
                mock.patch.object(compare_designs, "FOLDERS", both), \
                mock.patch.object(check_comparison, "check", lambda folder: real(folder, *inputs)):
            quietly(compare_designs.main)
        self.assertEqual(json.loads((comparison / "checks.json").read_text())["distinct_models"],
                         570)
        with mock.patch.object(plot_figures, "RESULTS", results), \
                mock.patch.object(plot_figures, "FOLDERS", both):
            quietly(plot_figures.main)
        self.assertEqual(len(list((results / "figures").rglob("*.png"))), 12)

        for folder, name, column, check in (
                (one, "tables/effects_summary.csv", "mean",
                 lambda f: check_tables.check(f, self.single / "results.csv")),
                (one, "tables/seed_metrics.csv", "spd",
                 lambda f: check_tables.check(f, self.single / "results.csv")),
                (comparison, "focal.csv", "sd", lambda f: real(f, *inputs)),
                (comparison, "gap_drops.csv", "worse_1", lambda f: real(f, *inputs)),
                (comparison, "ranges.csv", "cells_positive", lambda f: real(f, *inputs))):
            copy = self.out / f"copy_{column}"
            shutil.copytree(folder, copy)
            check(copy)
            table = pd.read_csv(copy / name)
            table[column] = table[column].astype(float)
            table.loc[1, column] += 1e-9
            table.to_csv(copy / name, index=False)
            with self.subTest(name), self.assertRaises(ValueError):
                check(copy)


class StubModelWithWidth(StubModel):
    """Also reports an encoded width, which the all-features experiment stores."""
    n_features_in_ = 0

    def __getitem__(self, index):
        return self


if __name__ == "__main__":
    unittest.main()
