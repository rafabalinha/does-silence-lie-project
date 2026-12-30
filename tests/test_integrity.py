"""The integrity checks accept a valid setup and reject altered copies of it.

The setup is produced by the real stages, on invented data and with a very small grid.
"""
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

from synthetic import synthetic_data             # also puts src/ on the path
import design
import integrity
import pipeline

CONFIG = design.load_config()
CONFIG["tuning"]["param_grid"] = {"n_estimators": [2, 3], "max_depth": [None, 4],
                                  "min_samples_leaf": [20, 1]}
CONFIG["n_jobs"] = 4


class SetupTest(unittest.TestCase):
    """Works on a temporary copy of one shared setup."""

    @classmethod
    def setUpClass(cls):
        if not hasattr(SetupTest, "setup"):
            folder = tempfile.TemporaryDirectory()
            unittest.addModuleCleanup(folder.cleanup)
            SetupTest.setup, SetupTest.df = Path(folder.name), synthetic_data()
            with cls.patches(), contextlib.redirect_stdout(io.StringIO()):
                for stage in pipeline.STAGES.values():
                    stage(SetupTest.setup, CONFIG)
        cls.config = CONFIG
        cls.partition = design.make_partition(cls.df, CONFIG)
        cls.pool = cls.df[cls.partition == "train_pool"]
        cls.validation = cls.df[cls.partition == "validation"]

    @staticmethod
    @contextlib.contextmanager
    def patches():
        with mock.patch.object(pipeline, "load_data", lambda: SetupTest.df.copy()), \
                mock.patch.object(integrity, "load_config", lambda: CONFIG):
            yield

    def setUp(self):
        patches = self.patches()
        patches.__enter__()
        self.addCleanup(patches.__exit__, None, None, None)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        for name in ("partition", "tuning", "pilot"):
            shutil.copytree(self.setup / name, self.out / name)

    def sample(self):
        return design.draw_sample(self.pool, 0.7, 2027, self.config)

    def mask(self, sample):
        return design.apply_mask(sample, 0.2, -0.2, 2027, "LIMIT_BAL")

    def rejects(self, message, function, *args):
        with self.assertRaisesRegex(ValueError, message):
            function(*args)

    def edit_json(self, name, **changes):
        path = self.out / name
        path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))

    def edit_csv(self, name, row, column, value):
        path = self.out / name
        table = integrity.read_csv(path)
        table[column] = table[column].astype(object)
        table.loc[row, column] = value
        table.to_csv(path, index=False)


class PartitionGuardTest(SetupTest):
    def check(self, partition, df=None):
        integrity.check_partition(self.df if df is None else df, partition, self.config)

    def test_accepts_original(self):
        self.check(pipeline.load_partition(self.out, self.df, self.config))

    def test_rejects_bad_partitions(self):
        p = self.partition
        self.rejects("Duplicate", self.check, pd.concat([p, p.iloc[:1]]))
        self.rejects("IDs differ", self.check, p.iloc[1:])
        self.rejects("labels", self.check, p.replace("test", "other"))
        moved = p.copy()
        moved[p[p == "validation"].index[0]] = "train_pool"
        self.rejects("rows, expected", self.check, moved)

    def test_rejects_swap_that_keeps_all_counts(self):
        stratum = (self.df["group"] == "A") & (self.df["y"] == 1)
        a = self.partition[stratum & (self.partition == "test")].index[0]
        b = self.partition[stratum & (self.partition == "train_pool")].index[0]
        swapped = self.partition.copy()
        swapped[a], swapped[b] = "train_pool", "test"
        self.rejects("seeded definition", self.check, swapped)

    def test_rejects_missing_file(self):
        (self.out / "partition" / "partition.csv").unlink()
        self.rejects("Missing artifact", pipeline.load_partition, self.out, self.df,
                     self.config)

    def test_rejects_changed_raw_data_or_metadata(self):
        with mock.patch.object(design, "RAW_SHA256", "0"):
            self.rejects("checksum", design.load_data)
        raw, variables = design.read_dataset()
        renamed = [{**v, "description": "AGE" if v["name"] == "X1" else v["description"]}
                   for v in variables]
        with mock.patch.object(design, "read_dataset", return_value=(raw, renamed)):
            self.rejects("metadata", design.load_data)


class InputGuardTest(SetupTest):
    cell = {"share_a": 0.7, "rate": 0.2, "gap": -0.2}

    def test_training_guard(self):
        train = self.mask(self.sample())
        check = lambda t, cell=self.cell: integrity.check_training(t, self.pool, cell, self.config)
        check(train)
        self.rejects("Mask quota", check, self.sample())
        self.rejects("Mask quota", check, train, {**self.cell, "gap": -0.1})
        self.rejects("Training quota", check, train.iloc[1:])
        self.rejects("Duplicate", check, pd.concat([train, train.iloc[:1]]))
        self.rejects("outside LIMIT_BAL", check, train.assign(y=1 - train["y"]))
        self.rejects("outside LIMIT_BAL", check, train.assign(AGE=np.nan))
        self.rejects("Observed LIMIT_BAL", check, train.assign(LIMIT_BAL=train["LIMIT_BAL"] + 1))
        leaked = train.rename(index={train.index[0]: self.validation.index[0]})
        self.rejects("outside the pool", check, leaked)
        other = {**self.config, "mask_feature": "AGE"}
        self.rejects("Only LIMIT_BAL", integrity.check_training, train, self.pool, self.cell, other)

    def test_evaluation_guard(self):
        check = lambda e: integrity.check_evaluation(e, self.pool, self.config)
        check(self.validation)
        self.rejects("complete", check, self.validation.assign(LIMIT_BAL=np.nan))
        self.rejects("overlaps", check, self.pool)
        self.rejects("counts", check, self.validation.iloc[1:])
        self.rejects("columns", check, self.validation.assign(SEX=1))

    def test_infeasible_cell_is_rejected(self):
        self.rejects("feasible", integrity.expected_design,
                     {"share_a": 0.7, "rate": 0.1, "gap": -0.2}, self.config)


class TuningGuardTest(SetupTest):
    def check(self):
        return integrity.check_tuning(self.out / "tuning", self.pool, self.config,
                                      pipeline.provenance(self.out))

    def setUp(self):
        super().setUp()
        manifest = integrity.read_json(self.out / "tuning" / "manifest.json")
        self.best, self.winner = manifest["best_params"], manifest["best_candidate"]

    def test_accepts_original(self):
        self.assertEqual(self.check(), self.best)

    def test_rejects_every_changed_hash_or_version(self):
        manifest = (self.out / "tuning" / "manifest.json").read_text()
        for key in ("config_sha256", "partition_sha256", *integrity.VERSION_KEYS):
            self.edit_json("tuning/manifest.json", **{key: "x"})
            self.rejects(f"{key} changed", self.check)
            (self.out / "tuning" / "manifest.json").write_text(manifest)

    def test_rejects_changed_parameters(self):
        self.edit_json("tuning/best_params.json", n_estimators=200)
        self.rejects("disagree", self.check)
        self.edit_json("tuning/manifest.json", best_params={**self.best, "n_estimators": 200})
        self.rejects("disagree", self.check)

    def test_rejects_wrong_winner(self):
        self.edit_json("tuning/manifest.json", best_candidate=self.winner - 1)
        self.rejects("winner", self.check)

    def test_first_candidate_wins_exact_tie(self):
        path = self.out / "tuning" / "cv_results.csv"
        cv = integrity.read_csv(path)
        scores = [c for c in cv if c.endswith("test_score")]
        self.assertGreater(self.winner, 0)
        cv.loc[0, scores] = cv.loc[self.winner, scores]     # an earlier candidate now ties
        cv.to_csv(path, index=False)
        self.rejects("winner", self.check)

    def test_rejects_tampered_cv_results(self):
        for column, value, message in (("split0_test_score", 0.9, "fold scores"),
                                       ("split0_test_score", np.nan, "Non-finite"),
                                       ("params", "{'rf__n_estimators': 1}", "Candidate")):
            self.edit_csv("tuning/cv_results.csv", 0, column, value)
            self.rejects(message, self.check)
            shutil.copy(self.setup / "tuning" / "cv_results.csv", self.out / "tuning")
        path = self.out / "tuning" / "cv_results.csv"
        integrity.read_csv(path).iloc[:-1].to_csv(path, index=False)
        self.rejects("Candidate", self.check)

    def test_rejects_tampered_folds(self):
        folds = integrity.read_csv(self.out / "tuning" / "folds.csv")
        check = lambda f: integrity.check_folds(f, self.pool, self.config)
        check(folds)
        external = folds.copy()
        external.loc[0, "ID"] = self.validation.index[0]
        self.rejects("Fold IDs", check, external)
        self.rejects("Fold IDs", check, folds.iloc[1:])
        self.rejects("stratified", check, folds.assign(fold=np.arange(len(folds)) // 3600))
        a1 = self.pool.index[(self.pool["group"] == "A") & (self.pool["y"] == 1)]
        rows = folds.index[folds["ID"].isin(a1)]
        i, j = rows[0], next(r for r in rows if folds["fold"][r] != folds["fold"][rows[0]])
        swapped = folds.copy()
        swapped.loc[[i, j], "fold"] = folds.loc[[j, i], "fold"].to_numpy()
        self.rejects("seeded definition", check, swapped)

    def test_rejects_missing_artifacts(self):
        for name in ("folds.csv", "cv_results.csv", "best_params.json", "manifest.json"):
            (self.out / "tuning" / name).unlink()
            self.rejects("Missing artifact", self.check)


class ResultGuardTest(SetupTest):
    def setUp(self):
        super().setUp()
        self.results = integrity.read_csv(self.out / "pilot" / "pilot_results.csv")

    def check(self, results):
        integrity.check_results(results, self.config, [2027], [0.2], "validation")

    def test_accepts_original(self):
        self.check(self.results)

    def test_every_numeric_field_is_protected(self):
        skip = {"fit_predict_seconds", *integrity.CELL_KEYS}
        for name in self.results.columns.drop([*skip, "evaluation_partition", "undefined_rate"]):
            changed = self.results.copy()
            changed[name] = changed[name].astype(float)
            changed.loc[3, name] += 1e-6 if name.startswith(("delta", "abs")) else 1
            with self.subTest(name), self.assertRaises(ValueError):
                self.check(changed)

    def test_rejects_wrong_schedule_or_partition(self):
        r = self.results
        self.rejects("schedule", self.check, r.iloc[:-1])
        self.rejects("Duplicate", self.check, pd.concat([r, r.iloc[:1]]))
        self.rejects("schedule", self.check, r.assign(seed=2028))
        self.rejects("validation", self.check, r.assign(evaluation_partition="test"))
        self.rejects("columns", self.check, r.drop(columns="eod"))

    def test_rejects_undefined_or_missing_values(self):
        self.rejects("undefined", self.check, self.results.assign(undefined_rate=True))
        self.rejects("eod", self.check, self.results.assign(eod=np.nan))
        self.rejects("delta", self.check, self.results.assign(delta_ba_vs_baseline=0.0))

    def test_rejects_consistent_swap_of_signs(self):
        self.rejects("eod", self.check, self.results.assign(eod=-self.results["eod"]))

    def test_rejects_malformed_counts(self):
        # +0.5/-0.5 keeps every denominator, so only an integer check can catch it.
        for up, down in (("tp_A", "fn_A"), ("fp_B", "tn_B")):
            changed = self.results.astype({up: float, down: float})
            changed.loc[3, up] += 0.5
            changed.loc[3, down] -= 0.5
            self.rejects("not a valid count", self.check, changed)
            self.rejects("not a valid count", integrity.metrics_from_counts, changed.loc[3])
        for name in (*integrity.COUNT_KEYS, *integrity.DESIGN_COUNTS, *integrity.DENOMINATORS):
            for bad in (np.nan, np.inf, -1.0, self.results[name][3] + 1e-13 + 0.25):
                changed = self.results.astype({name: float})
                changed.loc[3, name] = bad
                with self.subTest(name=name, bad=bad):
                    self.rejects("not a valid count", self.check, changed)


class EvaluationRowsTest(SetupTest):
    def test_accepts_only_the_exact_rows(self):
        check = lambda e: integrity.check_evaluation_rows(e, self.df, self.partition, "validation")
        check(self.validation)
        # Same stratum counts as validation; only IDs are inspected, nothing is predicted.
        self.rejects("IDs are not", check, self.df[self.partition == "test"])
        self.rejects("IDs are not", check, self.validation.iloc[::-1])
        for column in ("AGE", "PAY_0"):
            changed = self.validation.copy()
            changed.loc[changed.index[0], column] += 1
            integrity.check_evaluation(changed, self.pool, self.config)     # counts still fine
            self.rejects("values differ", check, changed)

    def test_runner_rejects_altered_values_before_fitting(self):
        shutil.rmtree(self.out / "pilot")
        altered = self.df.copy()
        altered.loc[self.validation.index[0], "AGE"] += 1
        with mock.patch.object(pipeline, "load_data", side_effect=[altered, self.df]), \
                mock.patch.object(pipeline, "run_cell") as run_cell:
            self.rejects("values differ", pipeline.run_pilot, self.out,
                         {**self.config, "n_jobs": 1})
            run_cell.assert_not_called()


class ProvenanceTest(SetupTest):
    def check(self):
        return integrity.check_pilot(self.out, self.pool, self.config,
                                     pipeline.provenance(self.out))

    def reset(self):
        for name in ("tuning", "pilot"):
            shutil.copytree(self.setup / name, self.out / name, dirs_exist_ok=True)

    def test_accepts_original(self):
        self.assertEqual(self.check(), integrity.read_json(
            self.out / "tuning" / "best_params.json"))

    def test_rejects_missing_or_wrong_provenance(self):
        for stage in ("tuning", "pilot"):
            name = f"{stage}/manifest.json"
            manifest = json.loads((self.out / name).read_text())
            keys = ["raw_data_sha256", "source_sha256"] + ["tuning_sha256"] * (stage == "pilot")
            for key in keys:
                (self.out / name).write_text(json.dumps(
                    {k: v for k, v in manifest.items() if k != key}))
                self.rejects(f"Missing provenance: {key}", self.check)
            for key in ("raw_data_sha256", "config_sha256", "partition_sha256", "source_sha256",
                        "numpy"):
                (self.out / name).write_text(json.dumps({**manifest, key: "x"}))
                self.rejects(f"{key} changed", self.check)
            self.reset()

    def test_rejects_tuning_files_not_used_by_the_pilot(self):
        path = self.out / "tuning" / "best_params.json"
        path.write_text(path.read_text() + "\n")        # same content, different bytes
        self.rejects("Tuning files differ", self.check)

    def test_rejects_wrong_pilot_manifest(self):
        params = {"n_estimators": 200}
        for change, message in (({"params": params}, "frozen"),
                                ({"config": {**self.config, "train_n": 1}}, "Configuration"),
                                ({"evaluation_partition": "test"}, "evaluation_partition"),
                                ({"seeds": [2028]}, "seeds")):
            self.edit_json("pilot/manifest.json", **change)
            self.rejects(message, self.check)
            self.reset()

    def test_runtime_config_must_be_the_persisted_one(self):
        integrity.check_config({**self.config, "n_jobs": 1})
        for stage in pipeline.STAGES.values():
            self.rejects("Configuration differs", stage, self.out, {**self.config, "train_n": 1})


class StageTest(SetupTest):
    def test_only_validation_reaches_the_model(self):
        shutil.rmtree(self.out / "pilot")
        seen = []

        def stop(cell, seed, pool, evaluation, params, config):
            seen.append((pool.index, evaluation.index))
            raise RuntimeError("stop before fitting")

        with mock.patch.object(pipeline, "run_cell", stop):
            with self.assertRaisesRegex(RuntimeError, "stop before fitting"):
                pipeline.run_pilot(self.out, {**self.config, "n_jobs": 1})
        self.assertTrue(seen[0][0].equals(self.pool.index))
        self.assertTrue(seen[0][1].equals(self.validation.index))
        self.assertFalse((self.out / "pilot").exists())

    def test_no_setup_stage_scores_the_test_set(self):
        self.assertEqual(set(pipeline.STAGES), {"partition", "tune", "pilot"})
        config = {**self.config, "pilot": {**self.config["pilot"], "evaluation_partition": "test"}}
        self.rejects("only be evaluated on validation", pipeline.run_pilot, self.out, config)

    def test_stages_never_overwrite(self):
        for stage in pipeline.STAGES.values():
            with self.assertRaisesRegex(SystemExit, "not overwriting"):
                stage(self.out, self.config)

    def test_failed_publish_leaves_nothing(self):
        with self.assertRaises(ValueError):
            with pipeline.publish(self.out / "new") as draft:
                (draft / "x.csv").write_text("x")
                raise ValueError("invalid result")
        self.assertEqual({p.name for p in self.out.iterdir()}, {"partition", "tuning", "pilot"})


if __name__ == "__main__":
    unittest.main()
