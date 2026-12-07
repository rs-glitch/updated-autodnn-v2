"""Tests of training, splitting and the numerical parts of the engine, the networks and what-if."""

import unittest

import numpy as np
import pandas as pd

from autodnn import engine, whatif
from autodnn.models import score_file
from autodnn.nets import NetClassifier, NetRegressor
from tests.sample import sample_frame
from tests.test_project import Base

FAST = {"effort": "quick", "net": {"max_steps": 60, "epochs": 8}}       # keeps each training run short


class EngineTests(Base):
    """Training end to end on small synthetic tables: leaks, gaps, repeats, notes and new files."""

    def test_number_target_end_to_end(self):
        df = sample_frame(400)
        df["Temp F"] = df.Temperature * 1.8 + 32
        df.loc[:30, "Humidity"] = np.nan
        df.loc[40:60, "Temperature"] = np.nan
        p = self.project(df)
        p.add_step({"op": "formula", "name": "ratio", "formula": "NO2 / SO2"})
        result, model = engine.train(p, {"target": "Temperature", **FAST})
        self.assertIn("Temp F", result["leaks"])
        self.assertNotIn("Temp F", result["predictors"])
        self.assertEqual(result["rows"], 379)
        self.assertAlmostEqual(sum(result["weights"].values()), 1)
        # Engineered columns are worked out, not asked for.
        self.assertNotIn("ratio", model.inputs)
        values = {c["name"]: c["start"] for c in whatif.controls(model)}
        answer = whatif.profile(model, values)
        self.assertLess(answer["low"], answer["value"])
        self.assertEqual(set(answer["curves"]), set(model.inputs))
        found = whatif.seek(model, "max", None, values, ["NO2"], generations=3)
        self.assertEqual(found["values"]["NO2"], values["NO2"])
        self.assertGreater(whatif.profile(model, {**values, "SO2": 1e4})["distance"], 2)

    def test_category_target(self):
        df = sample_frame(400)
        df["Level"] = np.where(df.NO2 > 25, "high", "low")
        result, model = engine.train(self.project(df), {"target": "Level", **FAST})
        self.assertGreater(result["test"]["accuracy"], 0.9)
        self.assertEqual(sum(map(sum, result["confusion"])), result["held_out"])
        np.testing.assert_allclose(model.predict(df.head(5)).sum(axis=1), 1, atol=1e-6)

    def test_one_extreme_value_does_not_ruin_a_score(self):
        """A ratio with a near-zero denominator, as in the air-quality data, once broke the linear model."""
        df = sample_frame(400)
        df["ratio"] = df.NO2 / (df.Humidity - 50)
        df.loc[7, "ratio"] = 1e6
        p = self.project(df)
        for seed in (42, 1, 2):
            engine.RANDOM_SEED = seed
            try:
                result, _ = engine.train(p, {"target": "SO2", **FAST, "families": ["linear", "boost"]})
            finally:
                engine.RANDOM_SEED = 42
            self.assertGreater(min(b["test"]["r2"] for b in result["board"]), 0.0, seed)

    def test_the_same_case_measured_again_is_never_on_both_sides(self):
        """Found by the leakage audit: repeats that differ only in a reading number scored R² 0.6 on pure noise."""
        rng = np.random.default_rng(0)
        cases = pd.DataFrame({"a": rng.normal(size=500), "b": rng.normal(size=500), "noise": rng.normal(size=500)})
        df = cases.loc[cases.index.repeat(3)].reset_index(drop=True)
        df["reading"] = np.tile([0.0, 1.0, 2.0], 500)
        result, _ = engine.train(self.project(df), {"target": "noise", **FAST})
        self.assertEqual(result["split"], "group")
        self.assertLess(result["test"]["r2"], 0.1)
        self.assertTrue(any("same case" in n for n in result["notes"]))

    def test_gaps_filled_with_zero_never_invent_targets(self):
        df = sample_frame(300)
        df.loc[:29, "NO2"] = np.nan
        p = self.project(df)
        p.add_step({"op": "missing", "how": "zero"})
        result, model = engine.train(p, {"target": "NO2", **FAST})
        self.assertEqual(result["rows"], 270)
        result, _ = engine.train(p, {"target": "SO2", **FAST})
        self.assertEqual(result["rows"], 300)
        self.assertNotIn("missing", " ".join(result["notes"]))

    def test_one_input_carrying_the_prediction_is_flagged(self):
        df = sample_frame(400)
        df["rating"] = np.round(df.SO2 / 4)
        result, _ = engine.train(self.project(df), {"target": "SO2", **FAST})
        self.assertTrue(any("rating carries" in n for n in result["notes"]), result["notes"])

    def test_changing_the_data_during_training_cannot_break_the_model(self):
        """Found by the audit: undoing a column while training saved a model that could not predict."""
        p = self.project()
        p.add_step({"op": "formula", "name": "ratio", "formula": "NO2 / SO2"})
        result, model = engine.train(p, {"target": "Temperature", **FAST},
                                     progress=lambda f, t: p.steps and f > 0.5 and p.undo())
        self.assertIn("ratio", result["predictors"])
        self.assertEqual([s["name"] for s in result["steps"]], ["ratio"])
        path = self.root / "new.csv"
        sample_frame(20).to_csv(path, index=False)
        table, unreadable = score_file(model, path)
        self.assertEqual((len(table), unreadable), (20, 0))

    def test_new_files_with_text_in_numbers_and_coded_categories(self):
        p = self.project()
        p.add_step({"op": "encode", "how": "label"})
        _, model = engine.train(p, {"target": "Temperature", **FAST})
        new = sample_frame(10).astype({"NO2": object})
        new.loc[3, "NO2"] = "unknown"
        new.to_csv(self.root / "new.csv", index=False)
        table, unreadable = score_file(model, self.root / "new.csv")
        self.assertEqual(unreadable, 1)
        self.assertEqual(table["predicted Temperature"].notna().sum(), 10)

    def test_goal_search_with_gaps_everywhere(self):
        df = sample_frame(300)
        df.loc[::2, "NO2"] = np.nan
        df.loc[1::2, "SO2"] = np.nan
        _, model = engine.train(self.project(df), {"target": "Temperature", **FAST})
        values = {c["name"]: c["start"] for c in whatif.controls(model)}
        self.assertIn("value", whatif.seek(model, "max", None, values, [], generations=2))
        with self.assertRaises(ValueError):
            whatif.seek(model, "value", None, values, [])

    def test_scan(self):
        rows = {r["target"]: r for r in engine.scan(self.project())["rows"]}
        self.assertGreater(rows["SO2"]["drivers"]["NO2"], rows["SO2"]["drivers"]["Humidity"])

    def test_cancelling(self):
        with self.assertRaises(engine.Cancelled):
            engine.train(self.project(), {"target": "NO2"}, cancelled=lambda: True)


class SplitTests(unittest.TestCase):
    """Folds and held-back rows never share a repeated row, a group or a moment in time."""

    def setUp(self):
        self.df = sample_frame(300)
        self.df["batch"] = np.repeat(np.arange(60), 5).astype(float)
        self.y = self.df.NO2.to_numpy()

    def check(self, X, how, columns, keys):
        folds, held = engine.split(self.df, X, self.y, "number", how, columns, 4, 0.2)
        self.assertEqual(len(np.unique(np.concatenate([held, *[v for _, v in folds]]))), 300)
        for train, valid in folds + [(np.concatenate([v for _, v in folds]), held)]:
            self.assertFalse(set(keys[train]) & set(keys[valid]))

    def test_identical_rows_never_straddle_the_test(self):
        X = np.repeat(np.arange(100.0), 3).reshape(-1, 1)
        self.check(X, "random", [], X[:, 0])

    def test_groups_stay_together(self):
        self.check(np.random.rand(300, 2), "group", ["batch"], self.df.batch.to_numpy())

    def test_one_moment_never_sits_on_both_sides(self):
        stamps = self.df.assign(batch=np.repeat(np.arange(30), 10).astype(float))
        folds, held = engine.split(stamps, np.random.rand(300, 1), self.y, "number", "time", ["batch"], 4, 0.2)
        for train, valid in folds + [(np.concatenate([folds[0][0], *[v for _, v in folds]]), held)]:
            self.assertFalse(set(stamps.batch[train]) & set(stamps.batch[valid]))

    def test_time_order(self):
        folds, held = engine.split(self.df, np.random.rand(300, 1), self.y, "number", "time", ["batch"], 4, 0.2)
        for train, valid in folds:
            self.assertLessEqual(self.df.batch[train].max(), self.df.batch[valid].min())
        seen = np.concatenate([folds[0][0], *[v for _, v in folds]])
        self.assertLessEqual(self.df.batch[seen].max(), self.df.batch[held].min())


class MathTests(unittest.TestCase):
    """Shapley values, the 90% error band and the networks, checked against known answers."""

    def test_shapley_values_of_a_known_function(self):
        rng = np.random.default_rng(0)
        X, background = rng.normal(size=(20, 3)), rng.normal(size=(500, 3))
        values = engine.shapley(lambda x: x @ np.array([[2.0], [-1.0], [0.0]]), X, background, 400, 0)[:, :, 0]
        np.testing.assert_allclose(values[:, 0], 2 * (X[:, 0] - background[:, 0].mean()), atol=0.35)
        np.testing.assert_allclose(values[:, 2], 0, atol=1e-9)

    def test_error_band_covers_what_it_claims(self):
        rng = np.random.default_rng(1)
        x = rng.uniform(0, 10, 8000)
        y = x + rng.normal(0, 0.2 + x / 5)
        at, width = np.array(engine.error_band(y[:4000], x[:4000])).T
        self.assertAlmostEqual((np.abs(y - x)[4000:] <= np.interp(x[4000:], at, width)).mean(), 0.9, delta=0.025)

    def test_network_learns_a_threshold_and_repeats_exactly(self):
        rng = np.random.default_rng(2)
        X = rng.uniform(-1, 1, (600, 2))
        y = np.where(X[:, 0] > 0.3, 5.0, 0.0) + X[:, 1]
        a, b = (NetRegressor(epochs=30).fit(X[:500], y[:500]).predict(X[500:]) for _ in range(2))
        np.testing.assert_array_equal(a, b)
        self.assertGreater(1 - ((a - y[500:]) ** 2).mean() / y[500:].var(), 0.9)
        self.assertGreater(NetClassifier(epochs=30).fit(X[:500], y[:500] > 2).score(X[500:], y[500:] > 2), 0.95)


if __name__ == "__main__":
    unittest.main()
