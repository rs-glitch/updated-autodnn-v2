"""Checks on the real air-quality data. Skipped unless its CSV is in data/."""

import tempfile
import unittest
from pathlib import Path

from autodnn import engine
from autodnn.project import Project

DATA = sorted((Path(__file__).resolve().parent.parent / "data").glob("*.csv"))
FEATURES = {"Temperature_squared": ("Temperature ^ 2", {"Temperature"}),
            "Humidity_squared": ("Humidity ^ 2", {"Humidity"}),
            "Temp_x_Humidity": ("Temperature * Humidity", {"Temperature", "Humidity"}),
            "PM2.5_PM10_ratio": ("[PM2.5] / (PM10 + 0.001)", {"PM2.5", "PM10"}),
            "NO2_SO2_sum": ("NO2 + SO2", {"NO2", "SO2"})}


@unittest.skipUnless(DATA, "put the air-quality CSV in data/ (see data/README.md)")
class AirQualityTests(unittest.TestCase):
    """Engineered features are withheld from their sources' models, and quick scores stay near the published ones."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.project = Project.create(Path(cls.tmp.name), DATA[0].name, DATA[0])
        for name, (formula, _) in FEATURES.items():
            cls.project.add_step({"op": "formula", "name": name, "formula": formula})

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_the_file_is_the_published_one(self):
        self.assertEqual(self.project.meta["sha256"][:16], "32d2121a9f027a99")
        self.assertEqual(self.project.df.shape, (5000, 15))

    def test_engineered_features_never_predict_their_own_sources(self):
        for target in ("PM2.5", "PM10", "Temperature", "Humidity", "NO2", "SO2"):
            allowed = set(engine.candidates(self.project, target)["predictors"])
            for name, (_, sources) in FEATURES.items():
                with self.subTest(target=target, feature=name):
                    self.assertEqual(name in allowed, target not in sources)

    def test_quick_models_reach_the_published_level(self):
        # Published leak-free R²: PM2.5 0.97, NO2 0.61 (experiments/results of the paper).
        for target, floor in (("PM2.5", 0.95), ("NO2", 0.55)):
            result, _ = engine.train(self.project, {"target": target, "effort": "quick"})
            self.assertGreater(result["test"]["r2"], floor, target)


if __name__ == "__main__":
    unittest.main()
