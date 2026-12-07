"""Tests that columns derived from the target are withheld, and that honest columns are kept."""

import unittest

import numpy as np

from autodnn.statistics import to_numeric_frame
from autodnn.provenance import FeatureProvenance
from tests.sample import sample_frame


def predictors(df, target, provenance=None):
    """The columns allowed to predict `target`."""
    return set((provenance or FeatureProvenance()).select_predictors(df, target)[0])


class LeakageTests(unittest.TestCase):
    """Leaks are caught by recorded origin, by name and by value; ordinary relations are not mistaken for them."""

    def setUp(self):
        self.df = to_numeric_frame(sample_frame())

    def test_measured_columns_are_never_withheld(self):
        for target in self.df:
            self.assertEqual(predictors(self.df, target), set(self.df) - {target})

    def test_found_by_value_whatever_the_column_is_called(self):
        d = self.df
        cases = {
            "Temperature": [d.Temperature ** 2, 1.8 * d.Temperature + 32, d.Temperature * d.Humidity,
                            d.Humidity / d.Temperature, d.Temperature - d.NO2,
                            d[["Temperature", "Humidity", "NO2"]].mean(axis=1)],
            "SO2": [d.NO2 + d.SO2],
        }
        for target, columns in cases.items():
            for i, values in enumerate(columns):
                with self.subTest(target=target, case=i):
                    kept = predictors(d.assign(mystery=values), target)
                    self.assertEqual(kept, set(d) - {target})

    def test_engineered_column_stays_available_for_other_targets(self):
        d = self.df.assign(total=self.df.NO2 + self.df.SO2)
        self.assertIn("total", predictors(d, "Humidity"))

    def test_found_by_name_when_values_do_not_match_exactly(self):
        p = FeatureProvenance()
        d = self.df.assign(Temperature_opmoving_average=self.df.Temperature.rolling(5, min_periods=1).mean())
        p.register_from_names(d.columns)
        self.assertNotIn("Temperature_opmoving_average", predictors(d, "Temperature", p))

    def test_names_that_only_look_similar_are_kept(self):
        p = FeatureProvenance()
        p.register_from_names(["CO", "CO_operations", "CO_summer"])
        self.assertFalse(p.is_derived("CO_operations") or p.is_derived("CO_summer"))

    def test_chains_and_derived_targets(self):
        p = FeatureProvenance()
        p.register("b", ["a"])
        p.register("c", ["b"])
        self.assertEqual(p.ancestors("c"), {"a", "b"})
        d = self.df.rename(columns={"Temperature": "a", "Humidity": "b", "NO2": "c"})
        self.assertEqual(predictors(d, "a", p), {"SO2", "Site"})
        self.assertEqual(predictors(d, "c", p), {"SO2", "Site"})

    def test_redundant_columns_are_not_mistaken_for_leaks(self):
        """Celsius and Fahrenheit match each other, which says nothing about the target."""
        rng = np.random.default_rng(0)
        d = self.df.assign(fahrenheit=self.df.Temperature * 1.8 + 32,
                           alert=(self.df.NO2 + rng.normal(0, 3, len(self.df)) > 25).astype(float))
        self.assertEqual(predictors(d, "alert"), set(d) - {"alert"})

    def test_near_copies_are_caught(self):
        d = self.df
        rng = np.random.default_rng(3)
        for values in (d.Temperature.round(0), d.Temperature + rng.normal(0, 0.05, len(d))):
            self.assertNotIn("mystery", predictors(d.assign(mystery=values), "Temperature"))
        self.assertIn("mystery", predictors(d.assign(mystery=d.Temperature + rng.normal(0, 2, len(d))), "Temperature"))

    def test_gaps_do_not_switch_the_guard_off(self):
        d = self.df.assign(copy=self.df.Temperature * 2, sparse=np.nan)
        d.loc[:5, "sparse"] = 1.0
        d.loc[::7, "copy"] = np.nan
        self.assertNotIn("copy", predictors(d, "Temperature"))

    def test_same_groups_under_other_names(self):
        d = self.df.assign(code=self.df.Site.map({0: 7, 1: 3, 2: 5}))
        self.assertNotIn("code", predictors(d, "Site"))


if __name__ == "__main__":
    unittest.main()
