"""Tests of reading files, recorded changes and undo, safe formulas and the data behind the Explore views."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from autodnn import explore, formula
from autodnn.project import TRANSFORMS, Project, derive
from tests.sample import sample_frame


class Base(unittest.TestCase):
    """A temporary folder, and a helper that writes a frame to CSV and opens it as a project."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def project(self, df=None, name="d.csv", **options):
        (sample_frame() if df is None else df).to_csv(self.root / name, index=False, **options)
        return Project.create(self.root / "ws", name, self.root / name)


class ReadingTests(Base):
    """Delimiters, decimal commas, dates and column kinds are recognised when a file is read."""

    def test_delimiters_decimals_and_gaps(self):
        df = pd.DataFrame({"Air Quality Index now": [1.5, 2.5, 3.5] * 10, "b c d": ["x", None, "?"] * 10})
        for sep, decimal in ((",", "."), (";", ","), ("\t", "."), ("|", ".")):
            p = self.project(df, sep=sep, decimal=decimal)
            self.assertEqual(p.kinds["Air Quality Index now"], "number", sep)
            self.assertEqual(p.df["Air Quality Index now"].max(), 3.5)
            self.assertEqual(int(p.df["b c d"].isna().sum()), 20)

    def test_kinds(self):
        n = 60
        df = pd.DataFrame({"id": range(n), "when": pd.date_range("2024-01-01", periods=n).strftime("%Y-%m-%d"),
                           "group": ["a", "b"] * 30, "note": [f"text {i}" for i in range(n)],
                           "money": [f"{i + 1},000" for i in range(n)]})
        p = self.project(df)
        self.assertEqual(p.kinds, {"id": "number", "when": "date", "group": "category", "note": "text", "money": "number"})
        self.assertTrue(p.profile()[0]["row_number"])
        self.assertEqual(p.df["money"].iloc[1], 2000)

    def test_european_files_with_dates(self):
        """Found by the audit: dates like 01.02.2020 made comma decimals read as text."""
        path = self.root / "eu.csv"
        path.write_text("Datum;Temp;Druck\n" + "".join(f"{d:02d}.02.2020;{d},5;1.0{d:02d},25\n" for d in range(1, 29)))
        p = Project.create(self.root / "ws", "eu.csv", path)
        self.assertEqual(p.kinds, {"Datum": "date", "Temp": "number", "Druck": "number"})
        self.assertEqual(p.df["Temp"].iloc[0], 1.5)
        self.assertEqual(p.df["Druck"].iloc[0], 1001.25)
        self.assertEqual(p.df["Datum"].iloc[12].day, 13)      # one reading of the whole column: day first

    def test_unreadable_files_leave_nothing_behind(self):
        (self.root / "bad.csv").write_text("")
        with self.assertRaises(Exception):
            Project.create(self.root / "ws", "bad.csv", self.root / "bad.csv")
        self.assertEqual(list((self.root / "ws").glob("*")), [])


class ChangeTests(Base):
    """Changes to the data replay on reopening, undo cleanly and leave nothing behind when rejected."""

    def test_every_transform_then_undo(self):
        p = self.project()
        for how in TRANSFORMS:
            p.add_step({"op": "transform", "column": "NO2", "how": how, "name": how})
            self.assertEqual(p.provenance.ancestors(how), {"NO2"})
        for _ in TRANSFORMS:
            p.undo()
        self.assertEqual(list(p.df), list(sample_frame()))

    def test_reopening_rebuilds_the_same_data(self):
        p = self.project()
        p.add_step({"op": "formula", "name": "ratio", "formula": "NO2 / (SO2 + 1)"})
        p.add_step({"op": "filter", "formula": "Humidity > 40 and Site != 'east'"})
        p.add_step({"op": "hide", "columns": ["Humidity"]})
        again = Project(p.folder)
        pd.testing.assert_frame_equal(p.df, again.df)
        self.assertNotIn("Humidity", again.visible)
        self.assertEqual(again.provenance.ancestors("ratio"), {"NO2", "SO2"})

    def test_new_data_is_scaled_with_the_original_numbers(self):
        p = self.project()
        p.add_step({"op": "transform", "column": "NO2", "how": "standardize", "name": "z"})
        one = derive(p.df[["NO2"]].head(1), p.steps)
        self.assertAlmostEqual(one["z"].iloc[0], p.df["z"].iloc[0])

    def test_an_amount_of_zero_is_used(self):
        p = self.project()
        p.add_step({"op": "transform", "column": "NO2", "how": "scale", "amount": 0, "name": "zero"})
        self.assertEqual(p.df["zero"].abs().max(), 0)

    def test_rejected_changes_alter_nothing(self):
        p = self.project()
        for bad in ({"op": "filter", "formula": "NO2 > 1e9"}, {"op": "formula", "name": "NO2", "formula": "SO2"},
                    {"op": "formula", "name": "x", "formula": "SO2 +"}, {"op": "transform", "column": "Site", "how": "log"}):
            with self.assertRaises(ValueError):
                p.add_step(bad)
        self.assertEqual((p.steps, len(p.df)), ([], 300))


class FormulaTests(unittest.TestCase):
    """Formulas compute what they say and refuse code, and expressions too deep or long to evaluate safely."""

    df = pd.DataFrame({"a": [1.0, 4.0], "PM 2.5": [2.0, 0.0]})

    def test_values(self):
        for text, want in (("a ^ 2 + [PM 2.5]", [3, 16]), ("where(a > 2, 1, 0)", [0, 1]), ("-max(a, [PM 2.5])", [-2, -4])):
            np.testing.assert_allclose(formula.evaluate(text, self.df).astype(float), want)

    def test_code_is_refused(self):
        for text in ("(" * 300 + "a" + ")" * 300, "+".join(["a"] * 2000), "__import__('os')", "a.__class__", "[x for x in a]", "(lambda: a)()", "a[0]", "exec('1')", "5"):
            with self.assertRaises(ValueError, msg=text):
                formula.evaluate(text, self.df)


class ExploreTests(Base):
    """The data behind the Explore views, including columns with gaps."""

    def test_views(self):
        df = sample_frame()
        df.loc[:20, "NO2"] = np.nan
        p = self.project(df)
        self.assertEqual(len(explore.relations(p)["names"]), 4)
        self.assertEqual(len(explore.row_map(p)["x"]), 300)
        self.assertEqual(explore.column_detail(p, "SO2")["related"][0]["name"], "NO2")
        self.assertEqual(explore.page(p, 0, 10, "Site", True, "north")["rows"][0][4], "north")
        self.assertEqual(explore.columns(p, ["Site", "NO2"])["columns"]["NO2"]["values"][0], None)


if __name__ == "__main__":
    unittest.main()
