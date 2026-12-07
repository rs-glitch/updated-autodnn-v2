"""Drives the real window: every button and menu item that does work."""

import os
import tempfile
import time
import tkinter as tk
import unittest
from pathlib import Path
from unittest import mock

from autodnn import gui
from autodnn.plotting import PLOT_TYPES
from tests.sample import sample_frame


class AppTests(unittest.TestCase):
    """Whole workflows through the window, with file and message dialogs patched out."""

    @classmethod
    def setUpClass(cls):
        # One window for every test, as in real use: Tk is not made for a second
        # window process-wide after the first is destroyed.
        cls.folder = tempfile.TemporaryDirectory()
        try:
            cls.app = gui.AutoDNNApp(Path(cls.folder.name) / "ws")
        except tk.TclError as exc:
            raise unittest.SkipTest(f"no display: {exc}")
        cls.app.withdraw()

    @classmethod
    def tearDownClass(cls):
        cls.app.destroy()
        cls.folder.cleanup()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        df = sample_frame(400)
        df["Temp F"] = df.Temperature * 1.8 + 32
        df.to_csv(self.path("d.csv"), index=False)
        # Dialogs would block the test. Errors and warnings are collected instead, and must stay empty.
        self.errors = []
        for name in ("showerror", "showwarning"):
            self.patch(gui.messagebox, name, lambda *a, **k: self.errors.append(a))
        self.patch(gui.messagebox, "showinfo", lambda *a, **k: None)
        self.patch(gui.messagebox, "askyesno", lambda *a, **k: False)
        self.patch(gui, "open_folder", lambda path: None)
        for w in self.app.winfo_children():
            if isinstance(w, tk.Toplevel):
                w.destroy()
        self.choose("d.csv")
        self.app.load_data()

    def patch(self, owner, name, value):
        patcher = mock.patch.object(owner, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def path(self, name):
        return os.path.join(self.tmp.name, name)

    def choose(self, name):
        for dialog in ("askopenfilename", "asksaveasfilename"):
            self.patch(gui.filedialog, dialog, lambda **k: self.path(name))

    def wait(self):
        """Run the Tk event loop, as mainloop would, until the background task ends."""
        deadline = time.time() + 240
        while self.app.busy and time.time() < deadline:
            self.app.update()
            time.sleep(0.01)
        self.assertFalse(self.app.busy, "task did not finish")
        self.assertEqual(self.errors, [])

    def newest_window(self):
        return [w for w in self.app.winfo_children() if isinstance(w, tk.Toplevel)][-1]

    def select(self, *names):
        self.app.variables.selection_clear(0, tk.END)
        for name in names:
            self.app.variables.selection_set(list(self.app.variables.get(0, tk.END)).index(name))

    def click(self, window, text):
        stack = [window]
        while stack:
            widget = stack.pop()
            if widget.winfo_class() == "TButton" and widget.cget("text") == text:
                widget.invoke()
                return
            stack += widget.winfo_children()
        self.fail(f"no button named {text}")

    def test_prepare_train_try_and_report(self):
        a = self.app
        a.target.set("Temperature")
        a.refresh_choices()
        self.assertIn("Temp F", a._choices["leaks"])
        self.select("NO2")
        a.transform.set("scale")
        a.params["factor"].set("2")
        self.click(a, "Apply Transform")
        self.assertIn("NO2 scale", a.df)
        self.assertAlmostEqual(a.df["NO2 scale"].iloc[0], 2 * a.df["NO2"].iloc[0])
        self.select("SO2")
        a.transform.set("log")
        a.as_new.set(False)
        self.click(a, "Apply Transform")
        self.assertNotIn("SO2", a.project.visible)
        a.as_new.set(True)
        a.formula_dialog()
        window = self.newest_window()
        entries = [w for w in window.winfo_children()[0].winfo_children() if w.winfo_class() == "TEntry"]
        entries[0].insert(0, "ratio")
        entries[1].insert(0, "NO2 / Humidity")
        self.click(window, "Add Column")
        self.assertIn("ratio", a.df)
        a.undo()
        self.assertNotIn("ratio", a.df)

        a.target.set("Temperature")
        a.refresh_choices()
        a.epochs.set("8")
        a.results_folder.set(self.path("results"))
        self.click(a, "\u25b6 Run Auto DNN Analysis")
        self.assertTrue(a.busy)                 # returned at once: not frozen
        self.wait()
        self.assertEqual(a.run["target"], "Temperature")
        self.assertNotIn("Temp F", a.run["predictors"])
        saved = os.listdir(self.path("results"))
        for part in ("Temperature_1_actual_vs_predicted.png", "Temperature_4_shap_summary.png", "Temperature_report.pdf",
                     "metrics.csv", "summary.txt"):
            self.assertIn(part, saved)
        self.assertIn("NO2", a.values)
        a.input_widgets["NO2"][1].set(40)
        a.update_profile()
        self.assertIn("Temperature:", a.answer.cget("text"))
        a.goal.set("Highest")
        a.seek()
        self.wait()
        a.save_case()
        self.assertEqual(len(a.cases.get_children()), 1)

        self.choose("r.pdf")
        a.save_report()
        self.assertGreater(os.path.getsize(self.path("r.pdf")), 20_000)
        self.patch(gui.filedialog, "askopenfilename", lambda **k: self.path("d.csv"))
        self.patch(gui.filedialog, "asksaveasfilename", lambda **k: self.path("p.csv"))
        a.predict_file()
        with open(self.path("p.csv")) as fh:
            self.assertIn("predicted Temperature", fh.readline())
        a.fit_view.set("Errors")
        a._draw_fit()
        a.open_project(a.project.id)            # reopening finds the saved model
        self.assertEqual([r["target"] for r in a.runs], ["Temperature"])
        self.assertEqual(self.errors, [])
        self.patch(gui.messagebox, "askyesno", lambda *x, **k: True)
        a.delete_project()                      # found by the audit: this used to crash
        self.assertIsNone(a.project)
        self.assertEqual(a.variables.size(), 0)

    def test_all_variables_optimize_and_load_options(self):
        a = self.app
        a.missing_var.set("Drop rows")
        a.encoding_var.set("Ordinal Encoding")
        df = sample_frame(300)
        df.loc[:9, "NO2"] = None
        df.to_csv(self.path("gaps.csv"), index=False)
        self.choose("gaps.csv")
        a.load_data()
        self.assertEqual(len(a.df), 290)
        self.assertEqual(a.project.kinds["Site"], "number")
        a.missing_var.set(gui.MISSING_OPTIONS[0])
        a.encoding_var.set(gui.ENCODING_OPTIONS[0])
        a.target.set(gui.ALL)
        a.epochs.set("8")
        a.families = ["net", "linear"]
        a.results_folder.set(self.path("all"))
        a.run_analysis()
        self.wait()
        self.assertEqual(len(a.runs), 5)
        a.tune_target.set("SO2")
        a.trials.set("8")
        a.timeout.set("60")
        a.run_optimize()
        self.wait()
        self.assertEqual(a.runs[0]["effort"], "thorough")
        a.families = None

    def test_categories_and_explore(self):
        a = self.app
        a.target.set("Site")
        a.refresh_choices()
        self.assertEqual(a.task.get(), "A category")
        a.epochs.set("8")
        a.families = ["net", "boost", "linear"]
        a.run_analysis()
        self.wait()
        a.families = None
        self.assertIn("right", a.headline.cget("text"))
        a.study_folder.set(self.path("study"))
        for study in ("pca", "correlation", "qq_plots", "clustering"):
            a.run_study(study)
            self.wait()
        a.mi_target.set("NO2")
        a.run_study("mutual_information")
        self.wait()
        self.assertEqual(len(os.listdir(self.path("study"))), 7)
        a.run_scan()
        self.wait()
        a.show_correlations()
        a.show_map()
        a.x.set("Site")
        a.y.set("NO2")
        a.z.set("SO2")
        a.colour.set("Humidity")
        for kind in PLOT_TYPES:
            a.plot_type.set(kind)
            a.draw_plot()
            self.assertEqual(self.errors, [], kind)
        a.x.set("Humidity")
        a.plot_type.set("Scatter")
        a.draw_plot()
        a.show_comparison()
        a.overlay.set(True)
        a.colour.set("")
        a.y.set("SO2")
        a.draw_plot()
        a.show_preview()
        a.show_statistics()
        a.show_history()
        self.choose("out.xlsx")
        a.export_data()
        self.assertTrue(os.path.exists(self.path("out.xlsx")))
        self.assertEqual(self.errors, [])

    def test_stop(self):
        """Stop ends training without saving a model, and the data cannot be changed while it runs."""
        a = self.app
        a.target.set("NO2")
        a.refresh_choices()
        a.run_analysis()
        self.select("SO2")
        self.patch(gui.messagebox, "showinfo", lambda *x, **k: self.errors.append(("busy",) + x))
        self.assertFalse(a._change({"op": "hide", "columns": ["SO2"]}))   # no data changes while training
        self.assertEqual(self.errors.pop()[0], "busy")
        a.stop.set()                            # as if Stop were pressed at once
        self.wait()
        self.assertEqual(a.status.cget("text"), "Stopped")
        self.assertEqual(a.runs, [])


if __name__ == "__main__":
    unittest.main()
