"""
The Tkinter desktop window: data loading, feature study and training on the left, plotting and
preprocessing in the middle, and the Plot, Results and Try It tabs on the right. Run with: python -m autodnn
"""

from __future__ import annotations

import gc
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import matplotlib

matplotlib.use("Agg")       # figures are embedded or saved, never opened by pyplot

import numpy as np                                                              # noqa: E402
import pandas as pd                                                             # noqa: E402
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk  # noqa: E402
from matplotlib.figure import Figure                                            # noqa: E402

from . import TITLE, __version__, engine, explore, figures, tables, whatif            # noqa: E402
from .plotting import PLOT_TYPES, Plotter                                       # noqa: E402
from .project import DATE_PARTS, TRANSFORMS                                     # noqa: E402
from .report import build_pdf                                                   # noqa: E402
from .models import score_file
from .store import Store, samples                                               # noqa: E402

matplotlib.rcParams.update(figures.STYLE)

GUIDE = """\
1. DATA LOADING
   Choose how to treat missing values and text columns, then load a CSV, Excel
   or Parquet file (File > Open Sample has two to try). "Fill inside each
   model" learns the fill from training rows only, so no information leaks.

2. PLOTTING AND PREPROCESSING (middle)
   Plot any variables; tick Hold On to draw over the current plot. Select
   variables and apply a transform, or add a column from a formula such as
   water / (cement + [fly ash]). Every change can be undone.

3. FEATURE STUDY
   PCA, correlation, Q-Q plots, clustering and mutual information, saved to the
   folder shown and displayed on the right. "What Predicts What" predicts every
   column from the others in seconds.

4. AUTO DNN ANALYSIS
   Predict one variable, or all of them. For each, five kinds of model are
   trained at once (deep network, smooth network, boosted trees, random trees,
   linear) and combined, then scored on a fifth of the rows held back from the
   start. Columns that give the answer away are withheld and listed. Figures,
   SHAP, a PDF report and metrics.csv are saved to the results folder.

5. OPTIMIZE DNN ARCHITECTURE
   Optuna searches the network's settings for one target, within the number of
   trials and the time limit, then trains with the best ones.

RESULTS AND TRY IT (right)
   Results shows the score with its likely range, a range that should hold 90%
   of predictions, what moves the prediction and every model compared. Try It
   lets you set each input and see how the prediction responds.
"""

ALL = "All variables"
MISSING_OPTIONS = ["Fill in each model", "Drop rows", "Fill with 0"]
ENCODING_OPTIONS = ["One-Hot Encoding", "Label Encoding", "Ordinal Encoding"]
EFFORTS = {"Quick": "quick", "Standard": "standard", "Thorough (Optuna search)": "thorough"}
SPLITS = {"At random": "random", "Keep groups together": "group", "Learn from earlier rows, test on later": "time"}
TASKS = {"An amount": "number", "A category": "class"}
FAMILIES = {"net": "Deep network", "smooth": "Smooth network", "boost": "Boosted trees", "forest": "Random trees",
            "linear": "Linear model"}


INK = "#1d1d1f"


def light(window) -> None:
    """
    Draw a window in the light appearance on a Mac set to dark mode. Without this, the system's white
    text lands on the pale section colours.
    """
    try:
        window.tk.call("::tk::unsupported::MacWindowStyle", "appearance", window._w, "aqua")
    except tk.TclError:
        pass                    # not a Mac, or an older Tk: colours are set explicitly anyway


def tidy_toolbar(toolbar, colour="#ececec") -> None:
    """Matplotlib's toolbar uses the system's colours; give it fixed light ones."""
    for widget in [toolbar, *toolbar.winfo_children()]:
        for option, value in (("bg", colour), ("fg", INK), ("activebackground", colour), ("highlightbackground", colour)):
            try:
                widget.configure(**{option: value})
            except tk.TclError:
                pass


def open_folder(path) -> None:
    if sys.platform == "win32":
        os.startfile(path)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])


def fmt(v, digits: int = 4) -> str:
    """A value for display: grouped digits below a million, three significant figures above, "missing" for gaps."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "missing"
    if isinstance(v, (int, float, np.floating)):
        return f"{v:,.{digits}g}" if abs(v) < 1e6 else f"{v:.3g}"
    return str(v)


def headline(r) -> str:
    """Two lines summing up a run's score, shown above the results and as the PDF report's title and first line."""
    if r["task"] == "number":
        return (f"Predicts {r['target']} to within {fmt(r['test']['mae'], 3)} on average.\n"
                f"Checked on {r['held_out']:,} rows the models never saw: R² {r['test']['r2']:.3f}, likely between "
                f"{r['test_range'][0]:.2f} and {r['test_range'][1]:.2f}. Guessing the average would be off by "
                f"{fmt(r['baseline']['mae'], 3)}.")
    return (f"Gets {r['target']} right {r['test']['accuracy']:.0%} of the time.\n"
            f"Checked on {r['held_out']:,} rows the models never saw, likely between {r['test_range'][0]:.0%} and "
            f"{r['test_range'][1]:.0%}. Always guessing the commonest group would be right "
            f"{r['baseline']['accuracy']:.0%} of the time.")


def describe_step(t) -> str:
    """One recorded change to the data in plain words, for the history, the details and the report."""
    return {"transform": lambda: f"Added {t['name']}", "date_part": lambda: f"Added {t['name']}",
            "formula": lambda: f"Added {t['name']} = {t['formula']}",
            "filter": lambda: f"Kept rows where {t['formula']} ({t['removed']:,} removed)",
            "hide": lambda: "Left out " + ", ".join(t["columns"]),
            "missing": lambda: "Dropped rows with gaps" if t["how"] == "drop" else "Gaps in inputs count as 0 when modelling",
            "encode": lambda: f"Coded {', '.join(t['codes'])} as numbers ({t['how']})",
            "kind": lambda: f"Read {t['column']} as a {t['kind']}"}[t["op"]]()


class Chart:
    """A matplotlib figure with its toolbar."""

    def __init__(self, master, height=4.0):
        self.figure = Figure(figsize=(6, height), layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.figure, master=master)
        toolbar = NavigationToolbar2Tk(self.canvas, master)
        toolbar.update()
        tidy_toolbar(toolbar)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def draw(self, painter):
        self.figure.clear()
        painter(self.figure)
        self.canvas.draw_idle()


class AutoDNNApp(tk.Tk):
    """The main window. Long tasks run on a worker thread (see `_run`); everything else runs on the Tk main loop."""

    def __init__(self, folder: Path):
        super().__init__()
        light(self)
        # Dark text everywhere, whatever the system's appearance: the sections have light colours.
        for widget in ("Label", "Radiobutton", "Checkbutton", "LabelFrame", "Listbox", "Text", "Entry"):
            self.option_add(f"*{widget}.foreground", INK)
        for widget in ("Listbox", "Text", "Entry"):
            self.option_add(f"*{widget}.background", "white")
        self.option_add("*Listbox.selectBackground", "#b3d7ff")
        self.option_add("*Listbox.selectForeground", INK)
        self.configure(bg=self.TINTS["frame"])
        self.title(TITLE)
        self.geometry("1440x920")
        self.minsize(1200, 760)
        self.store = Store(folder)
        self.project = None
        self.runs = []              # results of trained models, newest first
        self.run = None             # the one being shown
        self.model = None           # its predictor
        self.busy = False
        self.stop = threading.Event()
        self._events = queue.Queue()
        self._run_buttons = []
        self._choices = None

        self._build_menu()
        for column, weight in enumerate((0, 0, 1)):
            self.columnconfigure(column, weight=weight)
        self.rowconfigure(0, weight=1)
        self._build_left()
        self._build_middle()
        self._build_right()
        self._set_enabled()
        latest = self.store.projects()
        if latest:                  # carry on where the last session ended
            self.after(100, lambda: self.open_project(latest[0]["id"]))

    def _window(self):
        """A new window, drawn light like the main one."""
        window = tk.Toplevel(self)
        light(window)
        return window

    @property
    def df(self):
        return self.project.df if self.project else pd.DataFrame()

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _build_menu(self):
        bar = tk.Menu(self)
        self.config(menu=bar)
        sample_menu = tk.Menu(bar, tearoff=0)
        for s in samples():
            sample_menu.add_command(label=s["title"], command=lambda k=s["key"]: self.open_sample(k))
        self.recent_menu = tk.Menu(bar, tearoff=0, postcommand=self._fill_recent)
        file_menu = tk.Menu(bar, tearoff=0)
        bar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="Open Data...", command=self.load_data, accelerator="Cmd+O" if sys.platform == "darwin" else "Ctrl+O")
        file_menu.add_cascade(label="Open Sample", menu=sample_menu)
        file_menu.add_cascade(label="Recent Projects", menu=self.recent_menu)
        file_menu.add_separator()
        file_menu.add_command(label="Export Data...", command=self.export_data)
        file_menu.add_command(label="Show Projects Folder", command=lambda: open_folder(self.store.root))
        file_menu.add_command(label="Delete This Project...", command=self.delete_project)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.destroy)
        self.bind_all("<Command-o>" if sys.platform == "darwin" else "<Control-o>", lambda e: self.load_data())
        for title, items in (
            ("Edit", [("Undo Last Change", self.undo), ("Change History", self.show_history), None,
                      ("New Column...", self.formula_dialog), ("Filter Rows...", self.filter_dialog),
                      ("Change Kind...", self.change_kind), ("Leave Out Selected", self.remove_variables)]),
            ("Tools", [("Data Preview", self.show_preview), ("Summary Statistics", self.show_statistics), None,
                       ("Correlations", self.show_correlations), ("Map of Rows", self.show_map),
                       ("What Predicts What", self.run_scan)]),
            ("Results", [("PDF Report...", self.save_report), ("Predict a File...", self.predict_file),
                         ("Save Model...", self.save_model), ("Delete Model", self.delete_run)]),
            ("Help", [("Guide", lambda: self._text_window("Guide", GUIDE)), ("About", self.show_about)]),
        ):
            menu = tk.Menu(bar, tearoff=0)
            bar.add_cascade(label=title, menu=menu)
            for item in items:
                if item is None:
                    menu.add_separator()
                else:
                    menu.add_command(label=item[0], command=item[1])

    def _fill_recent(self):
        self.recent_menu.delete(0, tk.END)
        found = self.store.projects()[:15]
        if not found:
            self.recent_menu.add_command(label="No projects yet", state="disabled")
        for p in found:
            self.recent_menu.add_command(label=f"{p['title']}  ({p['rows'] or 0:,} rows)",
                                         command=lambda i=p["id"]: self.open_project(i))

    # One light colour per section.
    TINTS = {"data": "#ececec", "study": "#fddcbd", "analysis": "#e6f0f6", "optimize": "#e8f6e8",
             "plot": "#fff9e5", "prepare": "#f3e5f6", "view": "#ffffff", "frame": "#ececec"}

    def _section(self, parent, title, tint, row, column=0, stretch=False):
        colour = self.TINTS[tint]
        box = tk.LabelFrame(parent, text=title, bg=colour, fg=INK, font=("TkDefaultFont", 13, "bold"), padx=10, pady=3,
                            relief="groove", bd=2, labelanchor="nw")
        box.grid(row=row, column=column, sticky="nsew" if stretch else "ew", pady=(0, 2))
        box.columnconfigure(0, weight=1)
        box.columnconfigure(1, weight=1)
        if stretch:
            parent.rowconfigure(row, weight=1)
        # The helpers below read this to give the section's widgets the same background.
        box.tint = colour
        return box

    @staticmethod
    def _label(box, text, row, column=0, span=2, bold=False, muted=False):
        label = tk.Label(box, text=text, bg=box.tint, anchor="w", justify="left",
                         font=("TkDefaultFont", 12, "bold") if bold else None, fg="#505055" if muted else INK)
        label.grid(row=row, column=column, columnspan=span, sticky="ew", pady=(2, 0))
        return label

    def _field(self, box, row, label, widget):
        tint = getattr(box, "tint", None)
        (tk.Label(box, text=label, bg=tint, anchor="w") if tint else ttk.Label(box, text=label)).grid(
            row=row, column=0, sticky="w", pady=2)
        widget.grid(row=row, column=1, sticky="ew", padx=(8, 0), pady=2)
        return widget

    def _choice(self, parent, row, label, variable, values=(), width=16):
        return self._field(parent, row, label, ttk.Combobox(
            parent, textvariable=variable, values=list(values), state="readonly", width=width))

    def _button(self, parent, row, text, command, long_task=True, column=0, span=2):
        button = ttk.Button(parent, text=text, command=command)
        button.grid(row=row, column=column, columnspan=span, sticky="ew", pady=(4, 0))
        # Buttons that start a long task are disabled while one runs (see _set_enabled).
        if long_task:
            self._run_buttons.append(button)
        return button

    def _radios(self, box, row, variable, options, column=0, span=2):
        for i, text in enumerate(options):
            tk.Radiobutton(box, text=text, value=text, variable=variable, bg=box.tint, fg=INK, anchor="w",
                           activebackground=box.tint, highlightthickness=0, pady=0, wraplength=150, justify="left").grid(
                row=row + i, column=column, columnspan=span, sticky="w", padx=(8, 0))

    def _folder(self, box, row, variable, browse_text="..."):
        line = tk.Frame(box, bg=box.tint)
        line.grid(row=row, column=0, columnspan=2, sticky="ew")
        line.columnconfigure(0, weight=1)
        ttk.Entry(line, textvariable=variable).grid(row=0, column=0, sticky="ew")

        def browse():
            folder = filedialog.askdirectory(title="Choose a folder")
            if folder:
                variable.set(folder)
        ttk.Button(line, text=browse_text, command=browse, width=3 if browse_text == "..." else 8).grid(row=0, column=1, padx=(4, 0))

    def _progress(self, box, row):
        bar = ttk.Progressbar(box, maximum=1.0)
        bar.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        status = tk.Label(box, text="Ready", bg=box.tint, fg="#505055", anchor="w")
        status.grid(row=row + 1, column=0, columnspan=2, sticky="w")
        return bar, status

    def _scrolling(self, column):
        """A column that scrolls only when the window is too short to show all of it."""
        holder = tk.Frame(self, bg=self.TINTS["frame"])
        holder.grid(row=0, column=column, sticky="nsew", padx=(8, 0), pady=8)
        holder.rowconfigure(0, weight=1)
        canvas = tk.Canvas(holder, bg=self.TINTS["frame"], highlightthickness=0, bd=0)
        canvas.grid(row=0, column=0, sticky="nsew")
        bar = ttk.Scrollbar(holder, orient="vertical", command=canvas.yview)
        inner = tk.Frame(canvas, bg=self.TINTS["frame"])
        inner.columnconfigure(0, weight=1, minsize=330)
        window = canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.configure(yscrollcommand=bar.set)

        def fit(_=None):
            need = inner.winfo_reqheight()
            canvas.configure(width=inner.winfo_reqwidth(), scrollregion=(0, 0, inner.winfo_reqwidth(), need))
            canvas.itemconfigure(window, width=canvas.winfo_width() or inner.winfo_reqwidth())
            if need > canvas.winfo_height() > 1:
                bar.grid(row=0, column=1, sticky="ns")
            else:
                bar.grid_remove()
                canvas.yview_moveto(0)
        inner.bind("<Configure>", fit)
        canvas.bind("<Configure>", fit)

        # Tk on macOS reports small wheel deltas; Windows reports multiples of 120 per notch.
        def wheel(event):
            if bar.winfo_ismapped():
                canvas.yview_scroll(-1 * (event.delta if sys.platform == "darwin" else event.delta // 120), "units")
        # Wheel events go to the widget under the pointer, so the binding is global, and only while the
        # pointer is over this column.
        inner.bind("<Enter>", lambda e: self.bind_all("<MouseWheel>", wheel))
        inner.bind("<Leave>", lambda e: self.unbind_all("<MouseWheel>"))
        return inner

    def _build_left(self):
        left = self._scrolling(0)
        home = os.path.expanduser("~")

        box = self._section(left, "Data Loading", "data", 0)
        self._button(box, 0, "Load Data", self.load_data)
        self.data_label = self._label(box, "No data loaded", 1, muted=True)
        # The two choices sit side by side so the whole column fits on a laptop screen.
        self.missing_var = tk.StringVar(value=MISSING_OPTIONS[0])
        self._label(box, "Handle Missing Values:", 2, span=1, bold=True)
        self._radios(box, 3, self.missing_var, MISSING_OPTIONS, column=0, span=1)
        self.encoding_var = tk.StringVar(value=ENCODING_OPTIONS[0])
        self._label(box, "Categorical Encoding:", 2, column=1, span=1, bold=True)
        self._radios(box, 3, self.encoding_var, ENCODING_OPTIONS, column=1, span=1)

        box = self._section(left, "Feature Study & Statistics", "study", 1)
        self._label(box, "Save Results To:", 0, bold=True)
        self.study_folder = tk.StringVar(value=os.path.join(home, "autodnn_feature_study"))
        self._folder(box, 1, self.study_folder)
        for i, (text, command) in enumerate((("PCA Analysis", lambda: self.run_study("pca")),
                                             ("Correlation", lambda: self.run_study("correlation")),
                                             ("Q-Q Plots", lambda: self.run_study("qq_plots")),
                                             ("Clustering", lambda: self.run_study("clustering")))):
            self._button(box, 2 + i // 2, text, command, column=i % 2, span=1).grid(padx=(0 if i % 2 == 0 else 4, 0))
        line = tk.Frame(box, bg=box.tint)
        line.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        line.columnconfigure(1, weight=1)
        tk.Label(line, text="Mutual Info Target:", bg=box.tint).grid(row=0, column=0)
        self.mi_target = tk.StringVar()
        self.mi_combo = ttk.Combobox(line, textvariable=self.mi_target, state="readonly", width=12)
        self.mi_combo.grid(row=0, column=1, sticky="ew", padx=4)
        b = ttk.Button(line, text="Run", command=lambda: self.run_study("mutual_information"), width=5)
        b.grid(row=0, column=2)
        self._run_buttons.append(b)

        box = self._section(left, "Auto DNN Analysis", "analysis", 2)
        self._label(box, "Save Results To:", 0, bold=True)
        self.results_folder = tk.StringVar(value=os.path.join(home, "autodnn_results"))
        self._folder(box, 1, self.results_folder, "Browse")
        self.target = tk.StringVar(value=ALL)
        self.target_combo = self._choice(box, 2, "Predict", self.target)
        self.target_combo.bind("<<ComboboxSelected>>", lambda e: self.refresh_choices())
        self._label(box, "Hidden Layers (comma-separated):", 3)
        self.layers = tk.StringVar(value="128,128")
        ttk.Entry(box, textvariable=self.layers).grid(row=4, column=0, columnspan=2, sticky="ew")
        self.folds, self.epochs = tk.StringVar(value="5"), tk.StringVar(value="80")
        tk.Label(box, text="K-Folds:", bg=box.tint).grid(row=5, column=0, sticky="w", pady=(4, 0))
        tk.Label(box, text="Epochs:", bg=box.tint).grid(row=5, column=1, sticky="w", pady=(4, 0), padx=(4, 0))
        ttk.Spinbox(box, from_=2, to=10, textvariable=self.folds, width=6).grid(row=6, column=0, sticky="ew")
        ttk.Spinbox(box, from_=8, to=1000, increment=10, textvariable=self.epochs, width=6).grid(row=6, column=1, sticky="ew", padx=(4, 0))
        self.choice_label = tk.Label(box, text="", bg=box.tint, fg="#505055", wraplength=310, justify="left", anchor="w")
        self.choice_label.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(2, 0))
        self.choice_label.grid_remove()
        self.analysis_bar, self.analysis_status = self._progress(box, 8)
        self._button(box, 10, "▶ Run Auto DNN Analysis", self.run_analysis, column=0, span=1)
        self._button(box, 10, "Settings...", self.settings_dialog, column=1, span=1).grid(padx=(4, 0))

        box = self._section(left, "Optimize DNN Architecture", "optimize", 3)
        self.tune_target = tk.StringVar()
        self._label(box, "Target Variable:", 0, bold=True)
        self.tune_combo = ttk.Combobox(box, textvariable=self.tune_target, state="readonly")
        self.tune_combo.grid(row=1, column=0, columnspan=2, sticky="ew")
        self.trials, self.timeout = tk.StringVar(value="40"), tk.StringVar(value="300")
        tk.Label(box, text="Trials:", bg=box.tint).grid(row=2, column=0, sticky="w", pady=(4, 0))
        tk.Label(box, text="Timeout (s):", bg=box.tint).grid(row=2, column=1, sticky="w", pady=(4, 0), padx=(4, 0))
        ttk.Spinbox(box, from_=5, to=500, increment=5, textvariable=self.trials, width=6).grid(row=3, column=0, sticky="ew")
        ttk.Spinbox(box, from_=30, to=7200, increment=30, textvariable=self.timeout, width=6).grid(row=3, column=1, sticky="ew", padx=(4, 0))
        self.tune_bar, self.tune_status = self._progress(box, 4)
        self._button(box, 6, "▶ Optimize DNN", self.run_optimize, column=0, span=1)
        self.stop_button = ttk.Button(box, text="Stop", command=self.stop.set, state="disabled")
        self.stop_button.grid(row=6, column=1, sticky="ew", pady=(4, 0), padx=(4, 0))
        # _run points these at the bar and status line of whichever section started the task.
        self.progress, self.status = self.analysis_bar, self.analysis_status

        self.off, self.group_columns, self.families = set(), [], None
        self.split, self.task, self.effort = tk.StringVar(value="At random"), tk.StringVar(value="An amount"), "standard"
        self.minutes = tk.StringVar(value="5")

    def _build_middle(self):
        middle = tk.Frame(self, bg=self.TINTS["frame"])
        middle.grid(row=0, column=1, sticky="nsew", padx=(8, 0), pady=8)
        middle.columnconfigure(0, weight=1, minsize=270)

        box = self._section(middle, "Plotting Controls", "plot", 0)
        self.x, self.y, self.z, self.colour = (tk.StringVar() for _ in range(4))
        self.plot_combos = []
        for i, (label, var) in enumerate((("X Variable:", self.x), ("Y Variable:", self.y),
                                          ("Z Variable (optional):", self.z), ("Colour by (optional):", self.colour))):
            self._label(box, label, 2 * i, bold=True)
            combo = ttk.Combobox(box, textvariable=var, state="readonly")
            combo.grid(row=2 * i + 1, column=0, columnspan=2, sticky="ew")
            self.plot_combos.append(combo)
        self.plot_type = tk.StringVar(value="Scatter")
        self._label(box, "Plot Type:", 8, bold=True)
        ttk.Combobox(box, textvariable=self.plot_type, values=PLOT_TYPES, state="readonly").grid(row=9, column=0, columnspan=2, sticky="ew")
        self.overlay = tk.BooleanVar()
        tk.Checkbutton(box, text="Hold On (overlay plots)", variable=self.overlay, bg=box.tint, fg=INK,
                       activebackground=box.tint, highlightthickness=0).grid(
            row=10, column=0, columnspan=2, sticky="w", pady=(4, 0))
        self._button(box, 11, "\U0001F4CA Plot", self.draw_plot, long_task=False, column=0, span=1)
        self._button(box, 11, "\U0001F5D1 Clear", lambda: self.plotter.clear(), long_task=False, column=1, span=1).grid(padx=(4, 0))

        box = self._section(middle, "Preprocessing", "prepare", 1, stretch=True)
        self._label(box, "Select Variables:", 0, bold=True)
        box.rowconfigure(1, weight=1)
        holder = tk.Frame(box, bg=box.tint)
        holder.grid(row=1, column=0, columnspan=2, sticky="nsew")
        self.variables = tk.Listbox(holder, selectmode=tk.EXTENDED, exportselection=False, height=5)
        scroll = ttk.Scrollbar(holder, command=self.variables.yview)
        self.variables.config(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.variables.pack(side="left", fill="both", expand=True)
        self.variables.insert(tk.END, "Load data to see variables")
        self.variables.bind("<Double-1>", lambda e: self.show_column())
        self.transform = tk.StringVar(value="normalize")
        self._label(box, "Transformation:", 2)
        ttk.Combobox(box, textvariable=self.transform, values=list(TRANSFORMS), state="readonly").grid(
            row=3, column=0, columnspan=2, sticky="ew")
        params = tk.LabelFrame(box, text="Parameters", bg=box.tint, fg=INK, padx=6, pady=4, relief="groove", bd=2)
        params.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        params.columnconfigure(1, weight=1)
        params.tint = box.tint
        self.params = {}
        for i, (key, label, default) in enumerate((("factor", "Scale factor:", "1.0"), ("offset", "Shift offset:", "0.0"),
                                                   ("window", "Window size:", "3"), ("cutoff", "Cutoff freq:", "0.1"))):
            self.params[key] = tk.StringVar(value=default)
            self._field(params, i, label, ttk.Entry(params, textvariable=self.params[key], width=8))
        self.as_new = tk.BooleanVar(value=True)
        tk.Checkbutton(box, text="Add as new variable", variable=self.as_new, bg=box.tint, fg=INK,
                       activebackground=box.tint, highlightthickness=0).grid(
            row=5, column=0, columnspan=2, sticky="w", pady=(6, 0))
        self._button(box, 6, "Apply Transform", self.apply_transform)
        for i, (text, command) in enumerate((("New Column...", self.formula_dialog), ("Filter Rows...", self.filter_dialog),
                                             ("Leave Out", self.remove_variables), ("Undo", self.undo))):
            self._button(box, 7 + i // 2, text, command, column=i % 2, span=1).grid(padx=(0 if i % 2 == 0 else 4, 0))

    def _build_right(self):
        right = tk.LabelFrame(self, text="\U0001F4CA Visualization Output", font=("TkDefaultFont", 13, "bold"),
                              padx=4, pady=4, relief="groove", bd=2, bg="white", fg=INK)
        right.grid(row=0, column=2, sticky="nsew", padx=8, pady=8)
        self.tabs = ttk.Notebook(right)
        self.tabs.pack(fill="both", expand=True)

        page = ttk.Frame(self.tabs)
        self.tabs.add(page, text="Plot")
        self.plotter = Plotter(page)
        tidy_toolbar(self.plotter.toolbar)
        self._comparisons = []

        # Results
        page = ttk.Frame(self.tabs, padding=6)
        self.tabs.add(page, text="Results")
        top = ttk.Frame(page)
        top.pack(fill="x")
        ttk.Label(top, text="Model").pack(side="left")
        self.run_var = tk.StringVar()
        self.run_combo = ttk.Combobox(top, textvariable=self.run_var, state="readonly", width=48)
        self.run_combo.pack(side="left", padx=6)
        self.run_combo.bind("<<ComboboxSelected>>", lambda e: self.show_run(self.runs[self.run_combo.current()]))
        for text, command in (("PDF Report...", self.save_report), ("Predict a File...", self.predict_file),
                              ("Save Model...", self.save_model), ("Delete", self.delete_run)):
            ttk.Button(top, text=text, command=command).pack(side="left", padx=(4, 0))
        self.headline = ttk.Label(page, text="Train a model to see how well it predicts.", font=("TkDefaultFont", 15),
                                  wraplength=1000, justify="left")
        self.headline.pack(fill="x", pady=(10, 8))
        self.result_tabs = ttk.Notebook(page)
        self.result_tabs.pack(fill="both", expand=True)
        holder = ttk.Frame(self.result_tabs)
        self.result_tabs.add(holder, text="How close it gets")
        self.fit_view = tk.StringVar(value="Values")
        line = ttk.Frame(holder)
        line.pack(fill="x")
        for v in ("Values", "Errors"):
            ttk.Radiobutton(line, text=v, value=v, variable=self.fit_view, command=self._draw_fit).pack(side="left", padx=4)
        self.fit_chart = Chart(holder)
        holder = ttk.Frame(self.result_tabs)
        self.result_tabs.add(holder, text="What moves it")
        line = ttk.Frame(holder)
        line.pack(fill="x")
        ttk.Label(line, text="Effect on the chance of").pack(side="left")
        self.output = tk.StringVar()
        self.output_combo = ttk.Combobox(line, textvariable=self.output, state="disabled", width=16)
        self.output_combo.pack(side="left", padx=6)
        self.output_combo.bind("<<ComboboxSelected>>", lambda e: self._draw_drivers())
        self.driver_chart = Chart(holder)
        holder = ttk.Frame(self.result_tabs, padding=6)
        self.result_tabs.add(holder, text="Models compared")
        self.board = ttk.Treeview(holder, show="headings", height=9)
        self.board.pack(fill="x")
        ttk.Label(holder, text="Scores are for the rows held back from training. Share is how much each model counts "
                               "in the combined prediction. Computing time adds up every fold.", foreground="#505055").pack(anchor="w", pady=6)
        holder = ttk.Frame(self.result_tabs)
        self.result_tabs.add(holder, text="Details")
        self.details = tk.Text(holder, wrap="word", padx=12, pady=10, relief="flat")
        self.details.pack(fill="both", expand=True)

        # Try it
        page = ttk.Frame(self.tabs, padding=6)
        self.tabs.add(page, text="Try It")
        page.columnconfigure(1, weight=1)
        page.rowconfigure(1, weight=1)
        head = ttk.Frame(page)
        head.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        self.answer = ttk.Label(head, text="Train a model first.", font=("TkDefaultFont", 26))
        self.answer.pack(side="left")
        self.answer_note = ttk.Label(head, text="", foreground="#505055", justify="left")
        self.answer_note.pack(side="left", padx=16)
        seek = ttk.Frame(head)
        seek.pack(side="right")
        ttk.Label(seek, text="Find inputs that make it").pack(side="left")
        self.goal = tk.StringVar(value="Equal to")
        self.goal_combo = ttk.Combobox(seek, textvariable=self.goal, state="readonly", width=10,
                                       values=["Equal to", "Highest", "Lowest"])
        self.goal_combo.pack(side="left", padx=4)
        self.goal_amount = tk.StringVar()
        ttk.Entry(seek, textvariable=self.goal_amount, width=8).pack(side="left")
        ttk.Button(seek, text="Find", command=self.seek).pack(side="left", padx=4)
        ttk.Button(seek, text="Save Case", command=self.save_case).pack(side="left")

        outer = ttk.Frame(page)
        outer.grid(row=1, column=0, sticky="ns")
        canvas = tk.Canvas(outer, width=300, highlightthickness=0)
        bar = ttk.Scrollbar(outer, command=canvas.yview)
        self.inputs_frame = ttk.Frame(canvas)
        self.inputs_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.inputs_frame, anchor="nw")
        canvas.configure(yscrollcommand=bar.set)
        canvas.pack(side="left", fill="y")
        bar.pack(side="right", fill="y")
        charts = ttk.Frame(page)
        charts.grid(row=1, column=1, sticky="nsew", padx=(8, 0))
        ttk.Label(charts, text="Each curve shows what changing that one input would do, with the others held where they "
                               "are. The model describes patterns in the data, which may not be cause and effect.",
                  foreground="#505055", wraplength=900).pack(anchor="w")
        self.curve_chart = Chart(charts, height=5)
        self.cases = ttk.Treeview(page, show="headings", height=4)
        self.cases.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        self.cases.bind("<Double-1>", lambda e: self.load_case())
        self._try_after = None

    # ------------------------------------------------------------------
    # Shared behaviour
    # ------------------------------------------------------------------

    def _has_data(self):
        if self.project is None:
            messagebox.showwarning("No data", "Open a data file or a sample first.")
        return self.project is not None

    def _has_run(self):
        if self.run is None:
            messagebox.showwarning("No model", "Train a model first.")
        return self.run is not None

    def _try(self, title, action):
        """Run a quick action, showing any error. Returns True on success."""
        try:
            action()
            return True
        except Exception as exc:
            if not isinstance(exc, (ValueError, KeyError, FileNotFoundError)):
                traceback.print_exc()
            messagebox.showerror(title, str(exc) or type(exc).__name__)
            return False

    def _set_enabled(self):
        """
        While a task runs, disable the buttons that would start another and enable Stop. Only one worker
        runs at a time, and the data it reads must not change underneath it.
        """
        for button in self._run_buttons:
            button.state(["disabled"] if self.busy else ["!disabled"])
        self.stop_button.state(["!disabled"] if self.busy else ["disabled"])

    def _run(self, title, work, done, bar=None, status=None):
        """
        Run `work(progress, stopped)` in a background thread, then `done(result)`.

        The thread never touches the interface; it posts events that the
        interface picks up. Python may clean up closed windows from whichever
        thread is running, which Tk does not allow, so automatic clean-up is
        off meanwhile and `_poll` does it from the interface thread.
        """
        if self.busy:
            messagebox.showinfo("Busy", "Wait for the current task to finish, or press Stop.")
            return
        self.busy = True
        self.progress, self.status = bar or self.analysis_bar, status or self.analysis_status
        self.stop.clear()
        gc.collect()
        gc.disable()
        self._set_enabled()
        self.status.config(text=f"{title}...")

        def target():
            try:
                result = work(lambda f, text: self._events.put(("progress", f, text)), self.stop.is_set)
                self._events.put(("done", done, result))
            except engine.Cancelled:
                self._events.put(("stopped", title, None))
            except Exception as exc:
                if not isinstance(exc, ValueError):
                    traceback.print_exc()
                self._events.put(("error", title, str(exc) or type(exc).__name__))

        threading.Thread(target=target, daemon=True).start()
        self.after(50, self._poll)

    def _poll(self):
        """
        Handle the worker's events on the interface thread. Progress events update the bar; the first
        other event ends the task. Until then this reschedules itself every 100 ms and collects
        garbage by hand, since automatic collection is off while the worker runs.
        """
        while True:
            try:
                kind, first, second = self._events.get_nowait()
            except queue.Empty:
                gc.collect(1)
                self.after(100, self._poll)
                return
            if kind == "progress":
                self.progress["value"] = first
                self.status.config(text=second)
                continue
            self.busy = False
            gc.enable()
            self._set_enabled()
            self.progress["value"] = 0
            idle = getattr(self, "_idle", "Ready") if self.status is self.analysis_status else "Ready"
            self.status.config(text="Stopped" if kind == "stopped" else idle)
            if kind == "done":
                self._try("Error", lambda: first(second))
            elif kind == "error":
                messagebox.showerror(first, second)
            return

    def _text_window(self, title, content):
        window = self._window()
        window.title(title)
        window.geometry("860x600")
        scroll = ttk.Scrollbar(window)
        scroll.pack(side="right", fill="y")
        text = tk.Text(window, wrap="word", padx=12, pady=10, yscrollcommand=scroll.set)
        text.pack(fill="both", expand=True)
        scroll.config(command=text.yview)
        text.insert("1.0", content)
        text.config(state="disabled")
        return window

    def _dialog(self, title):
        window = self._window()
        window.title(title)
        window.transient(self)
        body = ttk.Frame(window, padding=14)
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        window.bind("<Escape>", lambda e: window.destroy())
        return window, body

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------

    def _opened(self, project):
        self.project = project
        self.runs = self.store.runs(project)
        self.run = self.model = None
        self.off, self.group_columns, self._choices = set(), [], None
        self.plotter.clear()
        self._refresh_variables()
        self._refresh_runs()
        if self.runs:
            self.show_run(self.runs[0])
        else:
            self._clear_results()
        sample = next((s for s in samples() if s["title"] == project.meta["title"]), None)
        if sample and sample["target"] in self.df:
            self.target.set(sample["target"])
            self.refresh_choices()

    def load_data(self):
        if self.busy:
            return
        path = filedialog.askopenfilename(title="Load data", filetypes=[
            ("Data files", "*.csv *.txt *.tsv *.xls *.xlsx *.parquet"), ("All files", "*.*")])
        if not path:
            return
        self.status.config(text=f"Reading {os.path.basename(path)}...")
        # The file is read on this thread, so draw the message before it blocks.
        self.update_idletasks()

        def action():
            project = self.store.create(Path(path))
            # The choices made under Data Loading become the first, undoable changes.
            missing = MISSING_OPTIONS.index(self.missing_var.get())
            encoding = ENCODING_OPTIONS.index(self.encoding_var.get())
            if missing:
                project.add_step({"op": "missing", "how": ("drop", "zero")[missing - 1]})
            if encoding and any(k == "category" for k in project.kinds.values()):
                project.add_step({"op": "encode", "how": ("label", "ordinal")[encoding - 1]})
            self._opened(project)
        self._try("Could not load the file", action)
        self.status.config(text="Ready")

    def open_sample(self, key):
        if not self.busy:
            self._try("Could not open the sample", lambda: self._opened(self.store.sample(key)))

    def open_project(self, pid):
        if not self.busy:
            self._try("Could not open the project", lambda: self._opened(self.store.open(pid)))

    def delete_project(self):
        if self._has_data() and not self.busy and messagebox.askyesno(
                "Delete project", f"Delete {self.project.meta['title']} and its trained models?\n"
                                  "Your original file is not affected."):
            self.store.delete(self.project)
            self.project = self.run = self.model = None
            self.runs = []
            self.variables.delete(0, tk.END)
            self.data_label.config(text="No data loaded", foreground="#505055")
            self.plotter.clear()
            self._refresh_runs()
            self._clear_results()

    def export_data(self):
        if not self._has_data():
            return
        path = filedialog.asksaveasfilename(title="Export data", defaultextension=".csv",
                                            filetypes=[("CSV", "*.csv"), ("Excel", "*.xlsx")])
        data = self.df[self.project.visible]
        if path and self._try("Export failed", lambda: data.to_excel(path, index=False) if path.endswith(".xlsx")
                              else data.to_csv(path, index=False)):
            messagebox.showinfo("Exported", path)

    def _refresh_variables(self):
        p = self.project
        columns = p.visible
        self.variables.delete(0, tk.END)
        self.variables.insert(tk.END, *columns)
        for combo, blank in zip(self.plot_combos, (False, False, True, True)):
            combo["values"] = ([""] if blank else []) + columns
        for i, var in enumerate((self.x, self.y)):
            if var.get() not in columns:
                var.set(columns[min(i, len(columns) - 1)])
        for var in (self.z, self.colour):
            if var.get() not in columns:
                var.set("")
        targets = [i["name"] for i in p.profile() if not i["hidden"] and i["kind"] in ("number", "category")
                   and i["distinct"] > 1 and not i.get("row_number")]
        self.target_combo["values"] = [ALL] + targets
        self.tune_combo["values"] = targets
        self.mi_combo["values"] = [i["name"] for i in p.profile() if not i["hidden"] and i["kind"] == "number"]
        for var, options in ((self.tune_target, targets), (self.mi_target, self.mi_combo["values"])):
            if var.get() not in options and options:
                var.set(options[-1])
        if self.target.get() not in targets:
            self.target.set(ALL)
        notes = sum(1 for i in p.profile() if i["missing"])
        self.data_label.config(text=f"{p.meta['title']}: {len(p.df):,} rows, {len(columns)} variables"
                                    + (f", {len(p.steps)} changes" if p.steps else "")
                                    + (f"\n{notes} columns still have gaps (filled inside each model)" if notes else ""),
                               fg="black")
        self._choices = None
        self.refresh_choices()

    def _selected(self):
        chosen = [self.variables.get(i) for i in self.variables.curselection()]
        if not chosen or self.project is None:
            messagebox.showwarning("Nothing selected", "Select one or more variables in the list.")
            return []
        return chosen

    def _change(self, step, title="Could not make that change"):
        if self.busy:
            messagebox.showinfo("Busy", "Wait for the current task to finish, or press Stop, before changing the data.")
            return False
        if self._try(title, lambda: self.project.add_step(step)):
            self._refresh_variables()
            return True
        return False

    def apply_transform(self):
        chosen = self._selected()
        if not chosen:
            return
        how = self.transform.get()
        key = {"scale": "factor", "shift": "offset", "moving_average": "window", "lag": "window",
               "lowpass": "cutoff", "highpass": "cutoff"}.get(how)
        amount = None
        if key:
            try:
                amount = float(self.params[key].get())
            except ValueError:
                messagebox.showwarning("Parameters", f"The {key} must be a number.")
                return
        for column in chosen:
            if not self._change({"op": "transform", "column": column, "how": how, "amount": amount}):
                return
            if not self.as_new.get():           # replace: keep the new column, leave the original out
                self._change({"op": "hide", "columns": [column]})

    def remove_variables(self):
        if self._has_data():
            chosen = self._selected()
            if chosen:
                self._change({"op": "hide", "columns": chosen})

    def undo(self):
        if self._has_data() and not self.busy:
            if not self.project.steps:
                messagebox.showinfo("Undo", "There are no changes to undo.")
                return
            last = describe_step(self.project.steps[-1])
            self.project.undo()
            self._refresh_variables()
            self.status.config(text=f"Undone: {last}")

    def show_history(self):
        if self._has_data():
            steps = self.project.steps
            self._text_window("Change History", "\n".join(f"{i + 1}. {describe_step(t)}" for i, t in enumerate(steps))
                              or "No changes since the file was opened.")

    def change_kind(self):
        if not self._has_data() or self.busy:
            return
        chosen = self._selected()
        if not chosen:
            return
        window, body = self._dialog("Change kind")
        kind = tk.StringVar(value=self.project.kinds[chosen[0]])
        self._choice(body, 0, f"Read {chosen[0]} as", kind, tables.KINDS)
        date_part = tk.StringVar()
        if self.project.kinds[chosen[0]] == "date":
            self._choice(body, 1, "Or add a column of its", date_part, list(DATE_PARTS.values()))

        def apply():
            if date_part.get():
                part = next(k for k, v in DATE_PARTS.items() if v == date_part.get())
                ok = self._change({"op": "date_part", "column": chosen[0], "part": part})
            else:
                ok = self._change({"op": "kind", "column": chosen[0], "kind": kind.get()})
            if ok:
                window.destroy()
        ttk.Button(body, text="Apply", command=apply).grid(row=2, column=1, sticky="e", pady=(10, 0))

    def _formula_window(self, filter_rows):
        if not self._has_data() or self.busy:
            return
        window, body = self._dialog("Filter rows" if filter_rows else "New column")
        name, text = tk.StringVar(), tk.StringVar()
        if not filter_rows:
            self._field(body, 0, "Name", ttk.Entry(body, textvariable=name, width=40))
        entry = self._field(body, 1, "Keep rows where" if filter_rows else "Formula", ttk.Entry(body, textvariable=text, width=40))
        names = tk.Listbox(body, height=7)
        names.insert(tk.END, *self.project.visible)
        names.grid(row=2, column=1, sticky="ew", pady=4)
        names.bind("<Double-1>", lambda e: entry.insert(tk.INSERT, (lambda n: n if n.isidentifier() else f"[{n}]")(
            names.get(names.curselection()[0]))))
        ttk.Label(body, text="Double-click a column to insert it. Use + - * / ^ with log, log10, exp, sqrt, abs, sin, cos,\n"
                             "tan, round, min, max and where(test, a, b). Combine tests with and, or.",
                  foreground="#505055").grid(row=3, column=0, columnspan=2, sticky="w")

        def apply():
            step = ({"op": "filter", "formula": text.get()} if filter_rows else
                    {"op": "formula", "name": name.get(), "formula": text.get()})
            if self._change(step):
                window.destroy()
        ttk.Button(body, text="Keep These Rows" if filter_rows else "Add Column", command=apply).grid(
            row=4, column=1, sticky="e", pady=(10, 0))
        entry.focus_set()

    def formula_dialog(self):
        self._formula_window(False)

    def filter_dialog(self):
        self._formula_window(True)

    def show_column(self):
        selection = self.variables.curselection()
        if not selection or self.project is None:
            return
        name = self.variables.get(selection[0])
        info = next(i for i in self.project.profile() if i["name"] == name)
        lines = [f"{name}: {info['kind']}", f"Missing: {info['missing']:,}", f"Different values: {info['distinct']:,}"]
        if "mean" in info:
            lines += [f"Range: {fmt(info['min'])} to {fmt(info['max'])}", f"Average: {fmt(info['mean'])}",
                      f"Middle value: {fmt(info['median'])}", f"Middle half: {fmt(info['q1'])} to {fmt(info['q3'])}",
                      f"Spread (std): {fmt(info['std'])}"]
        if info.get("levels"):
            lines += ["", "Commonest values:"] + [f"  {k}: {n:,}" for k, n in info["levels"]]
        related = explore.column_detail(self.project, name).get("related") if info["kind"] == "number" else None
        if related:
            lines += ["", "Most related columns (0 to 1, counting curves):"]
            lines += [f"  {r['name']}: {r['strength']:.2f}" for r in related]
        self._text_window(f"About {name}", "\n".join(lines))
        if info["kind"] in ("number", "category"):
            self.x.set(name)
            self.plot_type.set("Histogram")
            self.draw_plot()

    # ------------------------------------------------------------------
    # Explore
    # ------------------------------------------------------------------

    def _plot_frame(self):
        """The rows to plot: a fixed sample of 5,000 for larger tables, kept in their original order."""
        df = self.df
        return df.sample(min(5000, len(df)), random_state=0).sort_index() if len(df) > 5000 else df

    def draw_plot(self):
        if not self._has_data():
            return
        self.tabs.select(0)
        self.plotter.colour = self.colour.get() or None
        args = (self._plot_frame(), self.x.get(), self.y.get(), self.z.get(), self.plot_type.get())
        if self._try("Plot failed", lambda: self.plotter.plot(*args, overlay=self.overlay.get())):
            self._comparisons = [(w, p) for w, p in self._comparisons if w.winfo_exists()]
            for _, plotter in self._comparisons:
                plotter.plot(*args)

    def show_comparison(self):
        if not self.plotter.last:
            messagebox.showwarning("No plot", "Draw a plot first.")
            return
        window = self._window()
        window.title("Side-by-Side Plots")
        window.geometry("1200x620")
        plotters = []
        for title in ("Saved plot", "Next plot you draw"):
            frame = ttk.LabelFrame(window, text=title, padding=4)
            frame.pack(side="left", fill="both", expand=True, padx=6, pady=6)
            plotters.append(Plotter(frame))
            tidy_toolbar(plotters[-1].toolbar)
        plotters[0].plot(self._plot_frame(), *self.plotter.last)
        self._comparisons.append((window, plotters[1]))

    def show_correlations(self):
        if self._has_data():
            self.tabs.select(0)
            self._try("Correlations", lambda: self.plotter.draw(lambda f: figures.correlations(
                f, self.project.cached("relations", lambda: explore.relations(self.project)))))

    def show_map(self):
        if not self._has_data():
            return
        self.tabs.select(0)

        def paint(fig):
            d = self.project.cached("map", lambda: explore.row_map(self.project))
            name = self.colour.get() or self.target.get()
            colour = None
            if name in self.df and pd.api.types.is_numeric_dtype(self.df[name]):
                colour = self.df[name].to_numpy()[d["rows"]]
            figures.row_map(fig, d, colour, name)
        self._try("Map of rows", lambda: self.plotter.draw(paint))

    def run_study(self, name):
        """Saves a statistics figure to the folder shown, then shows it here."""
        if not self._has_data():
            return
        from . import statistics
        study, folder = getattr(statistics, name), self.study_folder.get()
        data = self.df[[c for c in self.project.visible if self.project.kinds[c] != "text"]]
        extra = (self.mi_target.get(),) if name == "mutual_information" else ()
        image = {"pca": "pca_analysis.png", "correlation": "correlation_matrix.png", "qq_plots": "qq_plots.png",
                 "clustering": "feature_clustering.png"}.get(name)
        if extra:
            if not extra[0]:
                return
            from .statistics import safe_name
            image = f"mutual_info_{safe_name(extra[0])}.png"

        def done(text):
            path = Path(folder) / image
            if path.exists():
                import matplotlib.image as mpimg
                picture = mpimg.imread(path)

                def paint(fig):
                    ax = fig.add_subplot()
                    ax.imshow(picture)
                    ax.axis("off")
                self.tabs.select(0)
                self.plotter.draw(paint)
            messagebox.showinfo(name.replace("_", " ").title(), f"{text}\n\nSaved to {folder}")
        self._run(name.replace("_", " ").capitalize(), lambda progress, stopped: study(data, folder, *extra), done)

    def run_scan(self):
        if not self._has_data():
            return
        project = self.project

        def done(d):
            if self.project is project:
                self.tabs.select(0)
                self.plotter.draw(lambda f: figures.scan(f, d))
        self._run("Predicting every column", lambda progress, stopped: project.cached(
            "scan", lambda: engine.scan(project, progress, stopped)), done)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def refresh_choices(self):
        """Work out what may predict the chosen target, and show any leaks or repeated cases under the analysis."""
        if not self.project:
            return
        target = self.target.get()
        if target == ALL:
            self._choices = None
            self._note("")
            return
        try:
            c = self.project.cached(("candidates", target), lambda: engine.candidates(self.project, target))
        except ValueError as exc:
            self._note(str(exc))
            return
        if self._choices is None or self._choices["target"] != target:
            self.off = set()
            self.task.set("A category" if c["task"] == "class" else "An amount")
        self._choices = c
        text = []
        if c["leaks"]:
            text.append("Withheld as leaks: " + ", ".join(c["leaks"]))
        if c["repeats"] and SPLITS[self.split.get()] == "random":
            r = c["repeats"]
            text.append(f"Repeated cases ({r['column']} varies) will be kept together")
        self._note("\n".join(text))
        threading.Thread(target=engine.warm_up, daemon=True).start()       # training is likely next

    def _note(self, text):
        """Anything worth knowing about the next analysis shows where "Ready" does, taking no extra room."""
        self._idle = text or "Ready"
        if not self.busy:
            self.analysis_status.config(text=self._idle, wraplength=310, justify="left")

    def _split_changed(self):
        how = SPLITS[self.split.get()]
        c = self._choices
        if how == "group" and not self.group_columns and c and c["repeats"]:
            self.group_columns = c["repeats"]["together"]
        elif how == "time" and (not c or not c["dates"]):
            messagebox.showwarning("No dates", "This needs a date column. Use Change Kind... if one was read as text.")
            self.split.set("At random")
        self.refresh_choices()

    def choose_columns(self):
        if not self._has_data():
            return
        if not self._choices:
            messagebox.showinfo("Columns", "Choose one variable to predict first, instead of All variables.")
            return
        c = self._choices
        window, body = self._dialog(f"Columns used to predict {c['target']}")
        ttk.Label(body, text="Use to predict", font=("TkDefaultFont", 12, "bold")).grid(row=0, column=0, sticky="w")
        used = {}
        for i, name in enumerate(c["predictors"]):
            used[name] = tk.BooleanVar(value=name not in self.off)
            ttk.Checkbutton(body, text=name, variable=used[name]).grid(row=i + 1, column=0, sticky="w")
        together = {}
        if SPLITS[self.split.get()] == "group":
            ttk.Label(body, text="Rows matching in all of these stay together", font=("TkDefaultFont", 12, "bold")).grid(
                row=0, column=1, sticky="w", padx=(24, 0))
            for i, name in enumerate(c["predictors"]):
                together[name] = tk.BooleanVar(value=name in self.group_columns)
                ttk.Checkbutton(body, text=name, variable=together[name]).grid(row=i + 1, column=1, sticky="w", padx=(24, 0))
        row = len(c["predictors"]) + 1
        withheld = {**c["leaks"], **c["unusable"]}
        if withheld:
            ttk.Label(body, text="Withheld", font=("TkDefaultFont", 12, "bold")).grid(row=row, column=0, sticky="w", pady=(12, 0))
            ttk.Label(body, text="\n".join(f"{n}: {why}" for n, why in withheld.items()), foreground="#505055",
                      justify="left").grid(row=row + 1, column=0, columnspan=2, sticky="w")

        def apply():
            self.off = {n for n, v in used.items() if not v.get()}
            if together:
                self.group_columns = [n for n, v in together.items() if v.get()]
            window.destroy()
            self.refresh_choices()
        ttk.Button(body, text="OK", command=apply).grid(row=row + 2, column=1, sticky="e", pady=(12, 0))

    def settings_dialog(self):
        if not self._has_data():
            return
        window, body = self._dialog("Analysis settings")
        row = 0
        if self._choices:
            info = next(i for i in self.project.profile() if i["name"] == self._choices["target"])
            if info["kind"] == "number" and info["distinct"] <= 12:
                self._choice(body, row, "Treat the target as", self.task, TASKS)
                row += 1
        split = self._choice(body, row, "Test rows", self.split, SPLITS, width=34)
        split.bind("<<ComboboxSelected>>", lambda e: self._split_changed())
        ttk.Button(body, text="Columns used...", command=self.choose_columns).grid(row=row + 1, column=1, sticky="w", pady=4)
        row += 2
        effort = self.effort if self.effort in ("quick", "standard") else "standard"
        chosen = self.families or (["net", "boost", "linear"] if effort == "quick" else list(FAMILIES))
        ttk.Label(body, text="Models to try", font=("TkDefaultFont", 12, "bold")).grid(row=row, column=0, sticky="w", pady=(8, 0))
        use = {}
        for i, (key, name) in enumerate(FAMILIES.items()):
            use[key] = tk.BooleanVar(value=key in chosen)
            ttk.Checkbutton(body, text=name, variable=use[key]).grid(row=row + 1 + i, column=0, columnspan=2, sticky="w")
        ttk.Label(body, text="The deep network takes its width and number of layers from Hidden Layers.",
                  foreground="#505055").grid(row=row + 7, column=0, columnspan=2, sticky="w", pady=(8, 0))

        def apply():
            picked = [k for k, v in use.items() if v.get()]
            if not picked:
                messagebox.showwarning("Models", "Choose at least one kind of model.", parent=window)
                return
            self.families = picked
            window.destroy()
            self.refresh_choices()
        ttk.Button(body, text="OK", command=apply).grid(row=row + 8, column=1, sticky="e", pady=(12, 0))

    def _spec(self, target, choices, effort):
        """The training settings for one target, read from the controls. Raises ValueError for bad entries."""
        try:
            layers = [int(v) for v in self.layers.get().replace(" ", "").split(",") if v]
            folds = int(float(self.folds.get()))
            epochs = int(float(self.epochs.get()))
        except ValueError:
            raise ValueError("Hidden layers must be whole numbers separated by commas, such as 128,128; "
                             "folds and epochs must be whole numbers.") from None
        if not layers or min(layers) < 1:
            raise ValueError("Hidden layers must be whole numbers separated by commas, such as 128,128.")
        how = SPLITS[self.split.get()] if choices else "random"
        spec = {"target": target, "effort": effort, "split": how,
                "folds": max(2, min(10, folds)), "net": {"width": max(layers), "depth": len(layers),
                                                         "epochs": max(8, min(2000, epochs))}}
        if choices:
            spec.update(task=TASKS[self.task.get()], predictors=[n for n in choices["predictors"] if n not in self.off],
                        split_columns=self.group_columns if how == "group" else choices["dates"][:1] if how == "time" else [])
            if how == "group" and not spec["split_columns"]:
                raise ValueError("Choose the columns that identify a group under Settings... > Columns used.")
        if self.families:
            spec["families"] = self.families
        return spec

    def run_analysis(self):
        """Model one variable, or every measured variable from the others."""
        if not self._has_data():
            return
        project, folder = self.project, Path(self.results_folder.get())
        if self.target.get() == ALL:
            # Columns made from other columns are not predicted in their own right.
            targets = [n for n in self.target_combo["values"][1:] if not project.provenance.ancestors(n)]
            choices = None
        else:
            targets, choices = [self.target.get()], self._choices
        specs = []
        if not self._try("Check the settings", lambda: specs.extend(self._spec(t, choices, "standard") for t in targets)):
            return

        def work(progress, stopped):
            done = []
            for i, spec in enumerate(specs):
                def part(f, text, i=i, t=spec["target"]):
                    progress((i + f) / len(specs), f"{t} ({i + 1} of {len(specs)}): {text}")
                try:
                    result, predictor = engine.train(project, spec, part, stopped)
                except ValueError as exc:       # one unusable column should not stop the rest
                    done.append({"target": spec["target"], "skipped": str(exc)})
                    continue
                r = self.store.save_run(project, result, predictor)
                part(0.99, "saving figures")
                export_run(r, project, folder)
                done.append(r)
            write_summary([r for r in done if "skipped" not in r], folder)
            return project, done
        self._run("Analyzing", work, self._analysed, self.analysis_bar, self.analysis_status)

    def _analysed(self, answer):
        owner, done = answer
        # Another project may have been opened while this one trained; its runs are saved but not shown.
        if owner is not self.project:
            return
        trained = [r for r in done if "skipped" not in r]
        self.runs[:0] = list(reversed(trained))
        self._refresh_runs()
        if trained:
            self.show_run(trained[-1])
            self.tabs.select(1)
        if len(done) > 1 or any("skipped" in r for r in done):
            lines = [f"{'Variable':28s}{'Score':>12s}   Most important"]
            for r in done:
                if "skipped" in r:
                    lines.append(f"{r['target'][:27]:28s}{'skipped':>12s}   {r['skipped']}")
                    continue
                score = f"R² {r['test']['r2']:.3f}" if r["task"] == "number" else f"{r['test']['accuracy']:.0%} right"
                lines.append(f"{r['target'][:27]:28s}{score:>12s}   " + ", ".join(d["name"] for d in r["importance"][:3]))
            window = self._text_window("Analysis Results", "\n".join(lines) + "\n\nScores are on rows the models never saw. "
                                       "Pick any model under Results to see it in full.")
            ttk.Button(window, text="Open Results Folder", command=lambda: open_folder(self.results_folder.get())).pack(
                side="bottom", pady=8, before=window.winfo_children()[0])

    def run_optimize(self):
        """Search for better settings (Optuna) for one target, then train with them."""
        if not self._has_data():
            return
        target = self.tune_target.get()
        if not target:
            return
        try:
            choices = self.project.cached(("candidates", target), lambda: engine.candidates(self.project, target))
            spec = self._spec(target, choices if target == self.target.get() else None, "thorough")
            spec.update(trials=max(5, int(float(self.trials.get()))), minutes=max(0.5, float(self.timeout.get()) / 60))
            spec["net"].pop("width", None), spec["net"].pop("depth", None)      # the search chooses these
        except ValueError as exc:
            messagebox.showerror("Check the settings", str(exc))
            return
        project, folder = self.project, Path(self.results_folder.get())

        def work(progress, stopped):
            result, predictor = engine.train(project, spec, progress, stopped)
            r = self.store.save_run(project, result, predictor)
            export_run(r, project, folder)
            return project, [r]

        def done(answer):
            self._analysed(answer)
            r = answer[1][0]
            if r.get("params"):
                found = r["params"].get("net", {})
                if found.get("width"):
                    self.layers.set(",".join([str(found["width"])] * int(found.get("depth", 2))))
                self.tune_status.config(text=f"Best network: {found.get('depth', '?')} layers of {found.get('width', '?')}")
        self._run(f"Optimizing {target}", work, done, self.tune_bar, self.tune_status)

    def run_training(self):
        self.run_analysis()

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------

    def _refresh_runs(self):
        names = []
        for r in self.runs:
            score = f"R² {r['test']['r2']:.3f}" if r["task"] == "number" else f"{r['test']['accuracy']:.0%} right"
            extra = {"group": ", groups kept together", "time": ", tested on later rows"}.get(r["split"], "")
            names.append(f"{r['target']}  ({score}, {r['created'][5:16].replace('T', ' ')}{extra})")
        self.run_combo["values"] = names
        if not names:
            self.run_var.set("")

    def _clear_results(self):
        self.headline.config(text="Train a model to see how well it predicts.")
        for chart in (self.fit_chart, self.driver_chart, self.curve_chart):
            chart.draw(lambda f: None)
        self.board.delete(*self.board.get_children())
        self.details.delete("1.0", tk.END)
        for child in self.inputs_frame.winfo_children():
            child.destroy()
        self.answer.config(text="Train a model first.")
        self.answer_note.config(text="")
        self.cases.delete(*self.cases.get_children())

    def show_run(self, r):
        self.run = r
        try:
            self.model = self.store.model(self.project, r["id"])
        except Exception as exc:
            self.model = None
            messagebox.showerror("Model", f"This model could not be loaded: {exc}")
        self.run_combo.current(self.runs.index(r))
        self.headline.config(text=headline(r))
        self._draw_fit()
        if r["task"] == "class":
            self.output_combo.config(values=r["classes"], state="readonly")
            self.output.set(r["classes"][min(1, len(r["classes"]) - 1)] if len(r["classes"]) == 2 else r["classes"][0])
        else:
            self.output_combo.config(values=[], state="disabled")
            self.output.set("")
        self._draw_drivers()
        self._fill_board(r)
        self._fill_details(r)
        self._build_inputs()

    def _draw_fit(self):
        r = self.run
        if r is None:
            return
        if r["task"] == "class":
            self.fit_chart.draw(lambda f: figures.confusion(f.add_subplot(), r))
        else:
            self.fit_chart.draw(lambda f: (figures.fit if self.fit_view.get() == "Values" else figures.errors)(f.add_subplot(), r))

    def _output_index(self):
        r = self.run
        return r["classes"].index(self.output.get()) if r and r["task"] == "class" and self.output.get() in r["classes"] else 0

    def _draw_drivers(self):
        r = self.run
        if r is None:
            return

        def paint(f):
            left, right = f.subplots(1, 2, width_ratios=[1, 1.5])
            figures.importance(left, r)
            figures.swarm(right, r, self._output_index())
        self.driver_chart.draw(paint)

    def _fill_board(self, r):
        number = r["task"] == "number"
        cols = [("r2", "R²"), ("mae", "Typical error")] if number else [("accuracy", "Accuracy"), ("f1", "F1")]
        heads = ["Model", "Share"] + [t for _, t in cols] + [f"{cols[0][1]} in cross-validation", "Computing time"]
        self.board.config(columns=heads)
        for h in heads:
            self.board.heading(h, text=h)
            self.board.column(h, width=170 if h == "Model" else 130, anchor="w" if h == "Model" else "e")
        self.board.delete(*self.board.get_children())

        def row(name, share, m, cv, seconds):
            values = [f"{m[k]:.3f}" if k != "mae" else fmt(m[k], 3) for k, _ in cols]
            self.board.insert("", "end", values=[name, share, *values, f"{cv[cols[0][0]]:.3f}" if cv else "", seconds])
        row("Combined", "", r["test"], r["cv"], "")
        for b in r["board"]:
            row(b["name"], f"{b['weight']:.0%}" if b["weight"] else "not used", b["test"], b["cv"], f"{b['seconds']:.1f} s")
        row("Always the average" if number else "Always the commonest", "", r["baseline"], None, "")

    def _fill_details(self, r):
        how = {"random": "at random, with identical rows kept together",
               "group": "keeping rows that match in " + ", ".join(r["split_columns"]) + " together",
               "time": f"by {', '.join(r['split_columns'])}, testing on the latest rows"}[r["split"]]
        lines = [headline(r), "",
                 f"{r['rows']:,} rows were used. {r['held_out']:,} were set aside {how}. The models were trained on the "
                 f"rest with {r['folds']} folds. Training took {r['seconds']:.1f} s.", ""]
        if r["task"] == "number":
            lines.append(f"The 90% range held {r['coverage']:.0%} of the rows set aside.")
        lines += [f"Predictors: {', '.join(r['predictors'])}", f"You supply: {', '.join(r['inputs'])}"]
        withheld = {**r["leaks"], **r["unusable"]}
        if withheld:
            lines += ["", "Withheld"] + [f"  {n}: {why}" for n, why in withheld.items()]
        if r["notes"]:
            lines += ["", "Notes"] + [f"  {n}" for n in r["notes"]]
        if r["steps"]:
            lines += ["", "Changes made to the data"] + [f"  {describe_step(t)}" for t in r["steps"]]
        if r.get("params"):
            lines += ["", "Settings found or chosen"] + [f"  {FAMILIES[f]}: {p}" for f, p in r["params"].items()]
        lines += ["", f"Data file SHA-256 {r['data_sha256']}. Seed {r['seed']}.",
                  ", ".join(f"{k} {v}" for k, v in r["environment"].items())]
        self.details.config(state="normal")
        self.details.delete("1.0", tk.END)
        self.details.insert("1.0", "\n".join(lines))
        self.details.config(state="disabled")

    def delete_run(self):
        if self._has_run() and not self.busy and messagebox.askyesno("Delete model", f"Delete this model of {self.run['target']}?"):
            self.store.delete_run(self.project, self.run["id"])
            self.runs.remove(self.run)
            self.run = self.model = None
            self._refresh_runs()
            if self.runs:
                self.show_run(self.runs[0])
            else:
                self._clear_results()

    def save_model(self):
        if not self._has_run():
            return
        path = filedialog.asksaveasfilename(title="Save model", defaultextension=".joblib",
                                            initialfile=f"{self.run['target']} model.joblib")
        if path:
            import shutil
            self._try("Save failed", lambda: shutil.copyfile(self.store.model_path(self.project, self.run["id"]), path))
            messagebox.showinfo("Model saved", f"{path}\n\nIn Python, with this application's folder on the path:\n"
                                               "  import joblib, pandas as pd\n  model = joblib.load(path)\n"
                                               "  model.predict(pd.read_csv('new data.csv'))\n\n"
                                               "Only open model files you trust: they can run code.")

    def save_report(self):
        if not self._has_run():
            return
        path = filedialog.asksaveasfilename(title="Save PDF report", defaultextension=".pdf",
                                            initialfile=f"{self.run['target']} report.pdf")
        if path and self._try("Report failed", lambda: build_pdf(self.run, self.project, path)):
            if messagebox.askyesno("Report saved", f"{path}\n\nOpen it now?"):
                open_folder(path)

    def predict_file(self):
        if not self._has_run() or self.model is None:
            return
        source = filedialog.askopenfilename(title="Predict a file", filetypes=[
            ("Data files", "*.csv *.txt *.tsv *.xls *.xlsx *.parquet"), ("All files", "*.*")])
        if not source:
            return
        target = filedialog.asksaveasfilename(title="Save predictions", defaultextension=".csv",
                                              initialfile=f"{Path(source).stem} predictions.csv")
        found = []
        if target and self._try("Prediction failed", lambda: found.append(score_file(self.model, source))):
            table, unreadable = found[0]
            if self._try("Could not save", lambda: table.to_csv(target, index=False)):
                extra = (f"\n\n{unreadable:,} values in number columns could not be read as numbers and "
                         "were treated as gaps.") if unreadable else ""
                messagebox.showinfo("Predictions saved", target + extra)

    # ------------------------------------------------------------------
    # Try it
    # ------------------------------------------------------------------

    def _build_inputs(self):
        for child in self.inputs_frame.winfo_children():
            child.destroy()
        self.cases.delete(*self.cases.get_children())
        if self.model is None:
            return
        r, m = self.run, self.model
        order = {d["name"]: i for i, d in enumerate(r["importance"])}
        self.controls = sorted(whatif.controls_cached(m), key=lambda c: order.get(c["name"], 99))
        self.values = {c["name"]: c["start"] for c in self.controls}
        self.held = {}
        self.input_widgets = {}
        for i, c in enumerate(self.controls):
            frame = ttk.LabelFrame(self.inputs_frame, text=c["name"], padding=6)
            frame.grid(row=i, column=0, sticky="ew", pady=3, padx=(0, 6))
            frame.columnconfigure(0, weight=1)
            var = tk.StringVar(value=fmt(c["start"], 6).replace(",", "") if c["kind"] == "number" else c["start"])
            if c["kind"] == "number":
                scale = ttk.Scale(frame, from_=c["min"], to=c["max"], value=c["start"], length=170,
                                  command=lambda v, n=c["name"], s=var, cc=c: self._slid(n, float(v), s, cc))
                scale.grid(row=0, column=0, sticky="ew")
                entry = ttk.Entry(frame, textvariable=var, width=9)
                entry.grid(row=0, column=1, padx=(6, 0))
                entry.bind("<Return>", lambda e, n=c["name"], s=var, sc=scale: self._typed(n, s, sc))
                entry.bind("<FocusOut>", lambda e, n=c["name"], s=var, sc=scale: self._typed(n, s, sc))
                self.input_widgets[c["name"]] = (var, scale)
            else:
                values = c.get("levels") or []
                combo = ttk.Combobox(frame, textvariable=var, values=values, state="readonly" if values else "normal", width=20)
                combo.grid(row=0, column=0, columnspan=2, sticky="ew")
                combo.bind("<<ComboboxSelected>>", lambda e, n=c["name"], s=var: self._set_value(n, s.get()))
                combo.bind("<Return>", lambda e, n=c["name"], s=var: self._set_value(n, s.get()))
                self.input_widgets[c["name"]] = (var, None)
            self.held[c["name"]] = tk.BooleanVar()
            ttk.Checkbutton(frame, text="Hold when searching", variable=self.held[c["name"]]).grid(row=1, column=0, sticky="w")
        number = r["task"] == "number"
        self.goal_combo["values"] = ["Equal to", "Highest", "Lowest"] if number else ["Likeliest", "Least likely"]
        self.goal.set("Equal to" if number else "Likeliest")
        if number:
            self.goal_amount.set(fmt(r["band"][-1][0], 3).replace(",", ""))
        heads = [r["target"]] + [c["name"] for c in self.controls]
        self.cases.config(columns=heads)
        for h in heads:
            self.cases.heading(h, text=h)
            self.cases.column(h, width=110, anchor="e")
        self.update_profile()

    def _slid(self, name, value, var, c):
        if c.get("levels"):
            value = min(c["levels"], key=lambda level: abs(level - value))
        elif c["whole"]:
            value = round(value)
        var.set(fmt(value, 6).replace(",", ""))
        self.values[name] = value
        self._schedule()

    def _typed(self, name, var, scale):
        try:
            value = float(var.get().replace(",", ""))
        except ValueError:
            return
        scale.set(value)
        self.values[name] = value
        self._schedule()

    def _set_value(self, name, value):
        self.values[name] = value
        self._schedule()

    def _schedule(self):
        # Update 120 ms after the last change, so dragging a slider does not queue a prediction per step.
        if self._try_after:
            self.after_cancel(self._try_after)
        self._try_after = self.after(120, self.update_profile)

    def update_profile(self):
        self._try_after = None
        if self.model is None:
            return
        r = self.run
        try:
            p = whatif.profile(self.model, self.values, self._output_index())
        except Exception as exc:
            self.answer_note.config(text=str(exc))
            return
        self.last_profile = p
        if r["task"] == "number":
            self.answer.config(text=f"{r['target']}: {fmt(p['value'])}")
            note = f"Nine times in ten between {fmt(p['low'], 3)} and {fmt(p['high'], 3)}."
        else:
            self.answer.config(text=f"Chance of {r['classes'][self._output_index()]}: {p['value']:.0%}")
            note = ", ".join(f"{c} {x:.0%}" for c, x in zip(r["classes"], p["chances"]))
        far = ("Nothing in the data resembles this: treat it as a guess." if p["distance"] > 2.5 else
               "This is at the edge of what the data covers." if p["distance"] > 1.2 else "The data holds similar cases.")
        self.answer_note.config(text=f"{note}\n{far}", foreground="#a8321f" if p["distance"] > 2.5 else "gray")
        self.curve_chart.draw(lambda f: figures.curves(f, p, self.controls, self.values, r["task"] == "number"))

    def _show_values(self):
        for name, (var, scale) in self.input_widgets.items():
            value = self.values[name]
            var.set(fmt(value, 6).replace(",", "") if isinstance(value, (int, float)) else value)
            if scale is not None:
                scale.set(value)
        self.update_profile()

    def seek(self):
        if not self._has_run() or self.model is None or self.busy:
            return
        goal = {"Equal to": "value", "Highest": "max", "Lowest": "min", "Likeliest": "max", "Least likely": "min"}[self.goal.get()]
        amount = None
        if goal == "value":
            try:
                amount = float(self.goal_amount.get().replace(",", ""))
            except ValueError:
                messagebox.showwarning("Goal", "Type the value to aim for.")
                return
        locked = [n for n, v in self.held.items() if v.get()]
        model, values, output = self.model, dict(self.values), self._output_index()

        def done(found):
            if model is not self.model:
                return
            self.values.update({k: v for k, v in found["values"].items() if v is not None})
            self._show_values()
            value = fmt(found["value"]) if self.run["task"] == "number" else f"{found['value']:.0%}"
            self.status.config(text=f"Found a combination giving {value}")
        self._run("Searching", lambda progress, stopped: whatif.seek(model, goal, amount, values, locked, output), done)

    def save_case(self):
        if self.model is None or not hasattr(self, "last_profile"):
            return
        p = self.last_profile
        head = fmt(p["value"]) if self.run["task"] == "number" else f"{p['value']:.0%}"
        # The exact inputs travel in the row's tag; load_case reads them back.
        self.cases.insert("", "end", values=[head] + [fmt(self.values[c["name"]]) for c in self.controls],
                          tags=(repr(dict(self.values)),))

    def load_case(self):
        selection = self.cases.selection()
        if selection:
            import ast
            self.values.update(ast.literal_eval(self.cases.item(selection[0], "tags")[0]))
            self._show_values()

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    def show_preview(self):
        if not self._has_data():
            return
        df = self.df[self.project.visible]
        window = self._window()
        window.title("Data Preview")
        window.geometry("1000x600")
        ttk.Label(window, text=f"First {min(1000, len(df)):,} of {len(df):,} rows").pack(pady=4)
        tree = ttk.Treeview(window, columns=list(df.columns), show="headings")
        for orient, side, view, option in (("vertical", "right", tree.yview, "yscrollcommand"),
                                           ("horizontal", "bottom", tree.xview, "xscrollcommand")):
            bar = ttk.Scrollbar(window, orient=orient, command=view)
            bar.pack(side=side, fill="y" if orient == "vertical" else "x")
            tree.configure(**{option: bar.set})
        tree.pack(fill="both", expand=True)
        for column in df.columns:
            tree.heading(column, text=column)
            tree.column(column, width=110, stretch=False)
        for row in df.head(1000).itertuples(index=False):
            tree.insert("", "end", values=[fmt(v, 6) if isinstance(v, float) else ("" if v is None else str(v)) for v in row])

    def show_statistics(self):
        if self._has_data():
            df = self.df[self.project.visible]
            table = df.describe(include="all").T
            table.insert(0, "missing", df.isna().sum())
            self._text_window("Summary Statistics", table.to_string(float_format=lambda v: f"{v:.4g}", na_rep=""))

    def show_about(self):
        messagebox.showinfo("About", f"{TITLE}\nVersion {__version__}\n\nNo-code deep learning on tables: several "
                                     "kinds of model trained at once and combined, leakage protection, honest testing, "
                                     f"explanations and what-if.\n\nProjects are kept in {self.store.root}")


def export_run(r, project, folder: Path) -> None:
    """Figures, a PDF report and the full record of one model, saved to the results folder."""
    import json
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    folder.mkdir(parents=True, exist_ok=True)
    name = tables_safe(r["target"])

    def save(painter, suffix, size=(8, 6)):
        fig = Figure(figsize=size, layout="constrained")
        FigureCanvasAgg(fig)
        painter(fig)
        fig.savefig(folder / f"{name}_{suffix}.png", dpi=200)
    if r["task"] == "number":
        save(lambda f: figures.fit(f.add_subplot(), r), "1_actual_vs_predicted", (7, 6))
        save(lambda f: figures.errors(f.add_subplot(), r), "2_errors")
    else:
        save(lambda f: figures.confusion(f.add_subplot(), r), "1_confusion", (7, 6))
    save(lambda f: figures.importance(f.add_subplot(), r), "3_importance")
    output = 1 if r["task"] == "class" and len(r["classes"]) == 2 else 0
    save(lambda f: figures.swarm(f.add_subplot(), r, output), "4_shap_summary", (9, 6))
    build_pdf(r, project, folder / f"{name}_report.pdf")
    (folder / f"{name}_run.json").write_text(json.dumps(r, indent=1), encoding="utf-8")


def write_summary(runs, folder: Path) -> None:
    """metrics.csv and summary.txt for a batch of runs, in the results folder."""
    if not runs:
        return
    rows = [{"target": r["target"], "task": r["task"], **{f"test_{k}": v for k, v in r["test"].items()},
             **{f"cv_{k}": v for k, v in r["cv"].items()}, "rows_held_out": r["held_out"],
             "models": "; ".join(f"{FAMILIES[f]} {w:.0%}" for f, w in r["weights"].items()),
             "withheld": "; ".join(r["leaks"]), "seconds": r["seconds"],
             "top_predictors": ", ".join(d["name"] for d in r["importance"][:5])} for r in runs]
    pd.DataFrame(rows).to_csv(folder / "metrics.csv", index=False)
    (folder / "summary.txt").write_text("\n\n".join(headline(r) for r in runs) + "\n", encoding="utf-8")


def tables_safe(name: str) -> str:
    """A column name made safe for use in a file name."""
    import re
    return re.sub(r"[^\w.\-]+", "_", name)


def main(folder: Path):
    AutoDNNApp(folder).mainloop()
