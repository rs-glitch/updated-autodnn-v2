"""
Reading tables and describing what is in them: file formats, delimiters and
decimal marks, and the kind of each column (number, category, date or text).
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

KINDS = ("number", "category", "date", "text")
# Spellings of "no value" found in exported files, spreadsheet error codes included.
MISSING_WORDS = ["", "?", "-", "--", "n/a", "N/A", "NA", "na", "NaN", "nan", "null", "NULL",
                 "None", "none", "missing", "#N/A", "#DIV/0!", "#VALUE!"]


def _sniff(path: Path, encoding: str) -> Dict:
    """Delimiter and decimal mark, judged on how evenly they split the first lines."""
    with open(path, encoding=encoding, newline="") as fh:
        lines = [line for line in (fh.readline() for _ in range(30)) if line.strip()]
    # A mark wins only if it splits every line into the same number of fields,
    # and more fields than any mark tried before it.
    best, columns = ",", 1
    for mark in (",", "\t", ";", "|"):
        widths = [len(row) for row in csv.reader(lines, delimiter=mark)]
        if widths and min(widths) == max(widths) > columns:
            best, columns = mark, widths[0]
    if columns == 1 and lines:
        if max(len(line.split()) for line in lines) == min(len(line.split()) for line in lines) > 1:
            return {"sep": r"\s+"}
        # Uneven rows: fall back on the mark the header uses most.
        best = max((",", "\t", ";", "|"), key=lines[0].count)
    # Dates such as 01.02.2020 say nothing about the decimal mark, so they are set aside.
    body = re.sub(r"\b\d{1,4}[./-]\d{1,2}[./-]\d{1,4}\b", " ", "".join(lines[1:]))
    # A comma decimal mark is only possible when the fields are not split on commas.
    if best == "," or not re.search(r"\d,\d", body):
        return {"sep": best, "decimal": "."}
    grouped = re.search(r"\d\.\d{3},\d", body)           # 1.234,5
    if grouped or len(re.findall(r"\d,\d", body)) >= len(re.findall(r"\d\.\d", body)):
        return {"sep": best, "decimal": ","}
    return {"sep": best, "decimal": "."}


def read_table(path) -> pd.DataFrame:
    """Read a CSV, TSV, TXT, Excel or Parquet file, with empty rows and columns dropped and names made unique."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in (".csv", ".txt", ".tsv"):
        # utf-8-sig drops the byte-order mark Excel writes at the start of a CSV.
        # Latin-1 accepts any byte, so it serves as the fallback for older files.
        encoding = "utf-8-sig"
        try:
            path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            encoding = "latin-1"
        marks = _sniff(path, encoding)
        df = pd.read_csv(path, encoding=encoding, na_values=MISSING_WORDS, low_memory=False,
                         skipinitialspace=True, **marks)
        if marks.get("decimal") == ",":
            # Numbers written 1.234,5 are read column by column, so dates such as 01.02.2020 stay dates.
            for c in df.columns[df.dtypes == object]:
                text = df[c].dropna().astype(str).str.strip()
                if len(text) and text.str.fullmatch(r"-?\d{1,3}(\.\d{3})+(,\d+)?|-?\d+(,\d+)?").mean() >= 0.95:
                    df[c] = pd.to_numeric(df[c].astype(str).str.replace(".", "", regex=False)
                                          .str.replace(",", ".", regex=False), errors="coerce")
    elif ext in (".xls", ".xlsx"):
        df = pd.read_excel(path, na_values=MISSING_WORDS)
    elif ext == ".parquet":
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"{ext or 'This file'} is not supported. Use CSV, TSV, TXT, Excel or Parquet.")
    df = df.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    if df.empty:
        raise ValueError("This file has no rows of data.")
    names: List[str] = []
    for column in df.columns:
        # Square brackets mark column names in formulas.
        base = name = re.sub(r"\s+", " ", str(column)).strip().replace("[", "(").replace("]", ")") or "column"
        n = 2
        while name in names:
            name, n = f"{base} ({n})", n + 1
        names.append(name)
    df.columns = names
    return df


def infer_kind(values: pd.Series):
    """The kind of a column, and the column converted to match."""
    if pd.api.types.is_bool_dtype(values):
        return "category", values.map({True: "yes", False: "no"})
    if pd.api.types.is_numeric_dtype(values):
        return "number", values.astype(float).replace([np.inf, -np.inf], np.nan)
    if pd.api.types.is_datetime64_any_dtype(values):
        return "date", values.dt.tz_localize(None) if values.dt.tz is not None else values
    text = values.astype("string").str.strip()
    known = text.dropna()
    # Thousands separators ("1,234") and a trailing % are removed before reading as numbers.
    # The 95% thresholds let a few stray entries become gaps instead of turning the column into text.
    numbers = pd.to_numeric(known.str.replace(r"(?<=\d),(?=\d{3})|%$", "", regex=True), errors="coerce")
    if numbers.notna().mean() >= 0.95:
        return "number", numbers.reindex(text.index).astype(float).replace([np.inf, -np.inf], np.nan)
    # A cheap look at the first values decides whether full date parsing is worth trying.
    if known.head(50).str.contains(r"\d[-/:.]\d", regex=True).mean() > 0.9:
        dates = _dates(known)
        if dates is not None:
            return "date", dates.reindex(text.index)
    distinct = known.nunique()
    kind = "category" if distinct <= 2 or (distinct <= 100 and distinct < 0.5 * len(known)) else "text"
    return kind, text.astype(object).where(text.notna(), None)


def _dates(known: pd.Series):
    """
    One reading for the whole column: day first or month first, whichever reads
    every value. Guessing value by value would read 12.02 and 13.02 differently.
    """
    import warnings
    best = None
    # utc=True puts values with different time zone offsets on one clock; the zone
    # is then dropped so every date column has the same type.
    for dayfirst in (False, True):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                dates = pd.to_datetime(known, errors="coerce", dayfirst=dayfirst, utc=True).dt.tz_localize(None)
            except (ValueError, TypeError):
                continue
        if best is None or dates.notna().sum() > best.notna().sum():
            best = dates
    if best is None or best.notna().mean() < 0.95:
        # Neither order reads the column; fall back on reading each value in its own format.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            best = pd.to_datetime(known, errors="coerce", format="mixed", utc=True).dt.tz_localize(None)
    return best if best.notna().mean() >= 0.95 else None


def as_kind(values: pd.Series, kind: str) -> pd.Series:
    """Convert a column the user has given a different kind."""
    if kind == "number":
        return pd.to_numeric(values, errors="coerce").astype(float)
    if kind == "date":
        return pd.to_datetime(values, errors="coerce", format="mixed")
    if pd.api.types.is_float_dtype(values):
        # Whole numbers become "3", not "3.0", when a number column is made a category.
        whole = (values.dropna() % 1 == 0).all()
        return values.map(lambda v: None if pd.isna(v) else (str(int(v)) if whole else f"{v:g}"))
    return values.map(lambda v: None if pd.isna(v) else str(v))


def numeric_view(values: pd.Series, kind: str) -> np.ndarray:
    """A date becomes days since 1970; numbers pass through."""
    if kind == "date":
        out = (values - pd.Timestamp("1970-01-01")) / pd.Timedelta(days=1)
        return out.to_numpy(float)
    return values.to_numpy(float)


def looks_like_row_number(values: pd.Series) -> bool:
    """True for a complete column that counts up by exactly 1, such as an exported index."""
    v = values.to_numpy(float) if pd.api.types.is_numeric_dtype(values) else np.array([])
    return len(v) > 20 and not np.isnan(v).any() and bool((np.diff(v) == 1).all())


def describe(values: pd.Series, kind: str) -> Dict:
    """Everything the interface shows about one column."""
    out: Dict = {"name": values.name, "kind": kind, "missing": int(values.isna().sum()),
                 "distinct": int(values.nunique())}
    known = values.dropna()
    if known.empty:
        return out
    if kind in ("number", "date"):
        v = numeric_view(known, kind)
        q = np.quantile(v, [0, 0.01, 0.25, 0.5, 0.75, 0.99, 1])
        spread = q[4] - q[2]
        # Outliers are counted beyond three interquartile ranges, Tukey's "far out" fences.
        # Only the outer histogram edges are kept, since the bins are of equal width.
        counts, edges = np.histogram(v, bins=min(28, max(6, out["distinct"])))
        out.update(
            min=q[0], p1=q[1], q1=q[2], median=q[3], q3=q[4], p99=q[5], max=q[6],
            mean=float(v.mean()), std=float(v.std()),
            skew=float(((v - v.mean()) ** 3).mean() / v.std() ** 3) if v.std() > 0 else 0.0,
            outliers=int(((v < q[2] - 3 * spread) | (v > q[4] + 3 * spread)).sum()) if spread else 0,
            whole=bool((v % 1 == 0).all()), hist=counts.tolist(), edges=[float(edges[0]), float(edges[-1])])
    elif kind == "category":
        top = known.value_counts()
        out["levels"] = [[str(k), int(n)] for k, n in top.head(12).items()]
        out["rest"] = int(top.iloc[12:].sum())
    else:
        out["examples"] = [str(v)[:60] for v in known.head(3)]
    return out
