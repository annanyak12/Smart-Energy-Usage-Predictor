"""Load, validate and clean the household electricity data.

Run:  python -m src.data_preprocessing            (full dataset, from config)
      python -m src.data_preprocessing --demo     (uploaded demo sample)

The raw file is never modified. Output: a regular 1-minute grid saved as
parquet plus a JSON report describing every preprocessing decision.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


class DataError(ValueError):
    """Raised when the input data does not look like what the pipeline needs."""


# --------------------------------------------------------------------- loading
def _sniff_delimiter(path: Path) -> str:
    with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
        first = fh.readline()
    try:
        return csv.Sniffer().sniff(first, delimiters=";,\t|").delimiter
    except csv.Error:
        raise DataError(f"Could not detect the delimiter from the first line of {path.name}: {first[:80]!r}")


def load_raw(path: str | Path, nrows: int | None = None) -> tuple[pd.DataFrame, dict]:
    """Return (raw dataframe of strings with canonical column names, notes)."""
    path = Path(path)
    if not path.exists():
        raise DataError(
            f"Dataset not found: {path}\nPut the full CSV there, or set the path in "
            "config.local.json (\"raw_file\") or the SEU_RAW_FILE environment variable."
        )
    notes: dict = {"source_file": path.name, "source_type": path.suffix.lower()}
    if path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(path, header=None, nrows=nrows)
        first = [str(v).strip() for v in df.iloc[0].tolist()]
        if first[:2] == ["Date", "Time"]:
            df.columns = first
            df = df.iloc[1:].reset_index(drop=True)
            notes["header"] = "present"
        else:
            if df.shape[1] != len(C.REQUIRED_COLUMNS):
                raise DataError(f"Expected {len(C.REQUIRED_COLUMNS)} columns without a header, found {df.shape[1]}.")
            df.columns = C.REQUIRED_COLUMNS
            notes["header"] = ("missing - assumed standard UCI column order: " + ", ".join(C.REQUIRED_COLUMNS))
        df = df.astype(str)
    else:
        delim = _sniff_delimiter(path)
        notes["delimiter"] = delim
        df = pd.read_csv(path, sep=delim, dtype=str, na_filter=False, nrows=nrows, encoding="utf-8-sig")
        df.columns = [c.strip() for c in df.columns]
        notes["header"] = "present"
    missing = [c for c in C.REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataError(f"Missing required column(s): {missing}. Found: {list(df.columns)}")
    return df[C.REQUIRED_COLUMNS].copy(), notes


def _parse_timestamps(date: pd.Series, time: pd.Series) -> pd.Series:
    d = date.astype(str).str.strip().str.split(" ").str[0]
    t = time.astype(str).str.strip()
    # Try day/month/year (UCI), then ISO (Excel-converted). Accept a format only
    # if it parses nearly everything, so a wrong format never passes silently.
    for fmt in ("%d/%m/%Y", "%Y-%m-%d"):
        ts = pd.to_datetime(d + " " + t, format=f"{fmt} %H:%M:%S", errors="coerce")
        if ts.notna().mean() > 0.99:
            return ts
    raise DataError("Could not parse Date/Time. Expected 'dd/mm/yyyy' (or 'yyyy-mm-dd') and 'HH:MM:SS'.")


# -------------------------------------------------------------------- cleaning
VALID_RANGES = {  # physically plausible bounds; outside -> treated as missing
    "Global_active_power": (0, 50), "Global_reactive_power": (0, 50),
    "Voltage": (100, 300), "Global_intensity": (0, 250),
    "Sub_metering_1": (0, 5000), "Sub_metering_2": (0, 5000), "Sub_metering_3": (0, 5000),
}


def clean(raw: pd.DataFrame, notes: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Raw string frame -> regular 1-minute float32 frame indexed by timestamp."""
    rep: dict = dict(notes or {})
    rep["raw_rows"] = int(len(raw))
    ts = _parse_timestamps(raw["Date"], raw["Time"])
    bad_ts = ts.isna()
    rep["rows_dropped_bad_timestamp"] = int(bad_ts.sum())   # e.g. the damaged first row of the demo file
    df = raw.loc[~bad_ts, C.NUMERIC_COLUMNS].copy()
    df.index = pd.DatetimeIndex(ts[~bad_ts], name="timestamp")

    q_marks = (df == "?").sum()
    rep["question_mark_values_per_column"] = {k: int(v) for k, v in q_marks.items()}
    for col in C.NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")     # '?' and junk -> NaN
    rep["non_numeric_or_missing_before_range_check"] = {c: int(df[c].isna().sum()) for c in C.NUMERIC_COLUMNS}

    out_of_range = {}
    for col, (lo, hi) in VALID_RANGES.items():
        bad = (df[col] < lo) | (df[col] > hi)
        out_of_range[col] = int(bad.sum())
        df.loc[bad, col] = np.nan
    rep["out_of_range_set_to_missing"] = out_of_range

    if not df.index.is_monotonic_increasing:
        rep["was_sorted"] = True
        df = df.sort_index()
    dup = df.index.duplicated(keep="first")
    rep["duplicate_timestamps_dropped"] = int(dup.sum())
    df = df[~dup]
    if df.empty:
        raise DataError("No valid rows left after cleaning.")

    # Verify the sampling interval before building any 1-minute target.
    steps = df.index.to_series().diff().dropna().dt.total_seconds()
    mode = float(steps.mode().iloc[0]) if len(steps) else float("nan")
    rep["modal_interval_seconds"] = mode
    rep["fraction_rows_with_modal_interval"] = float((steps == mode).mean()) if len(steps) else 0.0
    if mode != C.SAMPLE_SECONDS:
        raise DataError(f"Sampling interval is {mode}s, but this pipeline requires {C.SAMPLE_SECONDS}s data.")
    rep["rows_after_cleaning_before_regridding"] = int(len(df))

    # Put on an exact 1-minute grid. Absent minutes become explicit NaN rows,
    # so shift/rolling operations can never silently skip over a gap.
    grid = pd.date_range(df.index[0], df.index[-1], freq=f"{C.SAMPLE_SECONDS}s", name="timestamp")
    df = df.reindex(grid).astype("float32")
    missing = df[C.POWER_COL].isna()
    rep["grid_rows"] = int(len(df))
    rep["missing_minutes_total"] = int(missing.sum())
    rep["missing_minutes_percent"] = round(float(missing.mean() * 100), 4)
    # Gap structure: lengths of consecutive missing runs
    grp = (missing != missing.shift()).cumsum()
    runs = missing.groupby(grp).agg(["first", "size"])
    gaps = runs[runs["first"]]["size"]
    rep["missing_gap_count"] = int(len(gaps))
    rep["longest_missing_gap_minutes"] = int(gaps.max()) if len(gaps) else 0
    rep["time_range"] = [str(df.index[0]), str(df.index[-1])]
    months = pd.Series(df.index.month).unique().tolist()
    rep["calendar_months_covered"] = sorted(int(m) for m in months)
    rep["coverage_warning"] = (
        "Data covers fewer than 12 calendar months: seasonal behaviour is not represented."
        if len(months) < 12 else None)
    rep["decisions"] = [
        "Raw file is read-only; nothing is overwritten.",
        "Date+Time combined into one timestamp; unparseable rows dropped (counted above).",
        "'?' and non-numeric values -> NaN. They are NOT filled or interpolated.",
        "Values outside physical ranges -> NaN.",
        "Sorted; duplicate timestamps keep the first row.",
        "Reindexed to an exact 1-minute grid; missing minutes are explicit NaN.",
        "Any training row whose feature window or 5-minute target window touches a NaN is removed (never imputed).",
    ]
    return df, rep


def load_clean(path: str | Path | None = None, nrows: int | None = None) -> tuple[pd.DataFrame, dict]:
    raw, notes = load_raw(path or C.get_raw_file(), nrows=nrows)
    return clean(raw, notes)


def run(demo: bool = False, nrows: int | None = None) -> pd.DataFrame:
    path = C.DEMO_FILE if demo else C.get_raw_file()
    out = C.DEMO_CLEAN_FILE if demo else C.CLEAN_FILE
    df, rep = load_clean(path, nrows=nrows)
    out.parent.mkdir(parents=True, exist_ok=True)
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    rep["is_demo_sample"] = demo
    rpt = C.REPORTS_DIR / ("preprocessing_report_demo.json" if demo else "preprocessing_report.json")
    rpt.write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k != "decisions"}, indent=2, default=str))
    print(f"\nSaved cleaned data -> {out}\nSaved report       -> {rpt}")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="use the uploaded demo sample")
    ap.add_argument("--raw", help="path to dataset (overrides config)")
    a = ap.parse_args()
    if a.raw:
        import os
        os.environ["SEU_RAW_FILE"] = a.raw
    try:
        run(demo=a.demo)
    except DataError as e:
        raise SystemExit(f"\nDATA ERROR: {e}")
