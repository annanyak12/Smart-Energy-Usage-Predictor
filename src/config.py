"""Central configuration. Nothing here is specific to one computer.

Where is the full dataset?  Priority order:
  1. Environment variable  SEU_RAW_FILE
  2. "raw_file" in config.local.json (project root)  -> easiest on Windows
  3. data/raw/household_power_consumption.csv        -> default
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_PROTOTYPE = ROOT / "data" / "prototype"
DEMO_FILE = ROOT / "data" / "demo" / "demo_sample.xlsx"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "outputs" / "figures"
REPORTS_DIR = ROOT / "outputs" / "reports"

DEFAULT_RAW_FILE = DATA_RAW / "household_power_consumption.csv"
CLEAN_FILE = DATA_PROCESSED / "clean_minute.parquet"
DEMO_CLEAN_FILE = DATA_PROCESSED / "demo_clean_minute.parquet"

# Physical / modelling constants
SAMPLE_SECONDS = 60          # the dataset must be 1-minute data (verified at runtime)
HORIZON_MIN = 5              # predict energy of the NEXT 5 one-minute intervals
POWER_COL = "Global_active_power"   # kW, minute average
REQUIRED_COLUMNS = [
    "Date", "Time", "Global_active_power", "Global_reactive_power",
    "Voltage", "Global_intensity", "Sub_metering_1", "Sub_metering_2",
    "Sub_metering_3",
]
NUMERIC_COLUMNS = REQUIRED_COLUMNS[2:]

# Split fractions (chronological): train / validation / test
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)
RANDOM_STATE = 42


def get_raw_file() -> Path:
    env = os.environ.get("SEU_RAW_FILE")
    if env:
        return Path(env).expanduser()
    local = ROOT / "config.local.json"
    if local.exists():
        try:
            cfg = json.loads(local.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"config.local.json is not valid JSON: {exc}") from exc
        if cfg.get("raw_file"):
            return Path(cfg["raw_file"]).expanduser()
    return DEFAULT_RAW_FILE
