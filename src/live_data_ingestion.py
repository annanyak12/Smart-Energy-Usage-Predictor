"""ESP32 + INA219 -> PC over USB serial (DC PROTOTYPE mode only).

Line format sent by the firmware (one per second):
    INA,<esp_millis>,<bus_V>,<current_mA>,<power_mW>
Lines starting with '#' are comments. The ESP32 has no real-time clock, so the PC stamps
each line with its own clock on arrival (documented limitation, fine for 1 Hz logging).

Run (second terminal, venv active):
    python -m src.live_data_ingestion --list-ports
    python -m src.live_data_ingestion --port COM3
    python -m src.live_data_ingestion --demo        # SIMULATED data, saved to demo_*.csv, never mixed with real
"""
from __future__ import annotations

import argparse
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

COLUMNS = ["timestamp_pc", "esp_millis", "bus_V", "current_mA", "power_W", "source"]
V_RANGE = (0.0, 26.0)           # INA219 bus-voltage limit
I_RANGE_MA = (-3200.0, 3200.0)  # INA219 default calibration limit (+-3.2 A)


class ReadingError(ValueError):
    pass


def parse_line(line: str) -> dict:
    """Parse and validate one serial line. Raises ReadingError with the reason."""
    s = line.strip()
    if not s or s.startswith("#"):
        raise ReadingError("comment/empty")
    parts = s.split(",")
    if len(parts) != 5 or parts[0] != "INA":
        raise ReadingError(f"unexpected format: {s[:60]!r}")
    try:
        ms, v, i, p = int(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
    except ValueError as exc:
        raise ReadingError(f"non-numeric field: {s[:60]!r}") from exc
    if not all(math.isfinite(x) for x in (v, i, p)):
        raise ReadingError("NaN/inf value")
    if not (V_RANGE[0] <= v <= V_RANGE[1]):
        raise ReadingError(f"bus voltage out of range: {v}")
    if not (I_RANGE_MA[0] <= i <= I_RANGE_MA[1]):
        raise ReadingError(f"current out of range: {i}")
    return {"esp_millis": ms, "bus_V": v, "current_mA": i, "power_W": p / 1000.0}


class PrototypeLogger:
    """Append-only CSV per day, flushed after every row so a crash loses nothing."""

    def __init__(self, folder: Path = C.DATA_PROTOTYPE, prefix: str = "prototype"):
        self.folder, self.prefix = Path(folder), prefix
        self.folder.mkdir(parents=True, exist_ok=True)

    def append(self, row: dict, source: str, ts: datetime | None = None) -> None:
        ts = ts or datetime.now(timezone.utc)
        path = self.folder / f"{self.prefix}_{ts:%Y%m%d}.csv"
        new = not path.exists()
        with open(path, "a", encoding="utf-8", newline="") as fh:
            if new:
                fh.write(",".join(COLUMNS) + "\n")
            fh.write(f"{ts.isoformat(timespec='milliseconds')},{row['esp_millis']},{row['bus_V']:.3f},"
                     f"{row['current_mA']:.2f},{row['power_W']:.4f},{source}\n")
            fh.flush()


def list_ports() -> list[str]:
    try:
        from serial.tools import list_ports as lp
    except ImportError:
        raise SystemExit("pyserial is not installed. Run: pip install pyserial")
    return [f"{p.device}  -  {p.description}" for p in lp.comports()]


def run_serial(port: str, baud: int = 115200, folder: Path = C.DATA_PROTOTYPE,
               max_seconds: float | None = None, retry_seconds: float = 3.0, log=print) -> None:
    """Read forever; reconnect if the cable is unplugged. Ctrl+C to stop."""
    import serial  # imported lazily so the dashboard works without pyserial
    logger = PrototypeLogger(folder)
    start, good, bad = time.time(), 0, 0
    while max_seconds is None or time.time() - start < max_seconds:
        try:
            with serial.Serial(port, baud, timeout=2) as ser:
                log(f"Connected to {port} @ {baud}. Waiting for readings (Ctrl+C to stop) ...")
                while max_seconds is None or time.time() - start < max_seconds:
                    raw = ser.readline()
                    if not raw:
                        log("No data for 2 s (is the ESP32 running the sketch?)")
                        continue
                    try:
                        row = parse_line(raw.decode("utf-8", errors="replace"))
                    except ReadingError as e:
                        if str(e) != "comment/empty":
                            bad += 1
                            log(f"Skipped bad line ({e})")
                        continue
                    logger.append(row, "serial", datetime.now(timezone.utc))
                    good += 1
                    if good % 10 == 1:
                        log(f"{good} readings saved | last: {row['bus_V']:.2f} V, {row['current_mA']:.0f} mA, {row['power_W']:.3f} W | skipped: {bad}")
        except serial.SerialException as e:
            log(f"Serial problem: {e}. Is the port correct and not used by Arduino Serial Monitor? Retrying in {retry_seconds:.0f}s ...")
            time.sleep(retry_seconds)


def run_demo(folder: Path = C.DATA_PROTOTYPE, seconds: float = 60, rate_hz: float = 1.0, log=print) -> None:
    """SIMULATED readings (clearly labelled source='demo', separate file prefix)."""
    rng = np.random.default_rng()
    logger = PrototypeLogger(folder, prefix="demo")
    log("DEMO MODE: writing SIMULATED data. This is not a real measurement.")
    t0 = time.time()
    n = 0
    while time.time() - t0 < seconds:
        v = 12.0 + rng.normal(0, 0.03)
        i = 150 + rng.normal(0, 4) + (60 if (n // 40) % 3 == 2 else 0)   # occasional step up
        logger.append({"esp_millis": int((time.time() - t0) * 1000), "bus_V": v, "current_mA": i,
                       "power_W": v * i / 1000}, "demo", datetime.now(timezone.utc))
        n += 1
        time.sleep(1 / rate_hz)
    log(f"Demo finished: {n} simulated rows.")


def load_prototype(folder: Path = C.DATA_PROTOTYPE, include_demo: bool = False) -> pd.DataFrame:
    """All logged readings, sorted by time. Real data only unless include_demo=True."""
    files = sorted(Path(folder).glob("prototype_*.csv")) + (sorted(Path(folder).glob("demo_*.csv")) if include_demo else [])
    frames = []
    for f in files:
        try:
            frames.append(pd.read_csv(f, parse_dates=["timestamp_pc"]))
        except Exception:
            continue          # skip an unreadable/half-written file instead of crashing the dashboard
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.concat(frames, ignore_index=True)

    # New records are stored in UTC. For legacy timezone-naive records, interpret
    # their timestamps as India local time (the project's original capture zone).
    def _to_utc(value):
        ts = pd.to_datetime(value, errors="coerce")
        if pd.isna(ts):
            return pd.NaT
        if ts.tzinfo is None:
            ts = ts.tz_localize("Asia/Kolkata")
        return ts.tz_convert("UTC")

    df["timestamp_pc"] = df["timestamp_pc"].apply(_to_utc)
    df = (
        df.dropna(subset=["timestamp_pc"])
          .sort_values("timestamp_pc")
          .drop_duplicates("timestamp_pc")
          .reset_index(drop=True)
    )
    return df.set_index("timestamp_pc")


def staleness_seconds(df: pd.DataFrame, now: datetime | None = None) -> float:
    """Return age of newest reading in seconds, comparing timestamps in UTC."""
    if df is None or df.empty:
        return float("inf")

    latest = pd.Timestamp(df.index[-1])
    if latest.tzinfo is None:
        # Legacy index values are local India time.
        latest = latest.tz_localize("Asia/Kolkata")
    else:
        latest = latest.tz_convert("UTC")

    current = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if current.tzinfo is None:
        current = current.tz_localize("Asia/Kolkata")
    else:
        current = current.tz_convert("UTC")

    return (current - latest).total_seconds()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port"); ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--list-ports", action="store_true")
    ap.add_argument("--demo", action="store_true", help="write simulated data")
    ap.add_argument("--seconds", type=float, default=None)
    a = ap.parse_args()
    if a.list_ports:
        ports = list_ports()
        print("\n".join(ports) if ports else "No serial ports found. Check the USB cable (data cable, not charge-only) and the CP210x/CH340 driver.")
    elif a.demo:
        run_demo(seconds=a.seconds or 60)
    elif a.port:
        try:
            run_serial(a.port, a.baud, max_seconds=a.seconds)
        except KeyboardInterrupt:
            print("\nStopped.")
    else:
        ap.print_help()
