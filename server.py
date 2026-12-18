"""Wi-Fi HTTP receiver for ESP32 + INA219 readings.

Run: python server.py
ESP32 POSTs JSON to http://<laptop-LAN-IP>:5000/data every second.
Accepted payload: {"voltage":12.0,"current_mA":250.0,"power_mW":3000.0}
Rows are stored in data/prototype/prototype_YYYYMMDD.csv for the Streamlit dashboard.
"""
from __future__ import annotations

import logging
import math
import threading
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, jsonify, request

from src.live_data_ingestion import PrototypeLogger

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("fan_wifi_receiver")
app = Flask(__name__)
DATA_DIR = Path(__file__).resolve().parent / "data" / "prototype"
CSV_LOGGER = PrototypeLogger(DATA_DIR)
WRITE_LOCK = threading.Lock()


def _number(payload: dict, *keys: str) -> float:
    for key in keys:
        if key in payload:
            try:
                value = float(payload[key])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{key} must be numeric") from exc
            if not math.isfinite(value):
                raise ValueError(f"{key} must be finite")
            return value
    raise ValueError(f"Missing required field: {keys[0]}")


@app.get("/")
def home():
    return jsonify({"status": "running", "receiver": "ESP32 INA219 Wi-Fi", "endpoint": "/data"})


@app.post("/data")
def receive_data():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Expected a JSON object"}), 400
    logger.info("Incoming ESP32 payload: %s", payload)
    try:
        voltage = _number(payload, "voltage", "voltage_V", "bus_V")
        current_ma = _number(payload, "current_mA")
        power_mw = _number(payload, "power_mW")
        sensor_ok = payload.get("sensor_ok", True)
        if sensor_ok is not True:
            raise ValueError("Sensor reports sensor_ok=false")
        if not 0.0 <= voltage <= 26.0:
            raise ValueError("voltage must be within the INA219 0-26 V bus range")
        if not -3200.0 <= current_ma <= 3200.0:
            raise ValueError("current_mA is outside the configured INA219 ±3200 mA range")
        if not 0.0 <= power_mw <= 100000.0:
            raise ValueError("power_mW must be between 0 and 100000")
        row = {
            "esp_millis": int(payload.get("esp_millis", 0)),
            "bus_V": voltage,
            "current_mA": current_ma,
            "power_W": power_mw / 1000.0,
        }
        # Timestamp the reading once, at receiver arrival, in timezone-aware UTC.
        timestamp = datetime.now(timezone.utc)
        with WRITE_LOCK:
            CSV_LOGGER.append(row, "wifi", timestamp)
        logger.info("Processed fan measurements: V=%.3f V, I=%.3f mA, P=%.6f W",
                    voltage, current_ma, row["power_W"])
    except (ValueError, TypeError) as exc:
        logger.warning("Rejected sensor payload: %s", exc)
        return jsonify({"error": str(exc)}), 400

    return jsonify({"status": "saved", "timestamp": timestamp.isoformat(timespec="milliseconds")}), 201


if __name__ == "__main__":
    logger.info("Starting ESP32 Wi-Fi receiver. CSV directory: %s", DATA_DIR.resolve())
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
