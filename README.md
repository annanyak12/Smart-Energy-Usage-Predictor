# Smart Energy Usage Predictor

A Machine Learning Approach to Residential Energy Prediction, Wastage Detection and Visualization.

* **Mode A – Household Energy Prediction**: forecasts the household's energy use over the next 5 minutes (Wh), flags unusual usage compared with the household's own habits, and estimates the energy/₹ cost of the excess.
* **Mode B – Live Fan Energy Monitoring and Prediction**: receives real voltage/current/power from an ESP32 + INA219 over Wi-Fi and includes an explicitly **experimental** inference path that calls the same saved household HistGradientBoostingRegressor. Its hybrid input is not validated for an individual fan.

Everything runs locally on Windows (CPU only). Nothing is uploaded anywhere.

---
## 1. Honest status of this code

| Item | Status |
|---|---|
| Household preprocessing, features, training, anomaly detection, cost, dashboard | Existing project pipeline and artifacts are retained |
| Full household model | Existing `models/model.joblib` is the full-data HistGradientBoostingRegressor; live fan code loads it without retraining |
| ESP32 Wi-Fi receiver and firmware | Implemented in this project; real hardware/network execution still requires your ESP32, INA219 and laptop |
| Live fan inference | Experimental hybrid adaptation; requires 61 continuous completed minutes before the first prediction |

No accuracy figure in this project is copied from the old code. All metrics come from `src/train_model.py`.

---
## 2. Audit of the demo file (`data/demo/demo_sample.xlsx`)

* It is an **.xlsx**, not a CSV, with **no header row**. The loader assumes the standard UCI column order and says so in the report.
* **First data row is damaged** (date `/11/2008`, sub-meter cells `0.000.1`, `0.000.2`, typical of a spreadsheet re-save). It is dropped and counted.
* 72 rows contain `?` in all columns except Sub_metering_3 (blank) → converted to missing, **not** filled. They form 3 gaps; the longest is 70 minutes.
* 80,137 rows, 2008‑11‑17 15:31 → 2009‑01‑12 07:07, exactly 60 s between rows, no duplicates, no out-of-range values.
* Covers only Nov–Jan (winter/holidays): **seasonal behaviour is not represented** in the demo. Your full file will cover more.
* Dates in the xlsx are real date cells; if a spreadsheet had swapped day/month it would show as a time-ordering break, which the loader would catch (sorted-check/interval check). Prefer the original CSV for final results.

---
## 3. Folder structure

```
Smart-Energy-Usage-Predictor/
├── data/raw/            <- PUT household_power_consumption.csv HERE
├── data/processed/      cleaned 1-minute data (created)
├── data/prototype/      ESP32 logs (created)
├── data/demo/           demo_sample.xlsx
├── models/              model.joblib + model_metadata.json (created by training)
├── outputs/figures/     PNG plots     outputs/reports/  JSON reports, test predictions
├── src/                 data_preprocessing, feature_engineering, train_model, evaluate_model,
│                        anomaly_detection, explainability, energy_cost, inference, live_data_ingestion, config
├── firmware/esp32_ina219/esp32_ina219.ino
├── tests/               pytest suite
├── dashboard_final.py   requirements.txt   run_training.bat   run_dashboard.bat
```

---
## 4. Windows + VS Code setup (step by step)

1. **Open the folder**: VS Code → File → Open Folder → `Smart-Energy-Usage-Predictor`. Open a terminal: Terminal → New Terminal (PowerShell).
2. **Check Python**: `python --version` → 3.10 or newer (3.11/3.12 ideal). If not found, install from python.org and tick *Add Python to PATH*.
3. **Create + activate venv**:
   ```
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
   If PowerShell blocks it: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then retry. (Or use `.venv\Scripts\activate.bat` in cmd.) Prompt shows `(.venv)`.
4. **Install**: `pip install -r requirements.txt`
5. **Place the full CSV** at `data\raw\household_power_consumption.csv`. *Or* keep it elsewhere and create `config.local.json` in the project root:
   ```json
   { "raw_file": "D:/datasets/household_power_consumption.csv" }
   ```
   (forward slashes or doubled backslashes). Priority: env var `SEU_RAW_FILE` > `config.local.json` > default path.
6. **Inspect + preprocess**: `python -m src.data_preprocessing` → prints a report and writes `outputs/reports/preprocessing_report.json`. Read it: missing minutes, gaps, time range, coverage warning. A clear `DATA ERROR` appears if columns/timestamps/interval are wrong.
7. **Train** (about 5–15 min on an i5‑12400F, <6 GB RAM): `python -m src.train_model` (or double-click `run_training.bat`, which also creates the venv the first time). Add `--quick` for a fast smoke test.
8. **Evaluate**: console prints test MAE/RMSE/R²; open `outputs/reports/metrics.json` and the PNGs in `outputs/figures/full/`.
9. **Dashboard**: `streamlit run dashboard_final.py` (or `run_dashboard.bat`). Opens at http://localhost:8501.
10. **Tests**: `python -m pytest -q`.
11. **Hardware**: section 8.

Try the pipeline first on the sample: `python -m src.train_model --demo` (writes `model_demo.joblib`; the dashboard then offers a "Demo sample" source).

**GPU:** not used and not needed. CPU scikit-learn trains this 2 M-row, ~50-feature problem in minutes. To see whether a GPU/driver exists anyway: `nvidia-smi` in a terminal. Adding CUDA libraries would add gigabytes for no benefit here. XGBoost is intentionally left out; add it only if it clearly beats HistGradientBoosting on validation.

---
## 5. What the model does

**Prediction time *t*** = the minute whose reading has just finished.
**Target**: energy in the *next* five minutes, not including the current reading:
`Wh = (P[t+1] + … + P[t+5]) × 1000 / 60`, where P is `Global_active_power` in kW, a 1‑minute average (kW × 1/60 h × 1000 = Wh). Rows where any of those 5 readings is missing are removed (never imputed). The loader first verifies the data really is 1-minute and puts it on an exact grid, so a "5-row shift" always means 5 minutes.

**Features (only data ≤ t)**: lags 1,2,3,5,10,15,30,60 min; rolling mean/median/std/min/max over 5/15/60 min (windows end at *t*); trends (mean5−mean15, mean15−mean60, last difference, coefficient of variation); time of day (sin/cos), weekday, weekend; voltage, intensity, reactive power, three sub-meters and their 5-min means. A test proves that changing the future does not change the features. Rows with any missing value in their 60-minute history are dropped.

**Validation**: chronological 70/15/15 with a 5-minute purge gap so no training target overlaps the next period. Models and baselines are compared on *validation*; the *test* period is evaluated once.

**Models**: persistence baselines (last reading / 5‑min mean / 15‑min mean, each ×5 min), Random Forest, HistGradientBoosting (number of trees picked on the chronological validation set because sklearn's built-in early stopping would use a random split). The one with the lowest validation MAE is saved with the **exact feature order**, split dates and metrics. The dashboard only loads it.

**Reading the metrics**: MAE = typical miss in Wh. RMSE punishes large misses. R² = fraction of variance explained. *R² can look high just because power is persistent; always compare with the persistence baseline.* On the demo sample the model has R² ≈ 0.91 (RMSE better than baseline), but its MAE (13.4 Wh) is **not** better than "last reading continues" (13.0 Wh). The dashboard shows this warning automatically; report whatever your full data gives, honestly.

**Limitations**: one household; 5-minute totals; sudden appliance switch-ons are inherently unpredictable; seasons unrepresented if data < 12 months. For the fan experiment, fan power history is mapped to the household active-power feature family, while unavailable household voltage/current/reactive-power/sub-meter features use training-only hour/weekend medians. This is an out-of-domain hybrid input, not a fan-specific calibration or validation. Do not interpret the result as a reliable fan forecast.

---
## 6. Personalised unusual-usage detection (`anomaly_detection.py`)

1. Smooth power with a trailing 5‑minute median (a single spike can't alert; uses only the past).
2. From **history only** (the training period) learn, for each (weekday/weekend, hour), the median and the **MAD** (median absolute deviation). A second pass removes already-elevated minutes so abnormal periods don't raise "normal". Slots with < 100 observations are not used.
3. `robust z = (observed − expected) / max(1.4826·MAD, 0.05 kW)`; a minute is *elevated* if z > threshold **and** at least 0.3 kW above normal.
4. **Persistence**: ≥ 3 consecutive elevated minutes → *unusual usage*; ≥ 15 → *sustained high usage*; fewer → *normal*. Missing data → *insufficient data* and breaks the run (no alert carried across a gap).
5. **Sensitivity** low/medium/high = z 5 / 3.5 / 2.5, plus advanced settings.
6. Each episode reports observed vs expected kW, difference (W), % deviation, duration, excess kWh, sub-meter shares, severity.
**Severity** = how far above normal (peak z <5 Low, 5–8 Medium, ≥8 High). It is *not* a probability of wastage; legitimate use (cooking, heating) looks the same. Recommendations are rule-based text from those numbers; sub-meter areas are named as documented for the UCI dataset (verify for yours); nothing is claimed about devices the data cannot see.

---
## 7. Energy and cost (`energy_cost.py`)

* kWh = kW × hours; Wh = kWh × 1000; cost = kWh × tariff (₹/kWh, validated 0–1000).
* **Measured − baseline**: Σ over each minute of max(observed − expected, 0) × 1/60 h (time-aware, not "constant excess").
* **Prediction − baseline**: model's 5‑min Wh minus the baseline's Wh for the same 5 minutes, floored at 0.
* **Hypothetical**: current excess watts held for N hours: kWh = W × h / 1000.
The Cost tab labels each row as *Measured / Model prediction / Baseline estimate / Hypothetical* and states its assumption. None is a bill.

---
## 8. Hardware prototype (ESP32 + INA219 + 12 V DC fan)

**Safety first**: this is *low-voltage DC only*. **Never connect the INA219 or ESP32 to household 230 V AC.** Real mains monitoring needs properly rated equipment installed by a qualified electrician. Unplug the 12 V adapter before changing any wire. Never put 12 V on an ESP32 pin or on its 3V3/VIN.

**Wiring** (verify labels on *your* board; many ESP32 DevKit boards use GPIO21 = SDA, GPIO22 = SCL):

| From | To | Why |
|---|---|---|
| ESP32 **3V3** | INA219 **VCC** | powers the sensor chip (3.3 V logic, *not* 12 V) |
| ESP32 **GND** | INA219 **GND** | common ground so I²C signals share a reference |
| ESP32 **GPIO21** | INA219 **SDA** | I²C data |
| ESP32 **GPIO22** | INA219 **SCL** | I²C clock |
| 12 V adapter **+** | INA219 **VIN+** | current enters the sensor's shunt resistor |
| INA219 **VIN−** | Fan **+** (red) | current leaves the shunt to the fan |
| Fan **−** (black) | 12 V adapter **−** | return path |
| 12 V adapter **−** | ESP32 **GND** | common ground (INA219 measures bus voltage relative to GND) |

The fan's current *must* pass through VIN+ → VIN− (the sensor sits in series with the fan on the + side). The ESP32 is powered by the USB cable from the PC, not from the 12 V adapter. The INA219's bus-voltage limit is 26 V (12 V is fine) and default current range ≈ ±3.2 A (a small fan draws far less). Many modules ship with the I²C address 0x40; if the sketch can't find the sensor, check the wiring and A0/A1 solder jumpers.

**Firmware**: Arduino IDE → install board package *esp32 by Espressif* and library *Adafruit INA219* → open `firmware/esp32_ina219/esp32_ina219.ino` → set `WIFI_SSID`, `WIFI_PASSWORD`, and `SERVER_URL` → board "ESP32 Dev Module" → upload. It POSTs JSON approximately once per second to `http://192.168.1.10:5000/data`.

**Wi-Fi receiver** (laptop and ESP32 must be on the same LAN):
```
python server.py
```
Allow inbound TCP port 5000 in Windows Firewall on a trusted private network. The receiver validates JSON values, converts `power_mW` to `power_W`, stamps arrival time, and appends to `data/prototype/prototype_YYYYMMDD.csv`. Test the receiver from the laptop with a real sensor payload only after the ESP32 is connected. The existing serial logger remains available as an alternate ingestion path. In the dashboard choose *Mode B – Live Fan Energy Monitoring and Prediction*. Its live fan prediction tab refreshes every 2 s; the configurable stale threshold is shown in the sidebar.

**Dataset vs hardware**: the household data is whole-house kW; the fan is a few watts. Mode B therefore uses only its own calibration (first N readings define "normal" for that fan) and says so. To build a real prototype model, log many separate real sessions (off, speeds, warm-up), train on earlier sessions and test on a later one, and do not reuse household metrics.

---
## 9. Experimental live fan inference (existing household model only)

The Mode B tab **Fan Energy Prediction (Experimental)** calls `models/model.joblib` through `src.inference.load_artifacts(demo=False)` and `predict_features`. It verifies the metadata says `hist_gradient_boosting`, the artifact is `model.joblib`, and the deserialized class is `HistGradientBoostingRegressor`. No training command is called and no model file is written.

The household model expects 41 features built from one-minute household data. The adapter waits for 61 consecutive completed minute bins (at least 30 samples in each bin), converts measured fan power W to kW, then calls the project's existing `build_features` function to create the exact lag, rolling, trend and time features. The nine household-only electrical/sub-meter features are supplied from hour/weekend medians calculated only from the household training partition (before the validation boundary). They are historical reference values, not fabricated sensor measurements. The fan's 12 V bus voltage is deliberately **not** substituted for the household mains-voltage feature.

Measured fan energy is integrated separately from the raw samples using trapezoidal integration over adjacent intervals no longer than five seconds. Gaps are excluded. It is displayed in Wh and is not the ML forecast.

**Scientific limitation:** this hybrid row is out-of-domain: a few-watt fan is not a household load, and the model was not trained or validated on fan data. The output preserves the original next-five-minute Wh target definition but must be treated only as an experimental model response, not as a trustworthy or validated fan-specific prediction. If household reference data or a complete 61-minute history is unavailable, the app refuses to predict.

## 10. Troubleshooting

| Symptom | Fix |
|---|---|
| `DATA ERROR: Dataset not found` | Put the CSV in `data\raw\` or set `config.local.json` |
| `Missing required column(s)` | File isn't the expected 9-column UCI layout; check delimiter/header |
| `Could not parse Date/Time` | Date must be `dd/mm/yyyy` (or `yyyy-mm-dd`), Time `HH:MM:SS` |
| `Sampling interval is …` | Pipeline needs 1-minute data |
| Dashboard says no model | Run `run_training.bat` first |
| `Saved model was trained with a different feature set` | Re-run training after changing code |
| PowerShell activation blocked | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `No serial ports found` | Use a data USB cable; install CP210x/CH340 driver; try another port |
| `could not open port` / `Access is denied` | Close Arduino Serial Monitor / other program using the port |
| `INA219 not found` (lines starting `#`) | Re-check 3V3, GND, SDA/SCL; power off before rewiring |
| Out of memory while training | Close other apps; use `--quick` once to test |

## 10. Explaining it in your evaluation
* "The target is real: 5 future readings summed and converted to Wh, no artificial labels or noise."
* "Time-ordered split with a purge gap; test set used once; features never see the future (there is a test for that)."
* "I compare against a no-ML baseline and report where the model does or doesn't beat it."
* "Alerts compare today with this household's own history; they say *possible* wastage, with the numbers shown."
