"""Smart Energy Usage Predictor - Streamlit dashboard.   Run:  streamlit run dashboard_final.py

The dashboard NEVER trains. It loads the cleaned data and the saved model produced by
run_training.bat, and shows a clear message if they are missing.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config as C
from src import energy_cost as EC
from src.anomaly_detection import (SEVERITY_MEANING, AnomalyConfig, calibrate_prototype, extract_events,
                                   fit_baseline, score, score_prototype)
from src.evaluate_model import error_by_hour
from src.explainability import explain_event, explain_point
from src.inference import ArtifactError, load_artifacts, predict_at
from src.fan_prediction import (FanPredictionEngine, FanPredictionError, integrate_measured_energy,
                                reading_age_seconds)
from src.live_data_ingestion import load_prototype, staleness_seconds

st.set_page_config(page_title="Smart Energy Usage Predictor", page_icon="⚡", layout="wide")
logger = logging.getLogger(__name__)
LABEL = {"actual": "Measured", "pred": "Model prediction", "base": "Baseline estimate", "hyp": "Hypothetical projection"}


# ----------------------------------------------------------------- cached loaders
def _mtime(p) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0


@st.cache_data(show_spinner="Loading cleaned data ...")
def load_data(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_parquet(path)


@st.cache_resource(show_spinner="Loading model ...")
def load_model(demo: bool, mtime: float):
    return load_artifacts(demo)


@st.cache_resource(show_spinner="Loading existing household model for experimental fan inference ...")
def load_fan_engine(stale_after_seconds: float = 10.0):
    # Always loads models/model.joblib; never the demo artifact and never trains.
    return FanPredictionEngine(stale_after_seconds=stale_after_seconds)


@st.cache_data(show_spinner="Learning household baseline ...")
def baseline_and_scores(path: str, mtime: float, cut: str, cfg_items: tuple):
    df = load_data(path, mtime)
    cfg = AnomalyConfig(**dict(cfg_items)).validate()
    base = fit_baseline(df.loc[:pd.Timestamp(cut), C.POWER_COL], cfg)      # history only
    test_p = df.loc[pd.Timestamp(cut):, C.POWER_COL]
    # prepend a little history so the trailing median is defined from the first test minute
    warm = df.loc[:pd.Timestamp(cut), C.POWER_COL].tail(cfg.smooth_window)
    sc = score(pd.concat([warm, test_p]), base, cfg).loc[test_p.index]
    ev = extract_events(sc, cfg, df)
    return base, sc, ev


@st.cache_data
def load_preds(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path, index_col=0, parse_dates=True)


def fig_layout(fig, ytitle, title=None, h=380):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), yaxis_title=ytitle, xaxis_title="Time",
                      title=title, legend=dict(orientation="h", y=1.12))
    return fig


# ----------------------------------------------------------------------- sidebar
st.sidebar.title("⚡ Smart Energy Predictor")
mode = st.sidebar.radio("Operating mode", [
    "Mode A – Household Energy Prediction",
    "Mode B – Live Fan Energy Monitoring and Prediction",
])
tariff_in = st.sidebar.number_input("Electricity tariff (₹/kWh)", min_value=0.0, max_value=1000.0, value=8.0, step=0.5,
                                    help="Your own tariff. Costs shown are estimates, not a bill.")
try:
    tariff = EC.validate_tariff(tariff_in)
except ValueError as e:
    st.sidebar.error(str(e)); st.stop()

# ============================================================== PROTOTYPE MODE ===
if mode.startswith("Mode B"):
    st.title("Mode B – Live Fan Energy Monitoring and Prediction")
    st.caption("ESP32 + INA219 + 12 V DC fan | Wi-Fi live measurements | Existing household model inference")
    st.warning("Fan forecasting is EXPERIMENTAL. This section calls the existing household-trained "
               "HistGradientBoostingRegressor (models/model.joblib) through a documented hybrid feature adapter. "
               "It is not validated for an individual DC fan; household-only features come from a historical "
               "training-data reference profile, not from the INA219 sensor.")
    inc_demo = st.sidebar.checkbox("Include SIMULATED demo readings", value=False,
                                   help="Only for testing the interface. Never counts as real data.")
    auto = st.sidebar.checkbox("Auto-refresh every 2 s", value=True)
    max_age = st.sidebar.number_input("Stale after (seconds)", 2, 600, 10)

    @st.fragment(run_every="2s" if auto else None)
    def live_panel():
        d = load_prototype(C.DATA_PROTOTYPE, include_demo=inc_demo)
        if d.empty:
            st.info("No prototype readings yet. Start logging in a second terminal:\n\n"
                    "`python -m src.live_data_ingestion --list-ports`  then  `python -m src.live_data_ingestion --port COM3`\n\n"
                    "(or `--demo` for clearly-labelled simulated data).")
            return
        age = staleness_seconds(d)
        if "source" in d and (d["source"] == "demo").any():
            st.error("Some rows shown are SIMULATED (source = demo).")
        if age is not None and age > max_age:
            st.error(f"⚠ Readings are STALE: last one was {age:.0f} s ago. Is the ESP32 connected and the logger running?")
        last = d.iloc[-1]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Bus voltage (V)", f"{last.bus_V:.2f}")
        c2.metric("Current (mA)", f"{last.current_mA:.0f}")
        c3.metric("Power (W)", f"{last.power_W:.3f}")
        c4.metric("Readings stored", f"{len(d):,}")
        view = d.tail(900)
        fig = go.Figure(go.Scatter(x=view.index, y=view.power_W, mode="lines", name="Power (W)"))
        st.plotly_chart(fig_layout(fig, "Power (W)", "Last 900 readings"), width="stretch")
        gaps = d.index.to_series().diff().dt.total_seconds().dropna()
        st.caption(f"Data quality: median interval {gaps.median():.1f} s, longest gap {gaps.max():.0f} s, "
                   f"{(gaps > 3 * max(gaps.median(), 1)).sum()} gap(s) > 3x normal interval.")

    t1, t2, t3, t4 = st.tabs([
        "Live readings", "Fan Energy Prediction (Experimental)",
        "Calibration & unusual power", "How to collect data for a prototype model"
    ])
    with t1:
        live_panel()
    with t2:
        @st.fragment(run_every="2s" if auto else None)
        def fan_prediction_panel():
            st.subheader("Mode B – Live Fan Energy Monitoring and Prediction")
            st.warning("Experimental fan energy prediction using a household-trained machine learning model. "
                       "The model has not been independently validated for individual fan consumption.")
            d_live = load_prototype(C.DATA_PROTOTYPE, include_demo=inc_demo)
            if d_live.empty:
                st.info("Waiting for real ESP32 Wi-Fi readings. Start `python server.py`, then power the ESP32.")
                return
            # Simulated demo rows are never counted as measured fan energy or model input.
            d_real = d_live[d_live["source"].astype(str) != "demo"].copy() if "source" in d_live else d_live
            if d_real.empty:
                st.warning("Only simulated demo rows are available. They are excluded from measured energy and ML inference.")
                return
            if "source" in d_live and (d_live["source"].astype(str) == "demo").any():
                st.warning("Simulated demo rows are present but excluded from the measured-energy total and model input.")
            last_reading = d_real.iloc[-1]
            age = reading_age_seconds(d_real)
            connected = age is not None and age <= float(max_age)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Live fan voltage", f"{float(last_reading['bus_V']):.3f} V")
            c2.metric("Live fan current", f"{float(last_reading['current_mA']):.2f} mA")
            c3.metric("Live fan power", f"{float(last_reading['power_W']):.4f} W")
            c4.metric("Accumulated measured energy", f"{integrate_measured_energy(d_real):.5f} Wh",
                      help="Trapezoidal integration of measured power over valid adjacent sample intervals; gaps over 5 s are excluded.")
            status_col, received_col, prediction_col = st.columns(3)
            status_col.metric("ESP32 connection status", "Connected" if connected else "STALE / DISCONNECTED")
            received_col.metric("Last received reading", d_real.index[-1].strftime("%Y-%m-%d %H:%M:%S %Z"))
            prediction_result = None
            prediction_error = None
            if not connected:
                prediction_error = f"Sensor data is stale ({age:.1f} s old)." if age is not None else "No sensor timestamp."
            else:
                try:
                    engine = load_fan_engine(float(max_age))
                    prediction_result = engine.predict(d_real)
                    prediction_col.metric("Latest five-minute ML prediction",
                                           f"{prediction_result['predicted_energy_wh']:.5f} Wh")
                    st.caption(f"Prediction timestamp: {prediction_result['prediction_timestamp']}")
                    st.caption(f"Model artifact: `{prediction_result['model_path']}`")
                except (FanPredictionError, ArtifactError, ValueError, OSError) as exc:
                    logger.warning("Fan feature adaptation/inference failed: %s", exc)
                    prediction_error = str(exc)
                    prediction_col.metric("Latest five-minute ML prediction", "Unavailable")
            prediction_status_col, prediction_time_col = st.columns(2)
            prediction_status_col.metric(
                "Prediction status", "Generated by existing household model" if prediction_result is not None else "Unavailable"
            )
            prediction_time_col.metric(
                "Prediction timestamp",
                str(prediction_result["prediction_timestamp"]) if prediction_result is not None else "Not generated"
            )
            if prediction_error:
                st.warning(f"Prediction unavailable — no fabricated value displayed: {prediction_error}")
            st.caption("The model needs 61 consecutive completed one-minute bins (at least 30 sensor samples per minute). "
                       "The current partial minute is excluded. Allow approximately 61 minutes of continuous live data for warm-up.")
            view = d_real.tail(900)
            fig = go.Figure(go.Scatter(
                x=view.index, y=view["power_W"], mode="lines", name="Measured fan power (W)"
            ))
            fig.update_layout(height=390, margin=dict(l=10, r=10, t=45, b=10),
                              title="Live measured fan power over time",
                              legend=dict(orientation="h", y=1.12),
                              xaxis_title="Reading timestamp", yaxis_title="Fan power (W)")
            st.plotly_chart(fig, width="stretch")
            st.info("Feature adaptation: live fan power history is converted from W to kW for the model's active-power "
                       "history features. Household voltage, intensity, reactive power and sub-meter features that "
                       "the fan sensor cannot measure are supplied from hour/weekend medians calculated only from "
                       "the household model's training partition. This hybrid input is out-of-domain.")
            if prediction_result is not None:
                with st.expander("Inspect exact adapted 41-feature model input"):
                    st.json(prediction_result["feature_row"])
                    st.caption("Household-only reference strategy: " + prediction_result["reference_strategy"])
        fan_prediction_panel()
    with t3:
        d = load_prototype(C.DATA_PROTOTYPE, include_demo=inc_demo)
        n_cal = st.number_input("Calibration readings (first N readings define 'normal' for the fan)", 60, 5000, 300)
        z = st.slider("Sensitivity: |robust z| threshold", 2.0, 10.0, 4.0, 0.5)
        try:
            calib = calibrate_prototype(d["power_W"], int(n_cal))
            sc = score_prototype(d["power_W"], calib, z)
            st.write(f"Calibrated normal power: **{calib['median_w']:.3f} W** (robust spread {calib['scale_w']:.3f} W). "
                     "Valid only for this fan at this speed/supply.")
            fig = go.Figure(go.Scatter(x=sc.index, y=sc["power_w"], name="Power (W)"))
            bad = sc[sc.status != "normal"]
            fig.add_trace(go.Scatter(x=bad.index, y=bad["power_w"], mode="markers", name="Unusual", marker=dict(color="red")))
            st.plotly_chart(fig_layout(fig, "Power (W)"), width="stretch")
            st.write(f"{len(bad)} reading(s) flagged as unusual relative to the calibration period.")
        except ValueError as e:
            st.info(str(e))
    with t4:
        st.markdown("""
1. Log real readings (not demo) for several different conditions: fan off, each speed/voltage you can set, and warm-up.
2. Aim for **at least a few thousand clean 1-second readings per condition** for sensor characterization.
3. Keep sessions timestamped and check sensor calibration, current direction, supply voltage and power consistency.
4. This project intentionally does **not** train a fan-specific estimator. The live experimental panel reuses only the saved household model.
5. A validated fan forecast would require a separately approved research design and a representative, independently tested fan dataset; that is outside this integration.""")
    st.stop()

# ============================================================ HOUSEHOLD MODE ===
st.title("Smart Energy Usage Predictor - Household dataset")
have_full = C.CLEAN_FILE.exists() and (C.MODELS_DIR / "model.joblib").exists()
have_demo = C.DEMO_CLEAN_FILE.exists() and (C.MODELS_DIR / "model_demo.joblib").exists()
if not (have_full or have_demo):
    st.error("No processed data / trained model found.")
    st.markdown("Run **`run_training.bat`** (double-click, or in the VS Code terminal) and then refresh this page.\n\n"
                f"Expected dataset: `{C.get_raw_file()}`  \nQuick pipeline test with the sample: `python -m src.train_model --demo`")
    st.stop()
use_demo = False
if have_full and have_demo:
    use_demo = st.sidebar.radio("Data source", ["Full dataset", "Demo sample (test only)"]).startswith("Demo")
elif have_demo:
    use_demo = True
if use_demo:
    st.warning("DEMO SAMPLE in use: a ~2-month slice. Results below are for pipeline testing, not final project results.")

suffix = "_demo" if use_demo else ""
data_path = C.DEMO_CLEAN_FILE if use_demo else C.CLEAN_FILE
df = load_data(str(data_path), _mtime(data_path))
try:
    model, meta = load_model(use_demo, _mtime(C.MODELS_DIR / f"model{suffix}.joblib"))
except ArtifactError as e:
    st.error(str(e)); st.stop()
preds_path = C.REPORTS_DIR / f"test_predictions{suffix}.csv.gz"
preds = load_preds(str(preds_path), _mtime(preds_path)) if preds_path.exists() else None

# anomaly settings
st.sidebar.subheader("Unusual-usage detection")
level = st.sidebar.select_slider("Sensitivity", ["low", "medium", "high"], value="medium")
with st.sidebar.expander("Advanced thresholds"):
    z_thr = st.number_input("Robust z threshold", 0.5, 20.0, {"low": 5.0, "medium": 3.5, "high": 2.5}[level], 0.5,
                            key=f"z_{level}")
    min_dur = st.number_input("Minutes for 'unusual usage'", 1, 120, 3)
    sus_dur = st.number_input("Minutes for 'sustained high usage'", 1, 1440, 15)
    min_ex = st.number_input("Minimum excess (kW)", 0.0, 10.0, 0.3, 0.1)
try:
    cfg = AnomalyConfig(z_threshold=z_thr, min_duration=int(min_dur), sustained_duration=int(sus_dur),
                        min_excess_kw=min_ex).validate()
except ValueError as e:
    st.sidebar.error(str(e)); st.stop()

cut = meta["split_boundaries"][1]      # baseline learned strictly BEFORE the test period
try:
    base, sc, events = baseline_and_scores(str(data_path), _mtime(data_path), cut, tuple(sorted(vars(cfg).items())))
except ValueError as e:
    st.error(f"Could not learn a baseline: {e}"); st.stop()

st.sidebar.subheader("Replay time")
t_lo = sc.index[0] + timedelta(minutes=70)
t_hi = sc.index[-1] - timedelta(minutes=C.HORIZON_MIN)
ts = st.sidebar.slider("Pretend 'now' is ...", min_value=t_lo.to_pydatetime(), max_value=t_hi.to_pydatetime(),
                       value=t_hi.to_pydatetime(), step=timedelta(minutes=5), format="DD MMM YYYY HH:mm")
ts = pd.Timestamp(ts).floor("min")
st.sidebar.caption("The dashboard replays the held-out test period; it is not a live feed.")

tabs = st.tabs(["Overview", "Energy forecast", "Wastage & anomalies", "Cost estimation", "Model evaluation", "Data & settings"])

row = sc.loc[ts] if ts in sc.index else None
pred_wh, pred_err = None, None
try:
    pred_wh = predict_at(model, meta, df, ts)
except ValueError as e:
    pred_err = str(e)
actual_next = None
if preds is not None and ts in preds.index:
    actual_next = float(preds.loc[ts, "actual_wh"])

# ---- Overview
with tabs[0]:
    st.caption(f"Replay time: **{ts:%d %b %Y %H:%M}**  |  Source: {'DEMO sample' if use_demo else 'full dataset'}")
    c1, c2, c3, c4 = st.columns(4)
    now_kw = float(df.loc[ts, C.POWER_COL]) if pd.notna(df.loc[ts, C.POWER_COL]) else None
    c1.metric(f"Latest consumption ({LABEL['actual']})", f"{now_kw:.2f} kW" if now_kw is not None else "missing reading")
    c2.metric(f"Next 5 min energy ({LABEL['pred']})", f"{pred_wh:.1f} Wh" if pred_wh is not None else "n/a",
              help=f"Window {ts + timedelta(minutes=1):%H:%M}-{ts + timedelta(minutes=5):%H:%M}. {pred_err or ''}")
    if row is not None:
        c3.metric("Anomaly status", row["status"].replace("_", " "))
    if actual_next is not None:
        c4.metric("What actually happened (known in replay)", f"{actual_next:.1f} Wh")
    if row is not None:
        st.info(explain_point(row))
        if row["status"] != "normal" and row["status"] != "insufficient_data":
            fw = EC.forecast_vs_baseline(pred_wh, row["expected_kw"]) if pred_wh is not None else None
            if fw:
                st.markdown(f"**Estimated excess in the next 5 min** (prediction − baseline): {fw['excess_wh']:.1f} Wh "
                            f"≈ ₹{EC.cost_rs(fw['excess_wh'] / 1000, tariff):.3f} at ₹{tariff}/kWh  \n"
                            f"_Assumptions: model prediction {fw['predicted_wh']:.1f} Wh vs baseline estimate {fw['baseline_wh']:.1f} Wh; 5-minute horizon._")
    if meta["is_demo_sample_model"] is False and not meta["model_beats_best_baseline_on_validation"]:
        st.warning("On validation data the model did not beat the best simple baseline on MAE. See Model evaluation.")

# ---- Forecast
with tabs[1]:
    hours = st.slider("History to show (hours)", 1, 48, 6)
    w0 = ts - timedelta(hours=hours)
    seg = df.loc[w0:ts, C.POWER_COL]
    fig = go.Figure(go.Scatter(x=seg.index, y=seg.values, name="Measured power (kW)", mode="lines"))
    st.plotly_chart(fig_layout(fig, "Active power (kW, 1-min average)", "Measured consumption"), width="stretch")
    if preds is not None:
        p = preds.loc[w0:ts]
        if len(p):
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=p.index, y=p.actual_wh, name="Actual next-5-min energy", mode="lines"))
            fig.add_trace(go.Scatter(x=p.index, y=p.predicted_wh, name="Model prediction", mode="lines"))
            st.plotly_chart(fig_layout(fig, "Energy of the 5 minutes AFTER each time (Wh)",
                                       "Forecast vs actual (value at time t covers t+1 … t+5 min)"), width="stretch")
    st.caption("Target = Σ power(kW) over the next five 1-minute readings × 1000 / 60 → Wh. The current reading is not included.")

# ---- Anomalies
with tabs[2]:
    st.caption("Alerts mean *unusual compared with this household's own past behaviour* - possible wastage, not proven wastage.")
    w = sc.loc[ts - timedelta(hours=24):ts]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=w.index, y=w.observed_kw, name="Observed (5-min median, kW)"))
    fig.add_trace(go.Scatter(x=w.index, y=w.expected_kw, name="Learned normal (kW)", line=dict(dash="dash")))
    fig.add_trace(go.Scatter(x=w.index, y=w.expected_kw + cfg.z_threshold * w.scale_kw, name="Alert threshold",
                             line=dict(dash="dot", color="orange")))
    hot = w[w.status.isin(["unusual_usage", "sustained_high_usage"])]
    fig.add_trace(go.Scatter(x=hot.index, y=hot.observed_kw, mode="markers", name="Alert", marker=dict(color="red", size=5)))
    st.plotly_chart(fig_layout(fig, "Power (kW)", "Last 24 h: observed vs learned baseline"), width="stretch")
    st.subheader(f"Alert episodes in the test period ({len(events)})")
    if events.empty:
        st.success("No alert episodes with the current settings.")
    else:
        show = events[["start", "end", "duration_min", "type", "severity", "mean_observed_kw", "mean_expected_kw",
                       "deviation_pct", "excess_kwh"]].round(3)
        st.dataframe(show, width="stretch", height=260)
        i = st.number_input("Explain episode # (row index)", 0, len(events) - 1, 0)
        ex = explain_event(events.iloc[int(i)])
        st.markdown(f"#### {ex['title']} - severity **{ex['severity']}**")
        st.caption(f"Severity means: {ex['severity_meaning']} It is not a probability that energy was wasted.")
        for r in ex["reasons"]:
            st.markdown(f"- {r}")
        st.markdown("**Suggested actions**")
        for r in ex["recommendations"]:
            st.markdown(f"- {r}")

# ---- Cost
with tabs[3]:
    st.write(f"Tariff: **₹{tariff}/kWh** (edit in sidebar). All figures are *estimates*, not a bill.")
    hrs = st.slider("Hypothetical: current excess continues for (hours)", 0.25, 24.0, 2.0, 0.25)
    excess_w = float(row["excess_kw"] * 1000) if row is not None and pd.notna(row["excess_kw"]) else 0.0
    rows_ = []
    if pred_wh is not None and row is not None and pd.notna(row["expected_kw"]):
        fw = EC.forecast_vs_baseline(pred_wh, row["expected_kw"])
        rows_.append([LABEL["pred"] + " − " + LABEL["base"], "next 5 min", f"{fw['excess_wh'] / 1000:.4f}",
                      f"{EC.cost_rs(fw['excess_wh'] / 1000, tariff):.3f}", "prediction minus baseline energy for the same 5 min"])
    pj = EC.projected_excess(excess_w, hrs, tariff)
    rows_.append([LABEL["hyp"], f"{hrs} h", f"{pj['excess_kwh']:.4f}", f"{pj['estimated_cost_rs']:.3f}",
                  f"current excess {excess_w:.0f} W held constant (kWh = W × h / 1000)"])
    if not events.empty:
        e = events[events.end <= ts]
        if len(e):
            last = e.iloc[-1]
            rows_.append([LABEL["actual"] + " − " + LABEL["base"], f"{last.duration_min} min (last episode)",
                          f"{last.excess_kwh:.4f}", f"{EC.cost_rs(last.excess_kwh, tariff):.3f}",
                          "sum over each minute of (observed − baseline, ≥0) × 1/60 h"])
    st.table(pd.DataFrame(rows_, columns=["Type", "Horizon", "Excess energy (kWh)", "Est. cost (₹)", "Assumption"]))
    if excess_w == 0:
        st.info("Current usage is not above the learned baseline, so the hypothetical excess is 0.")

# ---- Evaluation
with tabs[4]:
    m = meta["metrics"]["test"]
    st.caption(f"Chronological hold-out test set ({meta['split_rows']['test']:,} rows) - used once, after model selection.")
    tbl = pd.DataFrame(m).T[["MAE_Wh", "RMSE_Wh", "R2", "mean_error_Wh"]].round(3)
    st.dataframe(tbl, width="stretch")
    sel = meta["selected_model"]
    bb = meta["best_baseline"]
    if m[sel]["MAE_Wh"] >= m[bb]["MAE_Wh"]:
        st.warning(f"On MAE the selected model ({m[sel]['MAE_Wh']:.2f} Wh) does NOT beat the simple baseline `{bb}` "
                   f"({m[bb]['MAE_Wh']:.2f} Wh). RMSE/R² may still favour the model - it is better on large errors.")
    else:
        st.success(f"Selected model improves MAE over the best baseline: {m[sel]['MAE_Wh']:.2f} vs {m[bb]['MAE_Wh']:.2f} Wh.")
    st.markdown("**MAE** = average absolute miss in Wh. **RMSE** penalises big misses more. **R²** = share of variation "
                "explained (1 is perfect, 0 = no better than predicting the average). A high R² alone does not prove a good model.")
    if preds is not None:
        s = preds.sample(min(len(preds), 8000), random_state=0)
        a, b = st.columns(2)
        f1 = go.Figure(go.Scattergl(x=s.actual_wh, y=s.predicted_wh, mode="markers", marker=dict(size=3, opacity=.35)))
        mx = float(max(s.actual_wh.max(), s.predicted_wh.max()))
        f1.add_trace(go.Scatter(x=[0, mx], y=[0, mx], name="perfect", line=dict(color="red", dash="dash")))
        f1.update_layout(xaxis_title="Actual (Wh)", yaxis_title="Predicted (Wh)", title="Actual vs predicted", height=380, showlegend=False)
        a.plotly_chart(f1, width="stretch")
        res = preds.predicted_wh - preds.actual_wh
        f2 = go.Figure(go.Histogram(x=res.clip(res.quantile(.001), res.quantile(.999)), nbinsx=80))
        f2.update_layout(xaxis_title="Residual = predicted − actual (Wh)", title="Residuals", height=380)
        b.plotly_chart(f2, width="stretch")
        h = error_by_hour(preds)
        f3 = go.Figure(go.Bar(x=h.index, y=h.MAE_Wh))
        f3.update_layout(xaxis_title="Hour of day", yaxis_title="MAE (Wh)", title="Error by hour", height=320)
        st.plotly_chart(f3, width="stretch")
    with st.expander("Limitations"):
        for l in meta["limitations"]:
            st.markdown(f"- {l}")

# ---- Data & settings
with tabs[5]:
    rpt_path = C.REPORTS_DIR / f"preprocessing_report{suffix}.json"
    rep = json.loads(rpt_path.read_text()) if rpt_path.exists() else {}
    a, b, c = st.columns(3)
    a.metric("Time range", f"{df.index[0]:%d %b %Y} → {df.index[-1]:%d %b %Y}")
    b.metric("Minutes on grid", f"{len(df):,}")
    c.metric("Missing minutes", f"{rep.get('missing_minutes_total', int(df[C.POWER_COL].isna().sum())):,}")
    if rep.get("coverage_warning"):
        st.warning(rep["coverage_warning"])
    st.json({k: rep[k] for k in ("raw_rows", "rows_dropped_bad_timestamp", "duplicate_timestamps_dropped",
                                   "missing_gap_count", "longest_missing_gap_minutes", "header") if k in rep})
    st.markdown("**Preprocessing decisions**")
    for d_ in rep.get("decisions", []):
        st.markdown(f"- {d_}")
    st.markdown("**Active settings**")
    st.json({"tariff_rs_per_kwh": tariff, "anomaly": vars(cfg), "model": meta["selected_model"],
             "baseline_learned_from": f"{df.index[0]} to {cut}", "severity_meaning": SEVERITY_MEANING})
    st.markdown("**Model target**: " + meta["target"])
