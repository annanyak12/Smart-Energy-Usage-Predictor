"""Train and honestly evaluate the next-5-minute energy model.

Run:  python -m src.train_model            (full dataset from config)
      python -m src.train_model --demo     (demo sample - for testing the pipeline only)

Procedure
  1. Load + clean data, build features and target (see feature_engineering.py).
  2. Chronological split 70/15/15 with a purge gap. Test set is untouched until the end.
  3. Fit baselines and candidate models on TRAIN, compare on VALIDATION only.
  4. Pick the ML model with the lowest validation MAE.
  5. Report TEST metrics once, for the selected model and the baselines.
Everything is CPU scikit-learn (no GPU needed; see README).
"""
from __future__ import annotations

import argparse
import json
import platform
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from . import config as C
from . import data_preprocessing as dp
from .evaluate_model import regression_metrics, save_figures
from .feature_engineering import FEATURE_COLUMNS, chronological_split, make_dataset


def baseline_predictions(X: pd.DataFrame) -> dict[str, np.ndarray]:
    """Rules that need no training. 'Persistence' = current power continues for 5 minutes."""
    k = C.HORIZON_MIN * 1000 / 60
    return {
        "baseline_persistence_last_reading": (X["gap_now"].values * k),
        "baseline_recent_mean_5min": (X["gap_roll5_mean"].values * k),
        "baseline_recent_mean_15min": (X["gap_roll15_mean"].values * k),
    }


def train(df: pd.DataFrame, demo: bool = False, quick: bool = False) -> dict:
    t0 = time.time()
    X, y, info = make_dataset(df)
    sp = chronological_split(X.index)
    tr, va, te = sp["train"], sp["val"], sp["test"]
    if min(tr.sum(), va.sum(), te.sum()) < 500:
        raise dp.DataError("Not enough rows in one of the splits (need >= 500 each).")
    Xtr, ytr, Xva, yva, Xte, yte = X[tr], y[tr], X[va], y[va], X[te], y[te]
    print(f"Rows  train={len(Xtr):,}  val={len(Xva):,}  test={len(Xte):,}   (dropped incomplete: {info['dropped_incomplete_feature_or_target_window']:,})")

    results: dict = {"validation": {}, "test": {}}
    for name, p in baseline_predictions(Xva).items():
        results["validation"][name] = regression_metrics(yva, p)

    models: dict = {}
    # --- Random Forest (subsampled trees keep RAM/time reasonable on 16 GB)
    rf = RandomForestRegressor(
        n_estimators=60 if quick else 120, max_depth=16, min_samples_leaf=20, max_features=0.5,
        max_samples=0.3, n_jobs=-1, random_state=C.RANDOM_STATE)
    print("Fitting RandomForest ..."); rf.fit(Xtr, ytr); models["random_forest"] = rf

    # --- HistGradientBoosting. Early stopping chosen on the chronological validation set
    # (sklearn's built-in early stopping uses a RANDOM split, which would not respect time).
    max_iter = 150 if quick else 500
    hgb_probe = HistGradientBoostingRegressor(learning_rate=0.06, max_iter=max_iter, max_leaf_nodes=31,
                                              min_samples_leaf=50, l2_regularization=1.0,
                                              early_stopping=False, random_state=C.RANDOM_STATE)
    print("Fitting HistGradientBoosting ..."); hgb_probe.fit(Xtr, ytr)
    val_mae = [np.mean(np.abs(np.clip(p, 0, None) - yva.values)) for p in hgb_probe.staged_predict(Xva)]
    best_iter = int(np.argmin(val_mae)) + 1
    hgb = HistGradientBoostingRegressor(learning_rate=0.06, max_iter=best_iter, max_leaf_nodes=31,
                                        min_samples_leaf=50, l2_regularization=1.0,
                                        early_stopping=False, random_state=C.RANDOM_STATE).fit(Xtr, ytr)
    models["hist_gradient_boosting"] = hgb

    for name, m in models.items():
        results["validation"][name] = regression_metrics(yva, np.clip(m.predict(Xva), 0, None))

    best = min(models, key=lambda n: results["validation"][n]["MAE_Wh"])
    best_base = min((n for n in results["validation"] if n.startswith("baseline")),
                    key=lambda n: results["validation"][n]["MAE_Wh"])
    beats = results["validation"][best]["MAE_Wh"] < results["validation"][best_base]["MAE_Wh"]
    print(f"Selected (validation MAE): {best};  best baseline: {best_base};  model beats baseline: {beats}")

    # --- FINAL, one-time test evaluation
    pred = np.clip(models[best].predict(Xte), 0, None)
    results["test"][best] = regression_metrics(yte, pred)
    for name, p in baseline_predictions(Xte).items():
        results["test"][name] = regression_metrics(yte, p)

    pred_df = pd.DataFrame({"actual_wh": yte.values, "predicted_wh": pred}, index=Xte.index)
    for name, p in baseline_predictions(Xte).items():
        pred_df[name] = p
    suffix = "_demo" if demo else ""
    C.MODELS_DIR.mkdir(exist_ok=True); C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(C.REPORTS_DIR / f"test_predictions{suffix}.csv.gz", float_format="%.4f")
    figs = save_figures(pred_df, C.FIGURES_DIR / ("demo" if demo else "full"),
                        title_suffix=" (DEMO sample)" if demo else "")

    meta = {
        "created": pd.Timestamp.now().isoformat(timespec="seconds"),
        "is_demo_sample_model": demo,
        "selected_model": best,
        "model_file": f"model{suffix}.joblib",
        "feature_columns": FEATURE_COLUMNS,       # exact order used at fit time
        "target": "Energy (Wh) in the 5 minutes AFTER the prediction minute: sum(kW[t+1..t+5])*1000/60",
        "horizon_minutes": C.HORIZON_MIN,
        "data_time_range": [str(df.index[0]), str(df.index[-1])],
        "split_boundaries": [str(b) for b in sp["boundaries"]],
        "split_rows": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())},
        "data_info": info,
        "hgb_best_iteration": best_iter,
        "model_beats_best_baseline_on_validation": bool(beats),
        "best_baseline": best_base,
        "metrics": results,
        "limitations": [
            "Trained on one household only; not valid for other homes or for the DC fan prototype.",
            "Predicts a 5-minute total; very short spikes (kettle, oven) are inherently hard to predict.",
            "If the data covers fewer than 12 months, seasons are under-represented." if len(set(df.index.month)) < 12 else "",
        ],
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
        "train_seconds": round(time.time() - t0, 1),
    }
    meta["limitations"] = [l for l in meta["limitations"] if l]
    joblib.dump(models[best], C.MODELS_DIR / meta["model_file"], compress=3)
    (C.MODELS_DIR / f"model_metadata{suffix}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (C.REPORTS_DIR / f"metrics{suffix}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\nTEST SET (untouched until now):")
    print(pd.DataFrame(results["test"]).T[["MAE_Wh", "RMSE_Wh", "R2"]].round(3).to_string())
    print(f"\nSaved model -> {C.MODELS_DIR / meta['model_file']}\nFigures    -> {figs[0].parent}\nTime: {meta['train_seconds']}s")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--quick", action="store_true", help="smaller models, for a fast smoke test")
    ap.add_argument("--raw", help="path to dataset (overrides config)")
    a = ap.parse_args()
    if a.raw:
        import os
        os.environ["SEU_RAW_FILE"] = a.raw
    try:
        data = dp.run(demo=a.demo)
        train(data, demo=a.demo, quick=a.quick)
    except dp.DataError as e:
        raise SystemExit(f"\nDATA ERROR: {e}")
