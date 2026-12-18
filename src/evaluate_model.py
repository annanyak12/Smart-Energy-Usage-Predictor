"""Metrics and diagnostic figures for the forecasting model."""
from __future__ import annotations

import numpy as np
import pandas as pd


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype="float64")
    y_pred = np.asarray(y_pred, dtype="float64")
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and the same length.")
    err = y_pred - y_true
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "MAE_Wh": float(np.mean(np.abs(err))),
        "RMSE_Wh": float(np.sqrt(np.mean(err ** 2))),
        "R2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "mean_error_Wh": float(err.mean()),      # >0 = over-prediction on average
        "n": int(y_true.size),
    }


def error_by_hour(pred_df: pd.DataFrame, pred_col: str = "predicted_wh") -> pd.DataFrame:
    d = pred_df.copy()
    d["abs_err"] = (d[pred_col] - d["actual_wh"]).abs()
    return d.groupby(d.index.hour).agg(MAE_Wh=("abs_err", "mean"), mean_actual_Wh=("actual_wh", "mean"))


def save_figures(pred_df: pd.DataFrame, out_dir, pred_col: str = "predicted_wh", title_suffix: str = "") -> list:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    res = pred_df[pred_col] - pred_df["actual_wh"]

    fig, ax = plt.subplots(figsize=(6, 5))
    s = pred_df.sample(min(len(pred_df), 20000), random_state=0)
    ax.scatter(s["actual_wh"], s[pred_col], s=4, alpha=0.25)
    m = float(max(s["actual_wh"].max(), s[pred_col].max()))
    ax.plot([0, m], [0, m], "r--", lw=1, label="perfect prediction")
    ax.set(xlabel="Actual energy, next 5 min (Wh)", ylabel="Predicted (Wh)",
           title="Actual vs predicted - test set" + title_suffix)
    ax.legend()
    p = out_dir / "actual_vs_predicted.png"; fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig); paths.append(p)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(res.clip(res.quantile(.001), res.quantile(.999)), bins=80)
    ax.axvline(0, color="r", lw=1)
    ax.set(xlabel="Residual = predicted - actual (Wh)", ylabel="Count", title="Residuals - test set" + title_suffix)
    p = out_dir / "residuals.png"; fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig); paths.append(p)

    h = error_by_hour(pred_df, pred_col)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(h.index, h["MAE_Wh"])
    ax.set(xlabel="Hour of day", ylabel="MAE (Wh)", title="Error by hour of day - test set" + title_suffix)
    p = out_dir / "error_by_hour.png"; fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig); paths.append(p)
    return paths
