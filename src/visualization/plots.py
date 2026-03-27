from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def plot_predictions_with_intervals(pred_df: pd.DataFrame, output_path: str | Path, station: str | None = None):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pred_df.copy().sort_values("date")
    if station is not None:
        df = df[df["station"] == station].copy()

    plt.figure(figsize=(12, 5))
    plt.plot(df["date"], df["PM2.5"], label="Observed")
    plt.plot(df["date"], df["pred_mean"], label="Predicted")
    plt.fill_between(df["date"], df["pred_lower"], df["pred_upper"], alpha=0.25, label="90% interval")
    plt.xlabel("Date")
    plt.ylabel("PM2.5")
    plt.title(f"Bayesian PM2.5 prediction{' - ' + station if station else ''}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_uncertainty_by_station(pred_df: pd.DataFrame, output_path: str | Path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    summary = (
        pred_df.groupby("station", as_index=False)["uncertainty_width"]
        .mean()
        .sort_values("uncertainty_width", ascending=False)
    )

    plt.figure(figsize=(10, 5))
    plt.bar(summary["station"], summary["uncertainty_width"])
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Average predictive interval width")
    plt.title("Average uncertainty by station")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
