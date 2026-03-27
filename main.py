from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import arviz as az

from src.utils.io_utils import load_config, ensure_dir
from src.data.download_data import download_uci_dataset, copy_sample_dataset
from src.data.preprocess import clean_hourly_data, impute_hourly_data, aggregate_to_daily, save_dataframe
from src.features.build_features import (
    add_cyclic_features,
    temporal_split,
    prepare_baseline_matrices,
    prepare_bayesian_dataframe,
)
from src.models.baseline import BaselineRegressor
from src.models.bayesian_model import BayesianAirQualityModel
from src.evaluation.metrics import regression_metrics, interval_metrics
from src.visualization.plots import plot_predictions_with_intervals, plot_uncertainty_by_station


def subsample_for_bayesian(train_df: pd.DataFrame, sample_rows: int, seed: int) -> pd.DataFrame:
    if len(train_df) <= sample_rows:
        return train_df.copy()
    per_station = max(1, int(sample_rows / train_df["station"].nunique()))
    return (
        train_df.groupby("station", group_keys=False)
        .apply(lambda x: x.sample(min(len(x), per_station), random_state=seed))
        .reset_index(drop=True)
    )


def prepare_raw_data(cfg: dict, use_sample_data: bool = False) -> None:
    raw_dir = Path(cfg["data"]["raw_dir"])
    sample_dir = raw_dir / "sample_uci_format"

    if use_sample_data:
        copy_sample_dataset(sample_dir, raw_dir)
        return

    try:
        download_uci_dataset(cfg["data"]["uci_zip_url"], raw_dir)
    except Exception as exc:
        print(f"Real dataset download failed: {exc}")
        print("Falling back to bundled sample dataset for a runnable demo.")
        copy_sample_dataset(sample_dir, raw_dir)


def run_pipeline(config_path: str = "config/config.yaml", use_sample_data: bool = False):
    cfg = load_config(config_path)
    seed = cfg["project"]["random_seed"]
    np.random.seed(seed)

    ensure_dir(cfg["data"]["raw_dir"])
    ensure_dir(cfg["data"]["processed_dir"])
    ensure_dir(cfg["outputs"]["metrics_dir"])
    ensure_dir(cfg["outputs"]["plots_dir"])

    print("[1/7] Preparing raw data...")
    prepare_raw_data(cfg, use_sample_data=use_sample_data)

    print("[2/7] Cleaning hourly data...")
    hourly = clean_hourly_data(cfg["data"]["raw_dir"])
    hourly = impute_hourly_data(hourly)
    save_dataframe(hourly, cfg["data"]["output_full_csv"])

    print("[3/7] Aggregating to daily data...")
    daily = aggregate_to_daily(hourly)
    daily = add_cyclic_features(daily)
    daily = daily.dropna(subset=[cfg["modeling"]["target"]]).copy()
    save_dataframe(daily, cfg["data"]["output_daily_csv"])

    print("[4/7] Temporal split...")
    train_df, valid_df, test_df = temporal_split(
        daily,
        cfg["modeling"]["train_end_date"],
        cfg["modeling"]["valid_end_date"],
        cfg["modeling"]["test_end_date"],
    )

    print("[5/7] Fitting baseline...")
    x_train, y_train, x_valid, y_valid, x_test, y_test, _ = prepare_baseline_matrices(
        train_df, valid_df, test_df, cfg["modeling"]["target"]
    )
    baseline = BaselineRegressor(random_state=seed).fit(x_train, y_train)
    baseline_valid_pred = baseline.predict(x_valid)
    baseline_metrics = {
        "valid": regression_metrics(y_valid, baseline_valid_pred),
        "test": regression_metrics(y_test, baseline.predict(x_test)),
    }

    print("[6/7] Fitting Bayesian model...")
    bayes_train = prepare_bayesian_dataframe(train_df, cfg["modeling"]["target"])
    bayes_test = prepare_bayesian_dataframe(test_df, cfg["modeling"]["target"])
    bayes_train_small = subsample_for_bayesian(
        bayes_train,
        cfg["modeling"]["bayesian_sample_rows"],
        seed,
    )

    bayes_model = BayesianAirQualityModel(
        draws=cfg["modeling"]["posterior_draws"],
        tune=cfg["modeling"]["posterior_tune"],
        chains=cfg["modeling"]["posterior_chains"],
        target_accept=cfg["modeling"]["posterior_target_accept"],
        random_seed=seed,
    )
    outputs = bayes_model.fit(bayes_train_small)
    bayes_test_pred = bayes_model.predict(bayes_test, hdi_prob=0.90)

    bayes_reg_metrics = regression_metrics(bayes_test_pred["PM2.5"], bayes_test_pred["pred_mean"])
    bayes_int_metrics = interval_metrics(
        bayes_test_pred["PM2.5"], bayes_test_pred["pred_lower"], bayes_test_pred["pred_upper"]
    )
    bayes_metrics = {"test": {**bayes_reg_metrics, **bayes_int_metrics}}

    print("[7/7] Saving metrics and plots...")
    results_dir = Path(cfg["outputs"]["metrics_dir"])
    plots_dir = Path(cfg["outputs"]["plots_dir"])

    (results_dir / "baseline_metrics.json").write_text(json.dumps(baseline_metrics, indent=2), encoding="utf-8")
    (results_dir / "bayesian_metrics.json").write_text(json.dumps(bayes_metrics, indent=2), encoding="utf-8")
    bayes_test_pred.to_csv(results_dir / "bayesian_test_predictions.csv", index=False)

    posterior_summary = az.summary(outputs.trace, var_names=["alpha", "beta", "sigma", "sigma_station", "nu"])
    posterior_summary.to_csv(results_dir / "bayesian_posterior_summary.csv")

    station_example = bayes_test_pred["station"].iloc[0]
    plot_predictions_with_intervals(bayes_test_pred, plots_dir / "bayesian_predictions_example.png", station=station_example)
    plot_uncertainty_by_station(bayes_test_pred, plots_dir / "uncertainty_by_station.png")

    print("Done.")
    print("Baseline metrics:")
    print(json.dumps(baseline_metrics, indent=2))
    print("Bayesian metrics:")
    print(json.dumps(bayes_metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--run-all", action="store_true")
    parser.add_argument("--use-sample-data", action="store_true")
    parser.add_argument("--download-real-data", action="store_true")
    args = parser.parse_args()

    if args.download_real_data:
        cfg = load_config(args.config)
        ensure_dir(cfg["data"]["raw_dir"])
        download_uci_dataset(cfg["data"]["uci_zip_url"], cfg["data"]["raw_dir"])
        print("Official dataset downloaded to data/raw")
    elif args.run_all:
        run_pipeline(args.config, use_sample_data=args.use_sample_data)
    else:
        print("Examples:")
        print("  python main.py --download-real-data")
        print("  python main.py --run-all --use-sample-data")
        print("  python main.py --run-all")
