from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder


FEATURE_COLUMNS = [
    "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM",
    "month_sin", "month_cos", "doy_sin", "doy_cos", "weekday_sin", "weekday_cos"
]


def add_cyclic_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12.0)
    df["doy_sin"] = np.sin(2 * np.pi * df["dayofyear"] / 366.0)
    df["doy_cos"] = np.cos(2 * np.pi * df["dayofyear"] / 366.0)
    df["weekday_sin"] = np.sin(2 * np.pi * df["weekday"] / 7.0)
    df["weekday_cos"] = np.cos(2 * np.pi * df["weekday"] / 7.0)
    return df


def temporal_split(
    df: pd.DataFrame,
    train_end_date: str,
    valid_end_date: str,
    test_end_date: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    train = df[df["date"] <= pd.to_datetime(train_end_date)].copy()
    valid = df[(df["date"] > pd.to_datetime(train_end_date)) & (df["date"] <= pd.to_datetime(valid_end_date))].copy()
    test = df[(df["date"] > pd.to_datetime(valid_end_date)) & (df["date"] <= pd.to_datetime(test_end_date))].copy()
    return train, valid, test


def prepare_baseline_matrices(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
):
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    station_train = encoder.fit_transform(train_df[["station"]])
    station_valid = encoder.transform(valid_df[["station"]])
    station_test = encoder.transform(test_df[["station"]])

    x_train_num = train_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    x_valid_num = valid_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    x_test_num = test_df[FEATURE_COLUMNS].to_numpy(dtype=float)

    x_train = np.hstack([x_train_num, station_train])
    x_valid = np.hstack([x_valid_num, station_valid])
    x_test = np.hstack([x_test_num, station_test])

    y_train = train_df[target_col].to_numpy(dtype=float)
    y_valid = valid_df[target_col].to_numpy(dtype=float)
    y_test = test_df[target_col].to_numpy(dtype=float)

    return x_train, y_train, x_valid, y_valid, x_test, y_test, encoder


def prepare_bayesian_dataframe(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    cols = ["station", target_col] + FEATURE_COLUMNS + ["date"]
    out = df[cols].copy()
    out = out.dropna(subset=[target_col])
    return out
