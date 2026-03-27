from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np


EXPECTED_COLUMNS = [
    "year", "month", "day", "hour", "PM2.5", "PM10", "SO2", "NO2", "CO", "O3",
    "TEMP", "PRES", "DEWP", "RAIN", "wd", "WSPM", "station"
]


def _load_all_station_csvs(raw_dir: str | Path) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    csv_files = list(raw_dir.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}")

    frames = []
    for csv_path in csv_files:
        df = pd.read_csv(csv_path)
        available_cols = [c for c in EXPECTED_COLUMNS if c in df.columns]
        if len(available_cols) < 10:
            continue
        frames.append(df)

    if not frames:
        raise ValueError("No valid station CSVs found after filtering.")

    data = pd.concat(frames, ignore_index=True)
    return data


def clean_hourly_data(raw_dir: str | Path) -> pd.DataFrame:
    df = _load_all_station_csvs(raw_dir)

    numeric_cols = [
        "PM2.5", "PM10", "SO2", "NO2", "CO", "O3",
        "TEMP", "PRES", "DEWP", "RAIN", "WSPM"
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["datetime"] = pd.to_datetime(
        df[["year", "month", "day", "hour"]], errors="coerce"
    )
    df = df.dropna(subset=["datetime", "station"]).copy()
    df["station"] = df["station"].astype(str)
    df["wd"] = df["wd"].astype(str).replace({"nan": np.nan})
    df = df.sort_values(["station", "datetime"]).reset_index(drop=True)
    return df


def impute_hourly_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    num_cols = [
        "PM2.5", "PM10", "SO2", "NO2", "CO", "O3",
        "TEMP", "PRES", "DEWP", "RAIN", "WSPM"
    ]
    existing_num_cols = [c for c in num_cols if c in df.columns]

    # Station-wise time interpolation, then station median fallback.
    for col in existing_num_cols:
        df[col] = (
            df.groupby("station", group_keys=False)[col]
            .apply(lambda s: s.interpolate(method="linear", limit_direction="both"))
        )
        station_medians = df.groupby("station")[col].transform("median")
        df[col] = df[col].fillna(station_medians)
        df[col] = df[col].fillna(df[col].median())

    # Wind direction categorical imputation.
    if "wd" in df.columns:
        mode_per_station = df.groupby("station")["wd"].transform(
            lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan
        )
        df["wd"] = df["wd"].fillna(mode_per_station)
        df["wd"] = df["wd"].fillna("Unknown")

    return df


def aggregate_to_daily(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = df["datetime"].dt.floor("D")

    numeric_cols = [
        "PM2.5", "PM10", "SO2", "NO2", "CO", "O3",
        "TEMP", "PRES", "DEWP", "RAIN", "WSPM"
    ]
    agg_map = {col: "mean" for col in numeric_cols if col in df.columns}

    daily = (
        df.groupby(["station", "date"], as_index=False)
        .agg(agg_map)
        .sort_values(["station", "date"])
        .reset_index(drop=True)
    )

    daily["year"] = daily["date"].dt.year
    daily["month"] = daily["date"].dt.month
    daily["dayofyear"] = daily["date"].dt.dayofyear
    daily["weekday"] = daily["date"].dt.weekday
    return daily


def save_dataframe(df: pd.DataFrame, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
