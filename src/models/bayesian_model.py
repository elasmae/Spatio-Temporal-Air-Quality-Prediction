from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
import pymc as pm
import arviz as az

from src.features.build_features import FEATURE_COLUMNS


@dataclass
class BayesianOutputs:
    model: pm.Model
    trace: az.InferenceData
    station_lookup: dict[str, int]
    feature_means: np.ndarray
    feature_stds: np.ndarray


class BayesianAirQualityModel:
    def __init__(
        self,
        draws: int = 1000,
        tune: int = 1000,
        chains: int = 2,
        target_accept: float = 0.9,
        random_seed: int = 42,
    ):
        self.draws = draws
        self.tune = tune
        self.chains = chains
        self.target_accept = target_accept
        self.random_seed = random_seed
        self.outputs: BayesianOutputs | None = None

    def _prepare_design(self, df: pd.DataFrame):
        df = df.copy()
        stations = sorted(df["station"].unique())
        station_lookup = {s: i for i, s in enumerate(stations)}
        station_idx = df["station"].map(station_lookup).to_numpy(dtype=int)

        X = df[FEATURE_COLUMNS].to_numpy(dtype=float)
        means = X.mean(axis=0)
        stds = X.std(axis=0)
        stds = np.where(stds == 0, 1.0, stds)
        Xs = (X - means) / stds
        y = df["PM2.5"].to_numpy(dtype=float)
        return Xs, y, station_idx, station_lookup, means, stds

    def fit(self, train_df: pd.DataFrame) -> BayesianOutputs:
        Xs, y, station_idx, station_lookup, means, stds = self._prepare_design(train_df)
        n_obs, n_features = Xs.shape
        n_stations = len(station_lookup)

        coords = {
            "obs_id": np.arange(n_obs),
            "feature": FEATURE_COLUMNS,
            "station": np.arange(n_stations),
        }

        with pm.Model(coords=coords) as model:
            X_data = pm.Data("X_data", Xs, dims=("obs_id", "feature"))
            station_data = pm.Data("station_idx", station_idx, dims="obs_id")

            alpha = pm.Normal("alpha", mu=0.0, sigma=20.0)
            beta = pm.Normal("beta", mu=0.0, sigma=2.0, dims="feature")

            sigma_station = pm.HalfNormal("sigma_station", sigma=10.0)
            station_offset = pm.Normal("station_offset", mu=0.0, sigma=1.0, dims="station")
            station_effect = pm.Deterministic(
                "station_effect", station_offset * sigma_station, dims="station"
            )

            sigma = pm.HalfNormal("sigma", sigma=20.0)
            nu = pm.Exponential("nu", 1 / 10) + 2

            mu = alpha + pm.math.sum(X_data * beta, axis=1) + station_effect[station_data]
            pm.StudentT("y_obs", nu=nu, mu=mu, sigma=sigma, observed=y, dims="obs_id")

            trace = pm.sample(
                draws=self.draws,
                tune=self.tune,
                chains=self.chains,
                target_accept=self.target_accept,
                random_seed=self.random_seed,
                progressbar=True,
            )

        self.outputs = BayesianOutputs(
            model=model,
            trace=trace,
            station_lookup=station_lookup,
            feature_means=means,
            feature_stds=stds,
        )
        return self.outputs

    def predict(self, df: pd.DataFrame, hdi_prob: float = 0.9) -> pd.DataFrame:
        if self.outputs is None:
            raise RuntimeError("Model must be fitted before prediction.")

        out = self.outputs
        X = df[FEATURE_COLUMNS].to_numpy(dtype=float)
        Xs = (X - out.feature_means) / out.feature_stds
        beta = out.trace.posterior["beta"].stack(sample=("chain", "draw")).values
        alpha = out.trace.posterior["alpha"].stack(sample=("chain", "draw")).values
        station_effect = out.trace.posterior["station_effect"].stack(sample=("chain", "draw")).values

        station_idx = df["station"].map(lambda s: out.station_lookup.get(s, -1)).to_numpy()
        unknown_mask = station_idx < 0
        station_idx_safe = station_idx.copy()
        station_idx_safe[unknown_mask] = 0

        linear = alpha[None, :] + Xs @ beta
        station_term = station_effect[station_idx_safe, :]
        linear = linear + station_term
        if unknown_mask.any():
            linear[unknown_mask, :] = alpha[None, :] + Xs[unknown_mask] @ beta

        mean_pred = linear.mean(axis=1)
        lower = np.quantile(linear, (1 - hdi_prob) / 2, axis=1)
        upper = np.quantile(linear, 1 - (1 - hdi_prob) / 2, axis=1)

        pred_df = df[["date", "station", "PM2.5"]].copy()
        pred_df["pred_mean"] = mean_pred
        pred_df["pred_lower"] = lower
        pred_df["pred_upper"] = upper
        pred_df["uncertainty_width"] = upper - lower
        return pred_df
