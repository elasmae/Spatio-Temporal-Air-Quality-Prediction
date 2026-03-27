from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": rmse, "mae": mae, "r2": r2}


def interval_metrics(y_true, lower, upper) -> dict:
    y_true = np.asarray(y_true)
    lower = np.asarray(lower)
    upper = np.asarray(upper)
    coverage = float(np.mean((y_true >= lower) & (y_true <= upper)))
    avg_width = float(np.mean(upper - lower))
    return {"coverage": coverage, "avg_interval_width": avg_width}
