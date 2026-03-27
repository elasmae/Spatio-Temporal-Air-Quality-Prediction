from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingRegressor


class BaselineRegressor:
    def __init__(self, random_state: int = 42):
        self.model = HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_depth=8,
            max_iter=500,
            min_samples_leaf=20,
            l2_regularization=0.1,
            random_state=random_state,
        )

    def fit(self, x_train, y_train):
        self.model.fit(x_train, y_train)
        return self

    def predict(self, x):
        return self.model.predict(x)
