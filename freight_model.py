"""Freight rate model: a daily market level plus a per-load price shape.

    log(rate per mile) = level(date, market, equipment) + shape(load)

* ``level`` is a small linear model on the market index (daily mean plus the
  load's own deviation), a time trend and a quarter-end ramp per equipment type.  It is linear on purpose: the
  final predictions are for dates after the training window, and a tree model
  cannot extrapolate a trend.
* ``shape(load)`` is a gradient-boosted model of how a load's rate per mile
  differs from that day's average: distance, equipment, weight and geography.

``quote_signal`` is deliberately not used: in the labelled data it tracks the
rate itself, in validation.csv its distribution is different and shows no such
relationship (see ``validate.py``, input drift check, and the report).
Excluding it is the conservative response to that drift.

The rate model is deterministic: fixed seed, a fixed number of boosting
iterations, no early stopping and no row sampling.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

# Labels with a rate per mile outside this band are not used for training, and
# metrics are reported both on all rows and on rows inside the band.
RPM_MIN, RPM_MAX = 1.0, 5.0
# After a first fit, training rows whose log rate is further than this from the
# fit are also dropped and the model is refitted (see FreightRateModel.fit).
RESIDUAL_LIMIT = 0.3
QUARTER_END_MONTHS = (3, 6, 9, 12)
SHAPE_FEATURES = [
    "distance",
    "equipment_code",
    "weight",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
]
EQUIPMENT_CODES = {"Dry Van": 0, "Flatbed": 1, "Reefer": 2}
RAMP_FEATURES = ["ramp_dry_van", "ramp_flatbed", "ramp_reefer"]
LEVEL_FEATURES = ["market_day", "market_dev", "days", *RAMP_FEATURES]


def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"])


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    """One (lat, lon) per city, taken from every file that carries coordinates."""
    parts = []
    for frame in frames:
        for side in ("pickup", "delivery"):
            cols = [side, f"{side}_lat", f"{side}_lon"]
            if set(cols) <= set(frame.columns):
                parts.append(frame[cols].set_axis(["city", "lat", "lon"], axis=1))
    return pd.concat(parts).dropna().groupby("city")[["lat", "lon"]].first()


def daily_market_index(*frames: pd.DataFrame) -> pd.Series:
    """Mean market index per date.

    Per-load values are a daily number plus a small per-load deviation (sd about
    0.025). The model uses both: the daily mean, which also stands in for
    missing values, and each load's deviation from it.
    """
    parts = [f[["date", "market_index"]] for f in frames if "market_index" in f.columns]
    return pd.concat(parts).groupby("date")["market_index"].mean()


def prepare(
    frame: pd.DataFrame,
    market_by_date: pd.Series,
    coords: pd.DataFrame,
    origin: pd.Timestamp,
) -> pd.DataFrame:
    """Clean one file and add the model features. Works with or without labels."""
    out = frame.copy()

    # Weight: about 0.6% of rows carry a flipped sign; the magnitudes are normal.
    out["weight"] = pd.to_numeric(out["weight"], errors="coerce").abs()
    # Missing weights stay missing: the boosted model handles NaN natively.

    # Coordinates are constant per city, so files without them get a lookup.
    for side in ("pickup", "delivery"):
        for axis in ("lat", "lon"):
            col = f"{side}_{axis}"
            looked_up = out[side].map(coords[axis])
            out[col] = out[col].fillna(looked_up) if col in out.columns else looked_up

    out["equipment_code"] = out["equipment"].map(EQUIPMENT_CODES).astype(float)

    # Market index: the daily mean, plus this load's deviation from it (0 when
    # the load has no value). A date with no observation uses the last earlier
    # day; it never looks forward.
    market = market_by_date.sort_index()
    out["market_day"] = out["date"].map(market)
    if out["market_day"].isna().any():
        filled = market.reindex(market.index.union(out["date"].unique())).ffill()
        out["market_day"] = out["market_day"].fillna(out["date"].map(filled))
        if out["market_day"].isna().any():
            raise ValueError("no market_index on or before some of the dates to predict")
    if "market_index" in out.columns:
        out["market_dev"] = (out["market_index"] - out["market_day"]).fillna(0.0)
    else:
        out["market_dev"] = 0.0

    # Diagnostic only, never a model input: the load's quote signal against the
    # same day's median. Used by the input drift check in validate.py.
    if "quote_signal" in out.columns:
        out["quote_dev"] = out["quote_signal"] - out.groupby("date")["quote_signal"].transform("median")

    out["days"] = (out["date"] - origin).dt.days.astype(float)
    # Ramp: day / days-in-month during the last month of a quarter (so 1/31 on
    # the 1st and 1.0 on the last day), 0 in every other month. One column per
    # equipment type, because the climb differs by equipment.
    month_fraction = out["date"].dt.day / out["date"].dt.days_in_month
    out["quarter_end_ramp"] = np.where(
        out["date"].dt.month.isin(QUARTER_END_MONTHS), month_fraction, 0.0
    )
    for column, code in zip(RAMP_FEATURES, EQUIPMENT_CODES.values()):
        out[column] = out["quarter_end_ramp"] * (out["equipment_code"] == code)

    if "posted_rate" in out.columns:
        out["rpm"] = out["posted_rate"] / out["distance"]
        out["label_ok"] = out["rpm"].between(RPM_MIN, RPM_MAX)
        out["log_rpm"] = np.log(out["rpm"])
    return out


@dataclass
class FreightRateModel:
    shape_iterations: int = 500
    level_features: list[str] = field(default_factory=lambda: list(LEVEL_FEATURES))
    shape_features: list[str] = field(default_factory=lambda: list(SHAPE_FEATURES))
    rows_kept: pd.Index | None = field(default=None, repr=False)
    level_coef: np.ndarray | None = None
    shape_model: HistGradientBoostingRegressor | None = None
    level_table: pd.DataFrame | None = field(default=None, repr=False)
    rows_used: int = 0

    def _new_shape_model(self) -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(
            max_iter=self.shape_iterations,
            early_stopping=False,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=40,
            l2_regularization=1.0,
            categorical_features=[self.shape_features.index("equipment_code")],
            random_state=0,
        )

    def _design(self, frame: pd.DataFrame) -> np.ndarray:
        return np.column_stack([np.ones(len(frame)), frame[self.level_features].to_numpy()])

    def _fit_once(self, train: pd.DataFrame) -> None:
        # 1. Shape: each load against its own day's mean log rate per mile.
        day_mean = train.groupby("date")["log_rpm"].transform("mean")
        self.shape_model = self._new_shape_model().fit(
            train[self.shape_features], train["log_rpm"] - day_mean
        )
        # 2. Level: what is left once the load mix is accounted for, fitted per load.
        mix_adjusted = train["log_rpm"] - self.shape_model.predict(train[self.shape_features])
        self.level_coef, *_ = np.linalg.lstsq(self._design(train), mix_adjusted.to_numpy(), rcond=None)
        self.level_table = pd.DataFrame(
            {"level": mix_adjusted, "level_fit": self._design(train) @ self.level_coef, "date": train["date"]}
        ).groupby("date").mean()
        self.rows_used = len(train)
        self.rows_kept = train.index

    def fit(self, prepared: pd.DataFrame) -> "FreightRateModel":
        train = prepared[prepared["label_ok"]]
        self._fit_once(train)
        # Second pass: a few anomalous labels sit inside the rate-per-mile band.
        # Drop training rows far from the first fit and fit again.
        residual = train["log_rpm"] - self.predict_log_rpm(train)
        self._fit_once(train[residual.abs() <= RESIDUAL_LIMIT])
        return self

    def predict_level(self, prepared: pd.DataFrame) -> np.ndarray:
        return self._design(prepared) @ self.level_coef

    def predict_log_rpm(self, prepared: pd.DataFrame) -> np.ndarray:
        return self.predict_level(prepared) + self.shape_model.predict(prepared[self.shape_features])

    def predict(self, prepared: pd.DataFrame) -> np.ndarray:
        """Predicted rate in dollars."""
        return np.exp(self.predict_log_rpm(prepared)) * prepared["distance"].to_numpy()


def error_metrics(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    error = actual.to_numpy() - predicted
    return {
        "rows": int(len(actual)),
        "MAE": float(np.abs(error).mean()),
        "RMSE": float(np.sqrt((error**2).mean())),
        "MAPE_pct": float((np.abs(error) / actual.to_numpy()).mean() * 100),
        "bias_pct": float((predicted.sum() / actual.sum() - 1) * 100),
    }
