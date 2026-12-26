"""Validation on the labelled development data (data/train_test.csv).

Three questions:

1. Forward in time. The final predictions are for November and December, the
   two months after the labelled data ends, so every fold trains on the past
   and tests on the next two months.
2. Unseen cities. Eight cities in validation.csv never appear in the labelled
   data, so a second split holds out whole cities.
3. Do the inputs behave the same in validation.csv as in the labelled data?
   A classifier tries to tell the two files apart. This is what shows that
   quote_signal cannot be trusted.

Run:  python validate.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import cross_val_score

from freight_model import (
    FreightRateModel,
    LEVEL_FEATURES,
    SHAPE_FEATURES,
    city_coordinates,
    daily_market_index,
    error_metrics,
    load_csv,
    prepare,
)

DATA = Path("data")
OUT = Path("outputs")
# The submitted level model with one ingredient removed or simplified at a time.
LEVEL_ABLATIONS = {
    "ablation: no time trend": ["market_day", "market_dev", "ramp_dry_van", "ramp_flatbed", "ramp_reefer"],
    "ablation: no quarter-end ramp": ["market_day", "market_dev", "days"],
    "ablation: one ramp for all equipment": ["market_day", "market_dev", "days", "quarter_end_ramp"],
    "ablation: daily market mean only": ["market_day", "days", "ramp_dry_van", "ramp_flatbed", "ramp_reefer"],
}
FORWARD_FOLDS = [
    ("2025-05-01", "2025-07-01"),
    ("2025-07-01", "2025-09-01"),
    ("2025-09-01", "2025-11-01"),
]


def report(name: str, test: pd.DataFrame, predicted: np.ndarray) -> dict:
    clean = test["label_ok"].to_numpy()
    row = {
        "model": name,
        "all": error_metrics(test["posted_rate"], predicted),
        "clean": error_metrics(test.loc[clean, "posted_rate"], predicted[clean]),
    }
    a, c = row["all"], row["clean"]
    print(
        f"  {name:<34} all rows: MAE {a['MAE']:7.1f}  RMSE {a['RMSE']:7.1f}  MAPE {a['MAPE_pct']:5.2f}%"
        f" | in-band rows: MAE {c['MAE']:6.1f}  MAPE {c['MAPE_pct']:5.2f}%  bias {c['bias_pct']:+5.2f}%"
    )
    return row


def baseline_lane_median(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Median rate per mile of the equipment type, times distance."""
    ok = train[train["label_ok"]]
    by_equipment = ok.groupby("equipment")["rpm"].median()
    return test["equipment"].map(by_equipment).to_numpy() * test["distance"].to_numpy()


def baseline_single_gbm(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """One boosted model on the raw columns, the obvious first attempt."""
    features = [
        "distance", "equipment_code", "weight", "pickup_lat", "pickup_lon",
        "delivery_lat", "delivery_lon", "market_index", "month", "day",
    ]

    def add(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.assign(month=frame["date"].dt.month, day=frame["date"].dt.day)

    ok = add(train[train["label_ok"]])
    model = HistGradientBoostingRegressor(
        max_iter=500, early_stopping=False, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
        l2_regularization=1.0, categorical_features=[1], random_state=0,
    ).fit(ok[features], ok["log_rpm"])
    return np.exp(model.predict(add(test)[features])) * test["distance"].to_numpy()


def with_quote_signal(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """The submitted model with the relative quote signal added to the shape features.

    Same two-pass fitting procedure, so the only difference is the extra feature.
    """
    return FreightRateModel(shape_features=SHAPE_FEATURES + ["quote_dev"]).fit(train).predict(test)


def input_drift_check(train: pd.DataFrame, valid: pd.DataFrame) -> dict:
    """Can a classifier tell labelled rows from validation rows? AUC 0.5 means no."""
    both = pd.concat([train.assign(is_validation=0), valid.assign(is_validation=1)], ignore_index=True)
    both["market_noise"] = both["market_index"] - both["market_day"]
    feature_sets = {
        "distance, equipment, weight": ["distance", "equipment_code", "weight"],
        "+ per-load market index noise": ["distance", "equipment_code", "weight", "market_noise"],
        "+ quote signal vs same-day median": ["distance", "equipment_code", "weight", "quote_dev"],
    }
    out = {"auc": {}, "quote_spread_by_distance": {}}
    print("\nInput drift check: labelled data against validation.csv")
    for name, features in feature_sets.items():
        auc = cross_val_score(
            HistGradientBoostingClassifier(max_iter=150, random_state=0),
            both[features], both["is_validation"], cv=3, scoring="roc_auc",
        ).mean()
        out["auc"][name] = float(auc)
        print(f"  {name:<36} AUC {auc:.3f}")
    bands = [0, 300, 600, 1200, 4000]
    print("  Spread (sd) of quote signal around the same-day median, by distance band")
    for label, frame in (("labelled", train), ("validation", valid)):
        spread = frame.groupby(pd.cut(frame["distance"], bands), observed=True)["quote_dev"].std()
        out["quote_spread_by_distance"][label] = {str(k): float(v) for k, v in spread.items()}
        print(f"    {label:<11}" + "  ".join(f"{k}: {v:.3f}" for k, v in spread.items()))
    # Per-load relationship, on the rows the model trains on (anomalous rates removed).
    kept = train.loc[FreightRateModel().fit(train).rows_kept]
    per_load = kept.groupby(kept["date"].dt.month).apply(lambda g: g["quote_signal"].corr(g["rpm"]))
    out["quote_vs_rate_per_load_corr_by_month"] = {int(k): float(v) for k, v in per_load.items()}
    print(f"  Labelled data, {len(kept):,} training rows: per-load correlation of quote signal with rate per mile, by month")
    print("    " + "  ".join(f"{k}: {v:+.3f}" for k, v in per_load.items()))
    all_rows = train.groupby(train["date"].dt.month).apply(lambda g: g["quote_signal"].corr(g["rpm"]))
    print("  Same, on all labelled rows including anomalous rates")
    print("    " + "  ".join(f"{k}: {v:+.3f}" for k, v in all_rows.items()))
    clean = train[train["label_ok"]]
    daily = clean.groupby("date").agg(quote=("quote_signal", "median"), log_rpm=("log_rpm", "mean"))
    monthly = daily.groupby(daily.index.month).apply(lambda g: g["quote"].corr(g["log_rpm"]))
    out["quote_vs_rate_corr_by_month"] = {int(k): float(v) for k, v in monthly.items()}
    print("  Labelled data: correlation of daily median quote signal with the daily rate, by month")
    print("    " + "  ".join(f"{k}: {v:+.2f}" for k, v in monthly.items()))
    return out


def main() -> None:
    raw = load_csv(DATA / "train_test.csv")
    coords = city_coordinates(raw)
    data = prepare(raw, daily_market_index(raw), coords, raw["date"].min())
    results: dict = {"forward": [], "city_holdout": [], "city_and_time_holdout": []}

    print("Forward-in-time folds (train on the past, test on the next two months)")
    for cut, end in FORWARD_FOLDS:
        train = data[data["date"] < cut]
        test = data[(data["date"] >= cut) & (data["date"] < end)]
        print(f" train < {cut} ({len(train):,} rows)  ->  test {cut} to {end} ({len(test):,} rows)")
        model = FreightRateModel().fit(train)
        fold = {"test_from": cut, "test_to": end, "models": []}
        fold["models"].append(report("equipment median rate per mile", test, baseline_lane_median(train, test)))
        fold["models"].append(report("single GBM on raw columns", test, baseline_single_gbm(train, test)))
        fold["models"].append(report("level + shape (submitted model)", test, model.predict(test)))
        fold["models"].append(report("submitted model + quote signal", test, with_quote_signal(train, test)))
        for name, features in LEVEL_ABLATIONS.items():
            variant = FreightRateModel(level_features=features).fit(train)
            fold["models"].append(report(name, test, variant.predict(test)))
        fold["level_coef"] = dict(zip(["intercept", *LEVEL_FEATURES], map(float, model.level_coef)))
        results["forward"].append(fold)

        if cut == FORWARD_FOLDS[-1][0]:
            last_test, last_pred = test, model.predict(test)

    print("\nLast fold, rows inside the rate-per-mile band, by segment (MAPE % / bias %)")
    seg = last_test.assign(pred=last_pred)[last_test["label_ok"]]
    seg = seg.assign(ape=(seg["pred"] - seg["posted_rate"]).abs() / seg["posted_rate"] * 100)
    segments = {
        "equipment": seg["equipment"],
        "distance band": pd.cut(seg["distance"], [0, 250, 500, 1000, 2000, 4000]),
        "month": seg["date"].dt.strftime("%Y-%m"),
    }
    results["segments"] = {}
    for label, key in segments.items():
        grouped = seg.groupby(key, observed=True)
        table = pd.DataFrame({
            "rows": grouped.size(),
            "MAPE_pct": grouped["ape"].mean(),
            "bias_pct": (grouped["pred"].sum() / grouped["posted_rate"].sum() - 1) * 100,
        })
        print(f" by {label}\n{table.round(2).to_string()}")
        results["segments"][label] = {str(k): v for k, v in table.round(3).to_dict("index").items()}

    print("\nCity hold-out, geography only (5 groups of cities; every load touching a held-out city is test;")
    print("training covers the same dates, so this does not test time and geography together)")
    city_groups = []
    cities = sorted(set(data["pickup"]))
    np.random.RandomState(0).shuffle(cities)
    for i, held in enumerate(np.array_split(cities, 5)):
        held = set(held)
        is_test = data["pickup"].isin(held) | data["delivery"].isin(held)
        train, test = data[~is_test], data[is_test]
        test_coords = prepare(raw[is_test], daily_market_index(raw), coords, raw["date"].min())
        model = FreightRateModel().fit(train)
        row = report(f"fold {i + 1}: {len(held)} cities held out", test_coords, model.predict(test_coords))
        results["city_holdout"].append(row)
        city_groups.append(is_test)

    cut = FORWARD_FOLDS[-1][0]
    print(f"\nNew cities and new dates together (train: before {cut}, without the held-out cities;")
    print(f"test: from {cut}, loads touching a held-out city)")
    for i, is_test in enumerate(city_groups):
        train = data[(data["date"] < cut) & ~is_test]
        test = data[(data["date"] >= cut) & is_test]
        model = FreightRateModel().fit(train)
        row = report(f"group {i + 1}: {len(test):,} test loads", test, model.predict(test))
        results["city_and_time_holdout"].append(row)

    valid_raw = load_csv(DATA / "validation.csv")
    market_all = daily_market_index(raw, valid_raw)
    coords_all = city_coordinates(raw, valid_raw)
    results["input_drift"] = input_drift_check(
        prepare(raw, market_all, coords_all, raw["date"].min()),
        prepare(valid_raw, market_all, coords_all, raw["date"].min()),
    )

    OUT.mkdir(exist_ok=True)
    (OUT / "validation_metrics.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved {OUT / 'validation_metrics.json'}")


if __name__ == "__main__":
    main()
