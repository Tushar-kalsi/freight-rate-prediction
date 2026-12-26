"""Train on all labelled data and write the two deliverable prediction files.

Run:  python train_predict.py

Outputs
  validation_predictions.csv          load_id,predicted_rate for the 12,000 loads
  data/december_chart_inputs.csv      predicted_rate column filled in place
  outputs/level_model.json            the fitted daily-level coefficients
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from freight_model import (
    FreightRateModel,
    LEVEL_FEATURES,
    city_coordinates,
    daily_market_index,
    load_csv,
    prepare,
)

DATA = Path("data")
OUT = Path("outputs")


def main() -> None:
    train_raw = load_csv(DATA / "train_test.csv")
    valid_raw = load_csv(DATA / "validation.csv")
    december_raw = load_csv(DATA / "december_chart_inputs.csv")
    template = pd.read_csv(DATA / "validation_predictions_template.csv")

    origin = train_raw["date"].min()
    coords = city_coordinates(train_raw, valid_raw)
    # market_index is an input column of validation.csv, so the daily value for
    # November and December is known at prediction time. No labels are involved.
    market = daily_market_index(train_raw, valid_raw)

    train = prepare(train_raw, market, coords, origin)
    model = FreightRateModel().fit(train)
    print(f"Trained on {model.rows_used:,} of {len(train):,} loads ({len(train) - model.rows_used} anomalous labels excluded).")
    coef = dict(zip(["intercept", *LEVEL_FEATURES], map(float, model.level_coef)))
    print("Daily level model (log rate per mile):", {k: round(v, 5) for k, v in coef.items()})

    # --- the 12,000 validation loads
    valid = prepare(valid_raw, market, coords, origin)
    predictions = pd.DataFrame({"load_id": valid["load_id"], "predicted_rate": model.predict(valid).round(2)})
    submission = template[["load_id"]].merge(predictions, on="load_id", how="left", validate="one_to_one")
    assert submission["predicted_rate"].notna().all() and (submission["predicted_rate"] > 0).all()
    submission.to_csv("validation_predictions.csv", index=False)
    print(f"Wrote validation_predictions.csv ({len(submission):,} rows).")

    # --- the fixed December lane: only the date changes
    december = prepare(december_raw, market, coords, origin)
    december_out = pd.read_csv(DATA / "december_chart_inputs.csv")
    december_out["predicted_rate"] = model.predict(december).round(2)
    december_out.to_csv(DATA / "december_chart_inputs.csv", index=False)
    print(f"Filled {len(december_out)} rows in data/december_chart_inputs.csv.")

    OUT.mkdir(exist_ok=True)
    (OUT / "level_model.json").write_text(json.dumps(coef, indent=2))


if __name__ == "__main__":
    main()
