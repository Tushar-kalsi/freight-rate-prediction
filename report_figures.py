"""Figures used in the report. Run after train_predict.py:  python report_figures.py"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from freight_model import FreightRateModel, city_coordinates, daily_market_index, load_csv, prepare

OUT = Path("outputs")
INK, ACCENT, MUTED = "#064A56", "#C2571A", "#7A8B8F"


def main() -> None:
    raw = load_csv("data/train_test.csv")
    data = prepare(raw, daily_market_index(raw), city_coordinates(raw), raw["date"].min())
    model = FreightRateModel().fit(data)
    daily = model.level_table
    OUT.mkdir(exist_ok=True)

    # 1. Daily level: observed against the fitted linear model.
    fig, top = plt.subplots(figsize=(10, 3.6), dpi=160)
    top.plot(daily.index, np.exp(daily["level"]), color=MUTED, linewidth=1, label="Observed daily level (load mix removed)")
    top.plot(daily.index, np.exp(daily["level_fit"]), color=INK, linewidth=2, label="Fitted: market index + trend + quarter-end ramp")
    top.set_ylabel("Rate per mile ($), typical load")
    top.legend(frameon=False, loc="upper left", fontsize=8)
    top.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "daily_level_fit.png")
    plt.close(fig)

    # 2. Quote signal: the daily median jumps by month while the rate does not.
    clean = data[data["label_ok"]]
    by_day = clean.groupby("date").agg(quote=("quote_signal", "median"), rpm=("rpm", "median"))
    fig, left = plt.subplots(figsize=(10, 3.2), dpi=160)
    left.plot(by_day.index, by_day["quote"], color=ACCENT, linewidth=1.4)
    left.set_ylabel("Daily median quote_signal", color=ACCENT)
    right = left.twinx()
    right.plot(by_day.index, by_day["rpm"], color=INK, linewidth=1.4)
    right.set_ylabel("Daily median rate per mile ($)", color=INK)
    left.spines[["top"]].set_visible(False)
    right.spines[["top"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "quote_signal_drift.png")
    plt.close(fig)
    print("Saved outputs/daily_level_fit.png and outputs/quote_signal_drift.png")


if __name__ == "__main__":
    main()
