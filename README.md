# Freight rate prediction

Predicts the posted rate of a truckload from its lane, equipment, weight, date and the market index.

The model splits the log of the rate per mile into two parts:

```
log(rate per mile) = level(date, market index, equipment) + shape(load)
```

- **level** is a small linear model of the market level: market index (daily mean plus the load's own deviation), a time trend and a quarter-end ramp per equipment type. It is linear because the loads to predict are dated after the labelled data ends, and a tree model cannot extend a trend.
- **shape** is a gradient-boosted model (scikit-learn `HistGradientBoostingRegressor`) of how a load differs from that day's average: distance, equipment, weight, and pickup and delivery coordinates.

Tested on the two months after its training data ends, given each day's market index, the mean absolute percentage error is 3.7% to 4.2% on all rows and 1.5% to 1.9% on rows with a plausible rate per mile ($1 to $5). On cities held out of training, the in-band error is 1.6% on the same dates and 1.7% on later dates. `REPORT.pdf` has the validation design, the data-quality findings and the December chart.

## Run it

Tested on Python 3.12 only.

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt

python validate.py        # forward-in-time folds with ablations, unseen cities, input drift (a few minutes)
python train_predict.py   # trains on all labelled data, writes both prediction files
python score.py --predictions validation_predictions.csv \
                --december-predictions data/december_chart_inputs.csv
python report_figures.py  # optional: the two figures used in the report
```

Every step is deterministic: a second run reproduces the same files. The rate model uses a fixed seed and a fixed number of boosting iterations with no early stopping. Tested with pandas 2.3.3, numpy 2.5.5 and scikit-learn 1.10.0.

The Loom walkthrough is sent with the submission.

## Files

| File | What it is |
| --- | --- |
| `freight_model.py` | Cleaning, features and the two-part model |
| `validate.py` | Validation splits, baselines and metrics |
| `train_predict.py` | Final training and the two prediction files |
| `report_figures.py` | Figures for the report |
| `score.py`, `CHALLENGE.md`, `Freight_Rate_ML_Assessment.pdf` | Provided with the challenge, unchanged |
| `validation_predictions.csv` | Deliverable: `load_id,predicted_rate` for the 12,000 loads |
| `data/december_chart_inputs.csv` | Deliverable: the 31 December rows with `predicted_rate` filled |
| `scorer_results/candidate_december.png` | Chart produced by `score.py`; created when you run it, and included in `REPORT.pdf` |
| `outputs/` | Validation log and metrics, the fitted level coefficients; `report_figures.py` writes the report figures here |
| `REPORT.pdf` | Validation and split approach, findings, December chart |

## Decisions worth knowing

- **Anomalous rates are excluded from training.** About 1.4% of labelled rates (677 rows) are a median 3.3 times or 0.29 times what the model fits for their lane and date. Training drops them in two passes: rows with a rate per mile outside $1 to $5, then rows far from a first fit. Metrics are reported on all rows and on rows inside the $1 to $5 band.
- **Negative weights are treated as sign errors.** Their magnitudes match normal weights, so the absolute value is used. Missing weights are left missing; the boosted model handles them.
- **`market_index` is used as a daily mean plus each load's deviation from it.** The daily mean fills the missing values. For November and December it comes from `validation.csv`, where the index is an input column; predictions therefore depend on the batch of loads scored for that date.
- **`quote_signal` is not used.** In the labelled data it tracks the rate per mile: among the 47,323 rows kept for training, the per-load correlation with the actual rate per mile is above +0.99 in five months and below −0.99 in four. In `validation.csv` it shows no such relationship (correlation with the predicted rate per mile −0.01), and a classifier separates the two files once it is included (AUC 0.70 against 0.50 without it). Excluding it is the conservative response to that drift. `validate.py` prints these checks.
- **No city identifiers.** Eight cities in `validation.csv` never appear in the labelled data. Coordinates carry the geography; holding out whole cities gives an in-band error of 1.6% on the same dates and 1.7% on later dates, in line with the forward folds.
- **December rises because of an assumption.** The quarter-end climb was observed in March, June and September and is applied to December. The report gives its size and what happens if it does not hold.
- **December chart inputs.** That file has no coordinates or market signals. Coordinates come from the city lookup, the market index from the daily values in `validation.csv` (an input column, not a label), and nothing else is needed.
