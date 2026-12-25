# Model evaluation

## Periods

| Period | Target weeks | Forecast rows |
|---|---|---|
| Train | 2010-06-20 to 2011-05-29 | 116,400 |
| Validation (model choice) | 2011-06-05 to 2011-08-28 | 27,600 |
| Test (reporting only) | 2011-09-04 to 2011-12-04 | 30,000 |

The test period covers the autumn build-up, the hardest and most valuable part of the year.

## Demand forecasting

### Validation, used to choose

| Model | WAPE | MAE | RMSE | Bias |
|---|---|---|---|---|
| Random Forest (log) | 59.1% | 44.0 | 123.2 | -35.2% |
| XGBoost (log, absolute error) | 59.5% | 44.3 | 123.0 | -29.8% |
| XGBoost (log) | 60.4% | 44.9 | 124.5 | -32.3% |
| **XGBoost (Tweedie) (selected)** | 63.8% | 47.5 | 119.3 | -3.7% |
| Moving average (13 weeks) | 68.4% | 50.9 | 120.1 | +4.9% |
| Random Forest | 69.9% | 52.0 | 118.4 | +9.8% |
| Moving average (4 weeks) | 70.8% | 52.7 | 128.6 | +1.8% |
| Naive (last week) | 82.9% | 61.7 | 165.8 | -0.9% |
| Seasonal naive (same week last year) | 102.9% | 76.5 | 173.5 | +27.4% |

**Rule:** lowest WAPE among models whose total is within 10% of actual demand. The rule was added after the first validation results showed that the log models under-forecast by about 30%. Test scores were already visible in that first run. The reason for the rule is the validation bias, and it does not favour the model with the best test WAPE.

### Test

| Model | WAPE | MAE | RMSE | Bias |
|---|---|---|---|---|
| XGBoost (log, absolute error) | 56.2% | 54.6 | 155.5 | -25.7% |
| Random Forest (log) | 57.2% | 55.5 | 162.0 | -36.4% |
| XGBoost (log) | 57.2% | 55.6 | 157.3 | -27.7% |
| **XGBoost (Tweedie) (selected)** | 59.6% | 57.9 | 151.8 | -8.3% |
| Moving average (13 weeks) | 62.0% | 60.1 | 158.2 | -16.5% |
| Random Forest | 64.0% | 62.1 | 151.3 | +1.3% |
| Moving average (4 weeks) | 64.1% | 62.2 | 159.9 | -10.0% |
| Naive (last week) | 75.1% | 72.9 | 196.2 | -6.9% |
| Seasonal naive (same week last year) | 102.6% | 99.6 | 281.9 | +41.9% |

### Error by weeks ahead (test, WAPE)

| Weeks ahead | XGBoost (Tweedie) | Four-week average | Naive |
|---|---|---|---|
| 1 | 58.8% | 63.2% | 74.4% |
| 2 | 58.9% | 63.4% | 74.2% |
| 3 | 60.0% | 64.8% | 76.8% |
| 4 | 61.0% | 65.3% | 75.2% |

### Error by category (test)

| Category | Products | WAPE | Bias |
|---|---|---|---|
| Bags & Travel | 61 | 47.3% | -1.0% |
| Christmas | 4 | 47.8% | -39.0% |
| Garden & Outdoor | 23 | 47.9% | +11.0% |
| Storage | 45 | 54.2% | -7.4% |
| Toys & Children | 23 | 57.6% | -3.0% |
| Accessories | 7 | 57.9% | -7.5% |
| Kitchen & Dining | 159 | 59.2% | -5.4% |
| Lighting & Candles | 42 | 59.4% | -9.3% |
| Stationery & Craft | 69 | 65.1% | -8.3% |
| Home Decor | 116 | 67.4% | -13.6% |
| Other | 51 | 73.1% | -20.0% |

**Weak spots.** Christmas products are under-forecast by 39%. There are only four of them and one earlier season to learn from. "Other" and Home Decor are the least predictable large groups. Overall bias moved from -3.7% on validation to -8.3% on test. The model only partly anticipates the autumn build-up.

Weeks in which a single order is larger than the product's typical week make up 16% of test rows and 43% of the total error (one week ahead).

**Why not MAPE?** About one product-week in eight has zero demand, where MAPE is undefined.

## Stockout risk

Demand is real and stock is simulated.

### Validation

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **XGBoost (selected)** | 0.430 | 0.836 | 26.7% | 65.9% | 0.379 |
| XGBoost (class-weighted) | 0.426 | 0.836 | 24.7% | 67.9% | 0.363 |
| Random Forest | 0.418 | 0.824 | 22.2% | 72.7% | 0.341 |
| Logistic regression | 0.327 | 0.832 | 27.3% | 62.2% | 0.379 |
| Days-of-cover rule | 0.299 | 0.802 | 19.2% | 71.6% | 0.303 |

### Test

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **XGBoost (selected)** | 0.483 | 0.825 | 28.8% | 74.2% | 0.415 |
| XGBoost (class-weighted) | 0.481 | 0.828 | 27.7% | 76.4% | 0.406 |
| Random Forest | 0.473 | 0.815 | 25.0% | 77.6% | 0.378 |
| Logistic regression | 0.400 | 0.815 | 30.7% | 65.3% | 0.418 |
| Days-of-cover rule | 0.368 | 0.788 | 24.4% | 73.6% | 0.367 |

Confusion matrix for the selected model at a threshold of 0.142:

| | Not flagged | Flagged |
|---|---|---|
| Stayed in stock | 4,790 | 1,544 |
| Ran out | 218 | 626 |

Roughly 3 in 10 alerts are real. Against the simple days-of-cover rule, PR-AUC rises from 0.368 to 0.483. At a similar recall, precision improves from 24.4% to 28.8%. Bulk orders explain most of the misses: in 91% of missed stockouts, a single order was larger than the product's typical week. For caught stockouts the figure is 56%.

## Effect on reorder decisions

| Forecast inside the reorder rule | Demand met | Product-days short | Average stock (units) |
|---|---|---|---|
| Naive (last week) | 95.8% | 717 | 637,126 |
| **XGBoost (Tweedie) (selected)** | 94.1% | 964 | 327,303 |
| Moving average (4 weeks) | 93.5% | 1,273 | 367,894 |
| XGBoost (log, absolute error) | 91.7% | 1,494 | 282,970 |
| Moving average (13 weeks) | 91.6% | 1,530 | 302,627 |

Policies start with equal stock, and identical delays are applied. Safety stock uses validation errors only. The methods hold different amounts of stock, so demand met and stock held must be read together. This is one simulated replay, without confidence intervals.

## Anomaly detection

There are no labels, so accuracy cannot be measured. As a check, known changes were planted in weeks after the training period, for products that usually sell at least 20 units:

| Planted change | Planted | Found | By z-score | By Isolation Forest |
|---|---|---|---|---|
| 3x surge | 178 | 7% | 7% | 1% |
| 5x surge | 178 | 31% | 30% | 2% |
| 10x surge | 178 | 62% | 61% | 2% |
| Demand stops | 178 | 82% | 82% | 7% |

A tripling of demand is mostly not flagged, because normal weekly variation is that large. The detector is useful for extreme events and for products that stop selling. The Isolation Forest finds few volume changes. It contributes a small number of price and order-mix flags that the z-score cannot see. Overall, 6.5% of product-weeks are flagged.

## Reproduce

`python scripts/run_pipeline.py`, then `python scripts/results_tables.py`. Seeds are fixed. Small differences are possible with other library versions.
