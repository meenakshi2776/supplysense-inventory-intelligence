# Methodology

## Product selection

600 of 4,702 products are modelled (59% of revenue). A product needs sales in at least 40 training weeks and in 6 of the last 13. The rule uses **training weeks only**. Choosing products that also sold well later would leak the future into the evaluation.

## Outliers

Large orders are investigated, not capped. Orders fully cancelled by the same customer in the same week are removed, which catches two mistakes of 80,995 and 74,215 units. Orders cancelled in a later week stay in, because on the forecast date nobody knew they would be cancelled.

## Demand forecasting

**Weekly, not daily.** The shop has almost no Saturday sales and closes at Christmas, so daily series are full of structural zeros. Reorder decisions are weekly.

**One model for all products.** Each product has only about 100 weeks of history. A global model shares seasonal patterns between products and predicts horizons 1 to 4 directly, with the horizon as a feature.

**Features at origin week *t*:** lags 0 to 3; averages over 4, 8, 13 and 26 weeks; standard deviation, variation, peak and share of zero weeks over 13 weeks; trend; order count and dependence on large orders; price against its usual level; weeks since the last sale; shop-wide trend; category; and, for the target week, calendar position, weeks to Christmas, the closure flag and demand in the same period a year earlier.

**Leakage controls**
- Features at *t* use weeks up to *t*. The smoothed last-year feature reaches 51 weeks before the target, still before every origin.
- A training row's *target* week must fall inside the training period, not just its origin.
- Validation and test origins start where the previous period ends.
- `tests/test_features.py` rewrites everything after the origin and checks that features do not move.

**Objective.** XGBoost with a Tweedie objective (power 1.4). It models the mean of non-negative data with many zeros and a long tail.

**Range.** Validation errors are divided by forecast^0.7, and their 10th and 90th percentiles give the 80% range. Test coverage was 78.9%.

## Stockout risk

**Label.** For a product with stock at the end of a week, the label is 1 if any customer demand goes unmet in the next two weeks. Products already at zero are excluded, since that is a fact rather than a prediction.

**Why this rule.** Two weeks is the middle of the lead-time range (7 to 21 days), so a warning leaves time to act on at least some products. It counts lost sales instead of zero stock, because an empty shelf with no customers costs nothing.

**What the model may see.** Stock, open orders, promised delivery dates and demand history. Actual delivery dates are hidden, as they would be for a planner.

**Imbalance.** About one case in ten is positive. Candidates are ranked by PR-AUC, not accuracy. Class weighting was tested and did not help the ranking, and it distorted the probabilities (Brier score 0.147 against 0.058 on validation). The unweighted model is used with a threshold tuned for F2 on validation data.

## Reorder policy

| Quantity | Formula |
|---|---|
| Protection period P | lead time L + 7-day review |
| Safety stock SS | z x sqrt(P x s_d^2 + d^2 x s_L^2) |
| Reorder point | forecast demand over P + SS |
| Order-up-to level | reorder point + 28 days of demand |
| Order quantity | order-up-to level - (on hand + on order), rounded up to a pack, only when at or below the reorder point |
| Days remaining | on hand / forecast demand per day |
| Overstock | stock and open orders above 120 days of demand |

- z = 1.645 for the default 95% cycle service level
- s_d is the RMSE of past forecast errors divided by the square root of 7. Using forecast error rather than demand spread means a better forecast needs less safety stock
- s_L is assumed to be 3 days

**Assumptions:** errors are roughly normal and independent between days; unmet demand is lost; there are no cost, minimum-order or storage limits.

**Stockout risk bands.** High is a probability of 50% or more. Medium starts at the model's alert threshold (14%).

## Anomaly detection

A product-week is flagged when log demand is at least 3 robust standard deviations from the median of its previous 13 weeks, and the change is at least 24 units. The median and the median absolute deviation are used because one bulk order would distort a mean and standard deviation. An Isolation Forest, fitted on training weeks only, adds order count, order size and price. Christmas closure weeks are excluded.

Every flag gets a type and a sentence. If one order is at least 60% of the week, it is called a bulk order rather than a surge.

**Stock write-offs** come from real zero-price entries. They are grouped by keywords in the staff notes, and marked unusual when they remove at least a week of normal sales or are far larger than most.

## Supplier score

Score = 100 x (0.50 x on-time rate + 0.25 x (1 - p90 days late / 60) + 0.25 x (1 - lead-time variation)), with each part limited to 0 to 1. On-time rates carry a 95% Wilson interval. Vendors with fewer than 20 deliveries are not rated. The weights are a judgement, set in the config file.

## Forecasts on a user's own data

`src/live` handles data that users upload or link. The demo's XGBoost and stockout models are not applied to it, since they learned from one retailer and from simulated stock.

- **Weeks** are counted back from the last sale date, so the latest week is always complete. Weeks before a product's first sale are blank rather than zero.
- **Methods compared:** last week, 4-week average, 13-week average, exponential smoothing (0.3) and, with at least 60 weeks before the test weeks, recent sales shaped by the same weeks last year.
- **Choice:** each method forecasts from up to 12 past weeks, using only earlier sales. The lowest WAPE wins among methods within 10% of total sales, the same rule as in the demo. One method is used for all products. The reported error comes from the same weeks used to choose, so it is slightly optimistic.
- **Orders** use the same reorder formulas as the demo. Safety stock is based on each product's tested error.
- **Chance of running short** is the probability, assuming normal errors, that demand during the lead time exceeds stock on hand and on order. It is a formula, not the trained classifier.

## Main drivers

Permutation importance on validation data. Forecast: mean_8, last_year_smooth, mean_26, mean_4. Stockout: days_cover_4, gap_to_receipt, position_cover_4.
