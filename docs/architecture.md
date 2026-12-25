# Architecture

```mermaid
flowchart TD
    A[Online Retail II<br/>real sales] --> C[Clean and validate]
    B[USAID SCMS deliveries<br/>real supplier records] --> K[Supplier scorecard]
    C --> D[Weekly demand<br/>600 products x 104 weeks]
    C --> W[Real stock write-offs]
    D --> S[Stock simulator<br/>SYNTHETIC stock and lead times]
    D --> E[Demand features]
    E --> F[Forecast model]
    E --> G[Stockout risk model]
    S --> G
    F --> H[Reorder policy]
    S --> H
    D --> I[Anomaly detection]
    W --> I
    F & G & H & I & K --> T[(Parquet tables and JSON metrics)]
    T --> U[Streamlit app]
```

## Three steps, one direction

| Step | Script | Reads | Writes |
|---|---|---|---|
| Build | `scripts/build_data.py` | Raw downloads | Clean tables, synthetic stock, data-quality report |
| Train | `scripts/train.py` | Clean tables | Saved models, metrics, backtest predictions |
| Score | `scripts/score.py` | Clean tables, saved models | Forecasts, risk scores, anomalies |

For the demo pages the app only reads. It recalculates the reorder plan when a user moves a slider, using the same functions in `src/optimisation/policy.py` that the tests cover.

## A user's own data

```mermaid
flowchart LR
    U[Uploaded CSV or Excel] --> P[Match columns and clean]
    G[Shared Google Sheet<br/>read every 5 minutes] --> P
    P --> W[Weekly sales by product]
    W --> B[Test methods on past weeks]
    B --> F[Four-week forecast]
    F --> R[Reorder policy]
    P -->|current stock| R
    R --> O[Order plan on screen and as CSV]
```

This path runs in the visitor's session and writes nothing to disk. Only `docs.google.com` sheet links are accepted, and redirects may only go to Google's own download hosts, so the server cannot be used to fetch other addresses.

## Main tables

| Table | One row per | Key columns |
|---|---|---|
| `sales_weekly` | product, week | units, revenue, orders, largest_order, price |
| `products` | product | description, category (derived) |
| `synthetic_inventory_weekly` | product, week | on_hand, on_order, days_to_next_receipt, lost_units, data_origin |
| `synthetic_parameters` | product | planned_lead_days, pack_size, data_origin |
| `forecast_next` | product, horizon | forecast, low, high |
| `stockout_current` | product | stockout_probability, drivers |
| `anomalies` | flagged product-week | kind, reason, detected_by |
| `write_offs` | stock removal | units_removed, reason, note, unusual |
| `supplier_deliveries`, `supplier_scorecard` | delivery line, vendor | days_late, lead_days, reliability_score |

## Decisions

- **Precomputed outputs, committed to the repository.** They total about 3 MB. The hosted app needs no training libraries, no scheduled job and no database.
- **Two requirements files.** `requirements.txt` holds the app's dependencies. `requirements-dev.txt` adds training and testing.
- **Models saved as XGBoost JSON**, not pickle, so they are safe to load and do not depend on the scikit-learn version.
- **Raw files are not committed.** They are downloaded and checked against SHA-256 checksums.
- **Synthetic data has its own folder**, chosen by file name in `src/data/store.py`, so it cannot be saved among the real tables by accident.
