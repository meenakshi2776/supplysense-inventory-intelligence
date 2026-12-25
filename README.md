# SupplySense: Intelligent Inventory and Supply Chain Risk Intelligence

SupplySense helps a small retailer answer three questions every Monday: what will sell, what is about to run out, and how much to order. Any business can use it with its own sales records, by uploading a file or linking a Google Sheet that the app re-reads while the page is open. It combines demand forecasting, stockout prediction, reorder calculations, anomaly detection and supplier analytics in one Streamlit application.

**Live application:** https://supplysense-inventory.streamlit.app

[![tests](https://github.com/meenakshi2776/supplysense-inventory-intelligence/actions/workflows/tests.yml/badge.svg)](https://github.com/meenakshi2776/supplysense-inventory-intelligence/actions/workflows/tests.yml)

![Executive overview](docs/images/overview.png)

## Use it with your own data

Open **Use your own data** in the app and choose one of these:

- **Upload files:** sales history as CSV or Excel, and current stock if you have it
- **Google Sheet (live):** paste the link to a shared sheet. The app reads it again every five minutes while the page is open, or when you press a button
- **Try sample data**

![Order plan from sample data](docs/images/your-data.png)

Sales need three columns: date, product and quantity, covering at least 8 weeks. Column names can differ. You get a four-week forecast, a list of what to order and why, the chance of running short, and any unusual sales last week.

The app tests several simple forecasting methods on *your* past weeks and uses the best one. It does not use the XGBoost model described below, because that model learned from one UK gift shop. Files are held in memory for the session and are not saved by the app. A linked sheet must be viewable by anyone with the link, so leave out private details.

The other pages are a demonstration on historical data.

## The problem

Small retailers often reorder by looking at recent sales. That works badly when demand is seasonal, a single wholesale customer can buy a month of stock in one order, and suppliers take two or three weeks to deliver. The result is empty shelves for some products and dead stock for others.

This project tests how much a data-driven approach improves on that habit, using a real UK gift retailer's transactions.

## What is real and what is not

| Data | Status |
|---|---|
| Sales, prices, cancellations, stock write-offs | **Real** (Online Retail II, 2009 to 2011) |
| Supplier deliveries | **Real**, but from a different organisation (USAID, 2006 to 2015) |
| Product categories | **Derived** from product names by keyword rules |
| Stock on hand, open orders, lead times, pack sizes | **Synthetic**, because no public source has them for this retailer |

Synthetic files live in their own folder, carry a `data_origin = synthetic` column and are labelled in the app. Stockout and reorder results therefore show how the method behaves. They are not evidence of savings in a real warehouse.

## Features

- **Demand forecasting:** four weeks ahead for 600 products, with an 80% range
- **Inventory risk monitor:** chance of running out within two weeks and the reasons behind it, plus overstock
- **Reorder recommendations:** adjustable service level, order size and lead time, with a written reason for every suggestion
- **Anomaly detection:** unusual demand weeks and unusual stock write-offs, each explained
- **Supplier analytics:** on-time rate with confidence intervals, lead time, delay severity
- **Product insights, model performance and data quality** pages, with search, filters and CSV downloads

## Architecture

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

The app reads precomputed tables and never trains a model, so it starts quickly and needs only seven packages. More in [docs/architecture.md](docs/architecture.md).

**Stack:** Python 3.13, pandas, scikit-learn, XGBoost, Streamlit, Plotly, Parquet, pytest, Ruff, GitHub Actions.

## Results

All figures come from weeks the models never saw (2011-09-04 to 2011-12-04). A test fails if these tables stop matching the saved metrics.

### Demand forecast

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

WAPE is total absolute error divided by total demand. The selected model is 21% better than repeating last week and 7% better than a four-week average. Its 80% range covered 78.9% of test weeks.

**Why not pick the lowest WAPE?** The three log-demand models score better on WAPE but under-forecast total volume by 26% to 36%. They predict a typical week and miss the wholesale orders that move much of the stock. The selection rule, applied to validation data only, was the lowest WAPE among models within 10% of total demand.

An error near 60% is high in absolute terms. At product-week level, 69% of these products vary by more than their own average.

### Stockout risk (real demand, simulated stock)

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **XGBoost (selected)** | 0.483 | 0.825 | 28.8% | 74.2% | 0.415 |
| XGBoost (class-weighted) | 0.481 | 0.828 | 27.7% | 76.4% | 0.406 |
| Random Forest | 0.473 | 0.815 | 25.0% | 77.6% | 0.378 |
| Logistic regression | 0.400 | 0.815 | 30.7% | 65.3% | 0.418 |
| Days-of-cover rule | 0.368 | 0.788 | 24.4% | 73.6% | 0.367 |

11.8% of test cases were stockouts, so a random ranking would score a PR-AUC of 0.118. The alert threshold favours recall: 626 of 844 stockouts were caught, at the cost of 1,544 false alerts. It suits a review list, not automatic ordering.

### Does the forecast lead to better orders?

The test period was replayed day by day with the same reorder rules, demand, opening stock and delays. Only the forecast changed.

| Forecast inside the reorder rule | Demand met | Product-days short | Average stock (units) |
|---|---|---|---|
| Naive (last week) | 95.8% | 717 | 637,126 |
| **XGBoost (Tweedie) (selected)** | 94.1% | 964 | 327,303 |
| Moving average (4 weeks) | 93.5% | 1,273 | 367,894 |
| XGBoost (log, absolute error) | 91.7% | 1,494 | 282,970 |
| Moving average (13 weeks) | 91.6% | 1,530 | 302,627 |

The selected model met slightly more demand than the four-week average with 11% less stock. Repeating last week met the most demand only by holding 95% more stock. The model with the lowest WAPE met less demand (91.7%), which supports the bias rule above.

## Methods in brief

- **Preprocessing:** remove exact duplicates and non-product codes, separate write-offs from sales, remove orders cancelled within the same week, and fill weeks without sales with zero. Ten logged steps, nine automatic checks.
- **Features:** lags, rolling averages, variability, order mix, price, calendar and the same period last year. Only information available on the forecast date is used. A test scrambles the future and confirms that no feature changes.
- **Forecasting:** one global XGBoost model with a Tweedie objective, which suits demand with many zeros and a long tail.
- **Stockout model:** XGBoost on weekly snapshots. The label is any unmet demand in the following two weeks.
- **Reordering:** periodic-review, order-up-to policy. Safety stock is based on past forecast errors and lead-time spread.
- **Anomalies:** robust z-score against each product's previous 13 weeks, plus an Isolation Forest.
- **Validation:** chronological train, validation and test periods with no overlapping label windows.

Details: [methodology](docs/methodology.md), [model evaluation](docs/model_evaluation.md), [exploratory notebook](notebooks/01_exploratory_analysis.ipynb).

## Data sources and licences

| Dataset | Source | Licence |
|---|---|---|
| Online Retail II | Chen, D. (2012), UCI Machine Learning Repository, [10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D) | CC BY 4.0 |
| SCMS Delivery History | USAID, [data.gov listing](https://catalog.data.gov/dataset/supply-chain-shipment-pricing-data) | Listed as CC BY |

The files are downloaded from public GitHub copies and checked against fixed checksums. The sales copy asks for non-commercial use. See [docs/data_sources.md](docs/data_sources.md) for this and other caveats.

## Run it locally

Python 3.12 or newer is required.

```bash
git clone https://github.com/meenakshi2776/supplysense-inventory-intelligence.git
cd supplysense-inventory-intelligence
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

To rebuild everything from the raw data (about five minutes on two CPU cores):

```bash
pip install -r requirements-dev.txt
python scripts/run_pipeline.py     # or build_data.py, train.py and score.py one at a time
pytest
```

## Deployment

The app runs on Streamlit Community Cloud at https://supplysense-inventory.streamlit.app and updates when `main` changes. Free apps sleep when unused, so the first visit may take a minute.

To deploy your own copy: fork the repository, sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub, choose **Create app**, select your fork, branch `main` and file `app.py`, and pick Python 3.13 under advanced settings. No secrets are needed.

## Project structure

```
app.py                 Streamlit entry point
app/                   charts, shared helpers and one file per page
config/config.yaml     every tunable parameter
src/data               download, loading, validation, stock simulator
src/preprocessing      cleaning rules, categories, weekly panel
src/features           leakage-safe demand features
src/forecasting        baselines, models, selection, ranges
src/classification     stockout risk
src/optimisation       reorder formulas and policy replay
src/anomaly_detection  demand and write-off anomalies
src/analytics          supplier scorecard, feature importance
src/live               reading and forecasting a user's own data
scripts/               pipeline steps
data/processed         real data after cleaning, and model outputs
data/synthetic         simulated stock (not real)
models/ reports/       saved models and metrics
notebooks/ docs/ tests/
```

## Screenshots

| | |
|---|---|
| ![Forecasting](docs/images/forecasting.png) | ![Risk monitor](docs/images/risk.png) |
| ![Reorder recommendations](docs/images/reorder.png) | ![Anomaly detection](docs/images/anomalies.png) |
| ![Supplier analytics](docs/images/suppliers.png) | ![Model performance](docs/images/performance.png) |

## Limitations

- Stock, lead times and stockouts are simulated.
- Two years of sales give only one earlier Christmas to learn from.
- Large wholesale orders arrive without warning. Weeks with one are 16% of test rows but 43% of the error.
- Sales stand in for demand, so any past stockouts at the retailer are invisible.
- There is no cost data, so order quantities are not cost-optimised.

The full list is in [docs/limitations.md](docs/limitations.md).

## Future improvements

- Connect directly to billing and point-of-sale systems
- Connect a real stock ledger and re-evaluate the stockout model on it
- Forecast wholesale and retail orders separately, using customer history
- Add purchase and holding costs, and choose order sizes by cost
- Reconcile product, category and total forecasts
- Monitor forecast error and retrain when it drifts

## Author

**Meenakshi Singanamala**, final-year B.Tech Computer Science student. GitHub: [@meenakshi2776](https://github.com/meenakshi2776)

Code is released under the [MIT License](LICENSE). The datasets keep their own licences.
