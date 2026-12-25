# Data sources

## Options considered

| Dataset | Strength | Why used or not |
|---|---|---|
| **Online Retail II** (UCI) | Two years of real transactions, open licence, includes real stock write-offs | **Used** for demand |
| **SCMS Delivery History** (USAID) | Real vendors with order, scheduled and delivered dates | **Used** for supplier analytics |
| FreshRetailNet-50K (Dingdong) | Real hourly stockout annotations, CC BY 4.0 | Not used. It covers about 90 days, too short for seasonality, and its host could not be reached from the build environment. The best candidate for a future stockout study |

## 1. Online Retail II (real)

- **Citation:** Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D
- **Licence:** CC BY 4.0 on UCI
- **Coverage:** 1 December 2009 to 9 December 2011, 1,067,371 rows
- **Fields:** invoice, stock code, description, quantity, date and time, unit price, customer ID, country
- **Copy used:** the [`onlineretail2`](https://github.com/allanvc/onlineretail2) R package, because UCI could not be reached from the build environment. Its row count equals UCI's. Its description says the data is included with the donor's permission and may be used only for non-commercial purposes. That is narrower than the UCI licence. This project is non-commercial, so it meets both. For commercial use, download from UCI directly.

**Not in the data:** stock on hand, purchase orders, lead times, suppliers, costs and product categories.

**Changes made:** cleaning as listed below, aggregation by product and day or week, and derived categories. Customer IDs are not stored in this repository.

| Step | Rows | Note |
|---|---|---|
| Raw rows | 1,067,371 | Source rows across both years |
| Missing description | 4,382 | Kept if other fields are valid; name filled from the product's most common description |
| Missing customer ID | 243,007 | Kept; customer is not used for demand |
| Exact duplicate rows removed | 34,335 | Mostly 1-9 Dec 2010, which appears in both yearly sheets of the source |
| Non-product codes removed | 5,980 | Postage, fees, manual entries, gift vouchers and samples |
| Stock adjustments set aside | 5,868 | Zero-price rows with no customer: write-offs, counts and corrections |
| Cancellation rows | 17,914 | Not demand; used only to find orders cancelled in the same week |
| Other unusable rows removed | 60 | Free items to customers and zero or negative values |
| Orders cancelled in the same week removed | 1,706 | Includes two mistaken orders of 80,995 and 74,215 units |
| Order lines used as demand | 1,001,508 | Final demand rows |

"Missing" rows are counts only and are not removed. The other steps subtract to the final figure.

## 2. SCMS Delivery History (real)

- **Publisher:** USAID, Supply Chain Management System project. Also known as Supply Chain Shipment Pricing Data
- **Licence:** the [data.gov record](https://catalog.data.gov/dataset/supply-chain-shipment-pricing-data) says CC BY. Another catalogue ([AmeriGEOSS](https://data.amerigeoss.org/dataset/supply-chain-shipment-pricing-data)) lists CC BY-ND, which would not allow sharing modified versions. Check with the publisher before reusing it beyond a portfolio
- **Coverage:** 2006 to 2015, 10,324 delivery lines
- **Copy used:** the original USAID link is no longer listed, so the file comes from a public GitHub copy. Three independent copies were compared and are identical byte for byte

| Step | Rows | Note |
|---|---|---|
| Raw delivery lines | 10,324 | 2006-2015 |
| Warehouse-shipped lines set aside | 5,404 | Vendor is the distribution centre, not a manufacturer |
| Purchase-order date missing | 328 | On-time measures kept; lead time left blank |
| Delivery on or before order date | 357 | Treated as recording errors; lead time left blank |
| Direct supplier lines analysed | 4,920 | 72 vendors |

**This has no connection to the retailer.** It is medical supply data, shown to demonstrate supplier analytics on real delivery dates. The two datasets are never joined.

## 3. Synthetic stock (not real)

`src/data/simulate_inventory.py` replays real daily demand against an imperfect planner. It generates stock on hand, open orders, receipts, lead times and pack sizes. The settings are in `config/config.yaml` and the random seed is fixed.

- Each product gets a planned lead time of 7, 10, 14 or 21 days, a pack size and a planner with its own habits
- 30% of deliveries arrive late, by four days on average
- The planner reviews stock on Mondays using the previous 56 days of sales
- Demand that cannot be met is lost, not back-ordered
- The simulated planner meets 87% of demand

These settings are assumptions chosen to give a realistic mix of shortages and excess. They were not estimated from the retailer.
