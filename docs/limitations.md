# Limitations

**Data**
- Stock on hand, open orders, lead times and pack sizes are simulated. Stockout scores and the policy comparison show how the method behaves on that simulation. They say nothing certain about a real warehouse.
- The stockout model learns partly from the simulated planner's habits. A real planner behaves differently, so the model must be retrained on real records before use.
- Two years of sales contain one complete earlier Christmas. Forecasts for late December rest on a single example.
- Sales are used as demand. If the retailer ran out of something, the missed sales are not recorded.
- The data covers 2009 to 2011 and one UK online gift shop with many wholesale customers.
- Product categories come from keyword rules and contain some mistakes.
- Supplier data is medical, not retail, and has no link to the products shown.
- Public copies of both source files are used. The licence notes in `data_sources.md` apply.

**Models**
- A WAPE near 60% means single-product forecasts are rough. They are more useful for ranking and for groups of products.
- Only regularly traded products are covered. New products have no history to learn from.
- The product set was fixed in May 2011, so products launched later are missing.
- Bulk orders drive much of the error, and no input signals them in advance. Weeks with one unusually large order are 16% of test rows and 43% of the error.
- The model still under-forecasts during the autumn build-up (-8.3% on test).

**Reorder logic**
- Safety stock assumes roughly normal, independent errors. Real errors have a longer upper tail, so actual service can fall below the target.
- There are no costs, minimum orders, budgets, storage limits or shelf life.
- The lead-time spread is one assumed value for every product.

**Anomalies and suppliers**
- Flags mark unusual weeks, not proven problems. A person should review them.
- Supplier score weights are a judgement. Lead times also depend on product, destination and contract, which the score does not adjust for.

**A user's own data**
- "Live" means the linked Google Sheet is read again every five minutes while the page is open. The result is only as current as the sheet. There is no direct link to billing or point-of-sale systems.
- Linked sheets must be viewable by anyone with the link. There are no accounts, and nothing is saved between visits.
- Forecasts use simple methods and do not know about festivals, promotions or price changes.
- The chance of running short assumes normally distributed errors.

**Application**
- The demo pages show a fixed historical snapshot. There is no login or write-back.
