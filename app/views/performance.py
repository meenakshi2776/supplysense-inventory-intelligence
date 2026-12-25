import pandas as pd
import streamlit as st

from app import charts
from app.common import header, report

READABLE = {
    "mean_4": "4-week average",
    "mean_8": "8-week average",
    "mean_13": "13-week average",
    "mean_26": "26-week average",
    "last_year": "Same week last year",
    "last_year_smooth": "Same period last year",
    "last_year_ratio": "Growth into this period last year",
    "trend_4_13": "Recent trend",
    "largest_order_share_4": "Reliance on large orders",
    "max_13": "Peak week",
    "price_ratio": "Price against usual",
    "weeks_since_sale": "Weeks since last sale",
    "days_cover_4": "Days of cover (4-week rate)",
    "days_cover_13": "Days of cover (13-week rate)",
    "gap_to_receipt": "Cover beyond next delivery",
    "position_cover_4": "Cover including open orders",
    "days_to_next_receipt": "Days to next delivery",
    "max_13_over_on_hand": "Peak week against stock",
    "planned_lead_days": "Lead time",
    "lag_0": "Last week",
    "lag_1": "Two weeks ago",
    "lag_2": "Three weeks ago",
    "lag_3": "Four weeks ago",
    "orders_mean_4": "Order count",
    "category_code": "Category",
    "std_13": "Demand spread",
    "cv_13": "Demand variability",
    "zero_share_13": "Share of quiet weeks",
    "total_trend_4_13": "Shop-wide trend",
    "weeks_to_christmas": "Weeks to Christmas",
    "last_year_growth": "Growth last year",
    "on_hand": "Stock on hand",
    "on_order": "Units on order",
}


def importance_chart(rows: list[dict], title: str, key: str) -> None:
    top = pd.DataFrame(rows).head(8)
    charts.show(
        charts.bars(top["feature"].map(lambda f: READABLE.get(f, f)), top["importance"], title, text="%{x:.3f}"), key
    )


def render() -> None:
    header("Model performance", "How each model was chosen and how it did on weeks it had never seen.")
    metrics = report("model_metrics")
    forecast_tab, stockout_tab, policy_tab = st.tabs(["Demand forecast", "Stockout risk", "Effect on reordering"])

    with forecast_tab:
        forecasting = metrics["forecasting"]
        scores = pd.DataFrame(forecasting["scores"])
        test = scores[(scores["split"] == "test") & (scores["horizon"] == "all")].set_index("model")
        chosen, naive, average = (
            test.loc[forecasting["selected"]],
            test.loc["Naive (last week)"],
            test.loc["Moving average (4 weeks)"],
        )
        columns = st.columns(4)
        columns[0].metric(
            "Forecast error (WAPE)",
            f"{chosen['wape']:.1%}",
            help="Total absolute error divided by total demand. Lower is better.",
        )
        columns[1].metric("Better than repeating last week", f"{1 - chosen['wape'] / naive['wape']:.0%}")
        columns[2].metric("Better than a 4-week average", f"{1 - chosen['wape'] / average['wape']:.0%}")
        columns[3].metric(
            "80% range covered",
            f"{forecasting['interval_test_coverage']:.0%}",
            help="Share of test weeks inside the 80% range. Close to 80% is what we want.",
        )
        weeks = forecasting["target_weeks"]
        st.caption(
            f"Trained on weeks to {weeks['train'][1]}, chosen on {weeks['validation'][0]} to {weeks['validation'][1]}, tested on {weeks['test'][0]} to {weeks['test'][1]}."
        )

        split = (
            st.segmented_control("Period", ["Test", "Validation"], default="Test", key="performance_split") or "Test"
        )
        view = scores[(scores["split"] == split.lower()) & (scores["horizon"] == "all")].sort_values("wape")
        view = view.assign(
            eligible=view["model"].map(
                scores[(scores["split"] == "validation") & (scores["horizon"] == "all")]
                .set_index("model")["bias"]
                .abs()
                <= forecasting["max_abs_bias"]
            )
        )
        st.dataframe(
            view[["model", "wape", "mae", "rmse", "bias", "eligible"]],
            hide_index=True,
            width="stretch",
            column_config={
                "model": "Model",
                "wape": st.column_config.NumberColumn("WAPE", format="percent"),
                "mae": st.column_config.NumberColumn("MAE", format="%.1f"),
                "rmse": st.column_config.NumberColumn("RMSE", format="%.1f"),
                "bias": st.column_config.NumberColumn(
                    "Bias", format="percent", help="Negative means total demand was under-forecast"
                ),
                "eligible": st.column_config.CheckboxColumn("Within bias limit on validation"),
            },
        )
        st.markdown(
            f"**Why {forecasting['selected']}?** The models trained on log demand have a lower WAPE, but on validation they under-forecast total demand by around 30%. They predict a typical week and "
            "miss the large wholesale orders that move much of the stock. A reorder plan built on them would run short. The rule was therefore the lowest validation WAPE among models "
            f"whose total is within {forecasting['max_abs_bias']:.0%} of actual demand."
        )
        left, right = st.columns(2)
        with left:
            st.markdown("**Error by weeks ahead (test)**")
            steps = scores[(scores["split"] == "test") & (scores["horizon"] != "all")]
            chart = charts.figure(300, x_title="Weeks ahead", y_title="WAPE", legend=True)
            for name, colour in (
                (forecasting["selected"], charts.BLUE),
                ("Moving average (4 weeks)", charts.ORANGE),
                ("Naive (last week)", charts.GREY),
            ):
                part = steps[steps["model"] == name]
                charts.line(chart, part["horizon"], part["wape"], name, colour, hover="%{y:.1%}")
            chart.update_yaxes(tickformat=".0%", rangemode="tozero")
            chart.update_xaxes(type="category")
            charts.show(chart, "performance_horizon")
        with right:
            st.markdown("**What the forecast relies on**")
            importance_chart(forecasting["importance"], "Rise in WAPE when shuffled", "performance_importance")
        st.markdown("**Error by category (test)**")
        st.dataframe(
            pd.DataFrame(forecasting["category_scores"]).sort_values("wape"),
            hide_index=True,
            width="stretch",
            column_config={
                "category": "Category",
                "products": "Products",
                "mae": st.column_config.NumberColumn("MAE", format="%.1f"),
                "rmse": st.column_config.NumberColumn("RMSE", format="%.1f"),
                "wape": st.column_config.NumberColumn("WAPE", format="percent"),
                "bias": st.column_config.NumberColumn("Bias", format="percent"),
            },
        )

    with stockout_tab:
        risk = metrics["stockout"]
        st.markdown(
            f"The model estimates whether a product that is in stock will miss any demand in the next {risk['label_weeks']} weeks. Demand is real but stock is simulated, "
            "so these scores test the method. They do not show how it would do in a real warehouse."
        )
        scores = pd.DataFrame(risk["scores"])
        test = scores[scores["split"] == "test"].sort_values("pr_auc", ascending=False)
        best, rule = test.set_index("model").loc[risk["selected"]], test.set_index("model").loc["Days-of-cover rule"]
        columns = st.columns(4)
        columns[0].metric(
            "PR-AUC",
            f"{best['pr_auc']:.2f}",
            f"{best['pr_auc'] - rule['pr_auc']:+.2f} against the simple rule",
            help=f"A random guess would score {best['positive_rate']:.2f}.",
        )
        columns[1].metric("Recall", f"{best['recall']:.0%}", help="Share of real stockouts that were flagged")
        columns[2].metric("Precision", f"{best['precision']:.0%}", help="Share of flags that were real stockouts")
        columns[3].metric("F1 score", f"{best['f1']:.2f}")
        st.dataframe(
            test[["model", "pr_auc", "roc_auc", "precision", "recall", "f1", "brier"]],
            hide_index=True,
            width="stretch",
            column_config={
                "model": "Model",
                "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.3f"),
                "roc_auc": st.column_config.NumberColumn("ROC-AUC", format="%.3f"),
                "precision": st.column_config.NumberColumn("Precision", format="percent"),
                "recall": st.column_config.NumberColumn("Recall", format="percent"),
                "f1": st.column_config.NumberColumn("F1", format="%.3f"),
                "brier": st.column_config.NumberColumn(
                    "Brier score", format="%.3f", help="Error of the probabilities. Lower is better."
                ),
            },
        )
        left, right = st.columns(2)
        with left:
            st.markdown("**Confusion matrix (test)**")
            values = [[best["tn"], best["fp"]], [best["fn"], best["tp"]]]
            chart = charts.figure(300)
            chart.add_heatmap(
                z=values,
                x=["Not flagged", "Flagged"],
                y=["Stayed in stock", "Ran out"],
                colorscale=[[0, "#eef4fb"], [1, "#8bb8ec"]],
                showscale=False,
                texttemplate="%{z:,.0f}",
                textfont=dict(size=18, color=charts.INK),
                hovertemplate="%{y}, %{x}: %{z:,.0f}<extra></extra>",
                xgap=2,
                ygap=2,
            )
            chart.update_yaxes(autorange="reversed", showgrid=False)
            charts.show(chart, "performance_confusion")
        with right:
            st.markdown("**What the risk score relies on**")
            importance_chart(risk["importance"], "Fall in PR-AUC when shuffled", "performance_risk_importance")
        st.caption(
            f"Only {best['positive_rate']:.0%} of test cases were stockouts, so accuracy would be misleading and is not reported. The alert threshold ({risk['threshold']:.0%}) was set on validation data "
            f"to favour recall (F-beta with beta = {risk['fbeta']:.0f}), because a missed stockout usually costs more than an extra check."
        )

    with policy_tab:
        st.markdown(
            "A lower forecast error only matters if it leads to better orders. This replays September to December 2011 day by day. Every row uses the same reorder rules, demand, "
            "opening stock and delivery delays. Only the forecast differs."
        )
        policy = pd.DataFrame(metrics["policy_backtest"]).sort_values("fill_rate", ascending=False)
        st.dataframe(
            policy[["forecast_method", "fill_rate", "stockout_product_days", "average_stock_units"]],
            hide_index=True,
            width="stretch",
            column_config={
                "forecast_method": "Forecast used",
                "fill_rate": st.column_config.NumberColumn("Demand met", format="percent"),
                "stockout_product_days": st.column_config.NumberColumn("Product-days short", format="localized"),
                "average_stock_units": st.column_config.NumberColumn("Average stock (units)", format="localized"),
            },
        )
        rows = policy.set_index("forecast_method")
        model, average, naive = (
            rows.loc[name]
            for name in (metrics["forecasting"]["selected"], "Moving average (4 weeks)", "Naive (last week)")
        )
        st.markdown(
            f"The selected model meets slightly more demand than the four-week average ({model['fill_rate']:.1%} against {average['fill_rate']:.1%}) while holding "
            f"{1 - model['average_stock_units'] / average['average_stock_units']:.0%} less stock. Repeating last week's sales meets the most demand, but only because its large errors force "
            f"{naive['average_stock_units'] / model['average_stock_units'] - 1:.0%} more stock than the model. The low-bias choice also pays off: the lowest-WAPE XGBoost variant met "
            f"{rows.loc['XGBoost (log, absolute error)', 'fill_rate']:.1%}."
        )
        st.caption(
            "Opening stock, lead times and delays are simulated. This compares methods and is not an estimate of business savings."
        )
