"""Print the result tables used in the README and docs/model_evaluation.md from the saved metrics."""

import _path  # noqa: F401

from src.data.store import load_report


def forecast_table(metrics: dict, split: str) -> str:
    rows = [r for r in metrics["forecasting"]["scores"] if r["split"] == split and r["horizon"] == "all"]
    lines = ["| Model | WAPE | MAE | RMSE | Bias |", "|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: r["wape"]):
        name = f"**{r['model']} (selected)**" if r["model"] == metrics["forecasting"]["selected"] else r["model"]
        lines.append(f"| {name} | {r['wape']:.1%} | {r['mae']:.1f} | {r['rmse']:.1f} | {r['bias']:+.1%} |")
    return "\n".join(lines)


def stockout_table(metrics: dict, split: str) -> str:
    rows = [r for r in metrics["stockout"]["scores"] if r["split"] == split]
    lines = ["| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 |", "|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: -r["pr_auc"]):
        name = f"**{r['model']} (selected)**" if r["model"] == metrics["stockout"]["selected"] else r["model"]
        lines.append(
            f"| {name} | {r['pr_auc']:.3f} | {r['roc_auc']:.3f} | {r['precision']:.1%} | {r['recall']:.1%} | {r['f1']:.3f} |"
        )
    return "\n".join(lines)


def policy_table(metrics: dict) -> str:
    lines = [
        "| Forecast inside the reorder rule | Demand met | Product-days short | Average stock (units) |",
        "|---|---|---|---|",
    ]
    for r in sorted(metrics["policy_backtest"], key=lambda r: -r["fill_rate"]):
        name = (
            f"**{r['forecast_method']} (selected)**"
            if r["forecast_method"] == metrics["forecasting"]["selected"]
            else r["forecast_method"]
        )
        lines.append(
            f"| {name} | {r['fill_rate']:.1%} | {r['stockout_product_days']:,} | {r['average_stock_units']:,.0f} |"
        )
    return "\n".join(lines)


def injection_table(anomalies: dict) -> str:
    lines = ["| Planted change | Planted | Found | By z-score | By Isolation Forest |", "|---|---|---|---|---|"]
    for r in anomalies["injection_test"]:
        lines.append(
            f"| {r['injected']} | {r['planted']} | {r['found_either']:.0%} | {r['found_z_score']:.0%} | {r['found_isolation_forest']:.0%} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    metrics, anomalies = load_report("model_metrics"), load_report("anomaly_metrics")
    for table in (
        forecast_table(metrics, "validation"),
        forecast_table(metrics, "test"),
        stockout_table(metrics, "test"),
        policy_table(metrics),
        injection_table(anomalies),
    ):
        print(table, end="\n\n")
