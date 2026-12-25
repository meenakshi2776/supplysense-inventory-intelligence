"""The published result tables must match the saved metrics."""

from results_tables import forecast_table, injection_table, policy_table, stockout_table

from src.data.store import load_report
from src.settings import ROOT


def test_readme_results_match_saved_metrics():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    metrics = load_report("model_metrics")
    for table in (forecast_table(metrics, "test"), stockout_table(metrics, "test"), policy_table(metrics)):
        assert table in readme


def test_evaluation_doc_matches_saved_metrics():
    text = (ROOT / "docs" / "model_evaluation.md").read_text(encoding="utf-8")
    metrics = load_report("model_metrics")
    for table in (
        forecast_table(metrics, "validation"),
        stockout_table(metrics, "validation"),
        injection_table(load_report("anomaly_metrics")),
    ):
        assert table in text
