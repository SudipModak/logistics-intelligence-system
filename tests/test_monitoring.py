import pandas as pd

from src.monitoring.drift import MONITORED_COLUMNS, generate_drift_report


def _sample_df(shift=0.0):
    rows = []
    for i in range(12):
        row = {col: float((i % 5) + shift) for col in MONITORED_COLUMNS}
        for cat in [
            "carrier_id",
            "origin_hub_id",
            "shipping_service",
            "payment_mode",
            "order_channel",
            "product_category",
            "order_priority",
            "customer_type",
            "city_tier",
            "hubtype",
            "region_hub",
        ]:
            row[cat] = f"{cat}_shifted" if shift > 0 else f"{cat}_{i % 2}"
        rows.append(row)
    return pd.DataFrame(rows)


def test_drift_report_detects_no_drift_on_identical_data(tmp_path):
    df = _sample_df(shift=0.0)
    summary = generate_drift_report(
        df,
        df,
        output_html=tmp_path / "drift.html",
        output_json=tmp_path / "drift.json",
    )
    assert summary["drifted_columns"] == 0
    assert summary["dataset_drift_detected"] is False
    assert (tmp_path / "drift.html").exists()
    assert (tmp_path / "drift.json").exists()


def test_drift_report_flags_shifted_data(tmp_path):
    ref = _sample_df(shift=0.0)
    cur = _sample_df(shift=500.0)
    summary = generate_drift_report(
        ref,
        cur,
        output_html=tmp_path / "drift_shift.html",
        output_json=tmp_path / "drift_shift.json",
    )
    assert summary["drifted_columns"] > 0
    assert summary["dataset_drift_detected"] is True
