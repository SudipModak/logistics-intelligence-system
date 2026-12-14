import pandas as pd

from src.features.historical_features import (
    add_carrier_history,
    add_customer_history,
    add_hub_history,
)
from src.features.static_features import add_static_features


def test_carrier_history_no_future_leakage():
    """S1 delivers on Jan 3; S2 dispatched Jan 2 must NOT see S1's outcome."""
    df = pd.DataFrame(
        {
            "shipment_id": ["S1", "S2", "S3"],
            "carrier_id": ["CAR1", "CAR1", "CAR1"],
            "shipment_datetime": pd.to_datetime(
                [
                    "2026-01-01 10:00",
                    "2026-01-02 10:00",
                    "2026-01-04 10:00",
                ]
            ),
        }
    )
    raw_shipment = df[["shipment_id", "carrier_id"]].copy()
    raw_outcomes = pd.DataFrame(
        {
            "shipment_id": ["S1", "S2", "S3"],
            "final_status": ["Delivered", "Delivered", "Delivered"],
            "delivery_datetime": pd.to_datetime(
                [
                    "2026-01-03 10:00",
                    "2026-01-05 10:00",
                    "2026-01-06 10:00",
                ]
            ),
            "is_sla_breach": [1, 0, 0],
        }
    )
    out = add_carrier_history(df, raw_shipment, raw_outcomes).set_index("shipment_id")
    assert out.loc["S1", "carrier_past_deliv_count"] == 0
    assert out.loc["S2", "carrier_past_deliv_count"] == 0  # Jan 2 < Jan 3 delivery!
    assert out.loc["S3", "carrier_past_deliv_count"] == 1  # Jan 4 > Jan 3 delivery!


def test_customer_rto_history_respects_rto_datetime():
    """Order 2 (Jan 3) must see prior_orders=1, but prior_rto_count=0 because O1 returns Jan 5."""
    raw_orders = pd.DataFrame(
        {
            "order_id": ["O1", "O2", "O3"],
            "customer_id": ["C1", "C1", "C1"],
            "order_datetime": pd.to_datetime(
                [
                    "2026-01-01 09:00",
                    "2026-01-03 09:00",
                    "2026-01-06 09:00",
                ]
            ),
        }
    )
    raw_shipment = pd.DataFrame(
        {
            "shipment_id": ["S1", "S2", "S3"],
            "order_id": ["O1", "O2", "O3"],
        }
    )
    raw_outcomes = pd.DataFrame(
        {
            "shipment_id": ["S1", "S2", "S3"],
            "is_rto": [1, 0, 0],
            "rto_datetime": pd.to_datetime(["2026-01-05 12:00", None, None]),
        }
    )
    df = pd.DataFrame(
        {
            "shipment_id": ["S1", "S2", "S3"],
            "order_id": ["O1", "O2", "O3"],
            "customer_id": ["C1", "C1", "C1"],
            "shipment_datetime": pd.to_datetime(
                [
                    "2026-01-01 12:00",
                    "2026-01-03 12:00",
                    "2026-01-06 12:00",
                ]
            ),
        }
    )

    out = add_customer_history(df, raw_orders, raw_shipment, raw_outcomes).set_index(
        "order_id"
    )
    assert out.loc["O2", "cust_prior_orders"] == 1
    assert out.loc["O2", "cust_prior_rto_count"] == 0  # Jan 3 < Jan 5 RTO!
    assert out.loc["O3", "cust_prior_orders"] == 2
    assert out.loc["O3", "cust_prior_rto_count"] == 1  # Jan 6 > Jan 5 RTO!


def test_hub_congestion_and_static_speed_clipping():
    """Verify same-day hub order count is past-only and negative remaining SLA clips safely."""
    df = pd.DataFrame(
        {
            "shipment_id": ["S1", "S2"],
            "origin_hub_id": ["H1", "H1"],
            "order_datetime": pd.to_datetime(["2026-01-01 00:00", "2026-01-01 08:00"]),
            "shipment_datetime": pd.to_datetime(
                ["2026-01-02 06:00", "2026-01-02 11:00"]
            ),
            "promised_sla_hours": [24, 48],
            "distance_km": [100.0, 200.0],
            "payment_mode": ["COD", "Prepaid"],
            "daily_processecing_capacity": [10, 10],
        }
    )
    raw_shipment = df[["shipment_id", "origin_hub_id", "shipment_datetime"]].copy()

    out = add_static_features(df)
    out = add_hub_history(out, raw_shipment).set_index("shipment_id")

    assert out.loc["S1", "hub_prior_shipments_today"] == 0
    assert out.loc["S2", "hub_prior_shipments_today"] == 1
    assert out.loc["S2", "hub_load_ratio"] == 0.1
    assert out.loc["S1", "remaining_sla_hrs"] < 0
    assert out.loc["S1", "required_speed_kmph"] == 100.0  # clipped lower=1.0
    assert out.loc["S1", "is_cod"] == 1
    assert out.loc["S2", "is_cod"] == 0
