import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.app import app
from src.explainability.decision_engine import build_action_queue
from src.features.pipeline import FEATURE_COLUMNS
from src.models.finalize import build_winner_pipeline

SAMPLE_PAYLOAD = {
    "shipment_id": "API_NEW_01",
    "order_datetime": "2026-12-18 08:00:00",
    "shipment_datetime": "2026-12-19 06:00:00",
    "carrier_id": "CAR0008",
    "origin_hub_id": "HUB011",
    "package_weight_kg": 2.5,
    "distance_km": 180.0,
    "promised_sla_hours": 24.0,
    "order_value": 2400.0,
    "cust_prior_rto_count": 1,
}


def _dummy_feature_df(n=12):
    rows = []
    for i in range(n):
        row = {c: 1.0 if i % 2 == 0 else 0.2 for c in FEATURE_COLUMNS}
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
            row[cat] = f"{cat}_{i % 2}"
        row["shipment_id"] = f"OLD_{i}"
        row["order_datetime"] = "2026-12-18 08:00:00"
        row["shipment_datetime"] = "2026-12-18 12:00:00"
        rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture
def api_client():
    df = _dummy_feature_df(12)
    y_sla = pd.Series([i % 2 for i in range(12)])
    y_rto = pd.Series([1 if i % 4 == 0 else 0 for i in range(12)])
    cfg = {
        "costs_inr": {
            "sla_breach_incremental_loss": 42.06,
            "rto_incremental_loss": 226.29,
        }
    }

    sla_m = build_winner_pipeline("HistGB", seed=42).fit(df[FEATURE_COLUMNS], y_sla)
    rto_m = build_winner_pipeline("LogisticRegression", seed=42).fit(
        df[FEATURE_COLUMNS], y_rto
    )

    initial_q = build_action_queue(df.head(2), sla_m, rto_m, cfg)
    initial_q["_seq"] = [1, 2]

    app.state.config = cfg
    app.state.sla_model = sla_m
    app.state.rto_model = rto_m
    app.state.queue_df = initial_q
    app.state.max_queue_size = 2
    app.state.next_seq = 3
    return TestClient(app)


def test_health_and_input_validation(api_client):
    r = api_client.get("/health")
    assert r.status_code == 200
    assert r.json()["models_loaded"] is True
    assert r.json()["queue_size"] == 2

    bad = dict(SAMPLE_PAYLOAD, distance_km=-10.0)
    assert api_client.post("/predict", json=bad).status_code == 422


def test_predict_and_fifo_queue_ingest(api_client):
    pred = api_client.post("/predict", json=SAMPLE_PAYLOAD)
    assert pred.status_code == 200
    body = pred.json()
    assert 0.0 <= body["p_sla"] <= 1.0
    assert body["shipment_id"] == "API_NEW_01"

    ing = api_client.post("/queue/ingest", json=[SAMPLE_PAYLOAD])
    assert ing.status_code == 200
    assert ing.json()["queue_size"] == 2

    q = api_client.get("/queue?limit=10").json()
    ids = [item["shipment_id"] for item in q["items"]]
    assert "API_NEW_01" in ids
