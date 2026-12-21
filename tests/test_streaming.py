from types import SimpleNamespace

import pandas as pd

from src.api.app import ShipmentInput
from src.streaming.kafka_consumer import consume_and_ingest
from src.streaming.kafka_producer import publish_shipments
from src.streaming.simulator import generate_shipment_batch, push_batch_to_api

DUMMY_HUBS = [
    {
        "hub_id": "HUB001",
        "city_tier": "Tier 1",
        "hubtype": "Fulfillment Center",
        "region": "West",
        "daily_processecing_capacity": 500,
    }
]


def test_generate_shipment_batch_schema_and_constraints():
    batch = generate_shipment_batch(n=5, seed=42, hubs=DUMMY_HUBS)
    assert len(batch) == 5

    for row in batch:
        # Must satisfy the exact FastAPI /queue/ingest Pydantic contract
        validated = ShipmentInput(**row)
        assert validated.cust_prior_rto_count <= validated.cust_prior_orders
        assert pd.to_datetime(validated.shipment_datetime) >= pd.to_datetime(
            validated.order_datetime
        )


def test_generate_shipment_batch_deterministic_seed():
    batch_a = generate_shipment_batch(n=3, seed=99, hubs=DUMMY_HUBS)
    batch_b = generate_shipment_batch(n=3, seed=99, hubs=DUMMY_HUBS)
    assert batch_a == batch_b


def test_push_batch_to_api_offline(monkeypatch):
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"ingested": 2, "queue_size": 10}

    def fake_post(url, json, timeout):
        captured["url"] = url
        captured["count"] = len(json)
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr("src.streaming.simulator.httpx.post", fake_post)

    batch = generate_shipment_batch(n=2, seed=7, hubs=DUMMY_HUBS)
    result = push_batch_to_api(batch, api_url="http://fake-api:8000/")

    assert captured["url"] == "http://fake-api:8000/queue/ingest"
    assert captured["count"] == 2
    assert result == {"ingested": 2, "queue_size": 10}


def test_publish_shipments_to_fake_kafka():
    class FakeProducer:
        def __init__(self):
            self.sent = []
            self.flushed = False

        def send(self, topic, key, value):
            self.sent.append((topic, key, value))

        def flush(self):
            self.flushed = True

    prod = FakeProducer()
    batch = generate_shipment_batch(n=2, seed=42, hubs=DUMMY_HUBS)
    count = publish_shipments(batch, topic="shipments.live", producer=prod)

    assert count == 2
    assert prod.flushed is True
    assert len(prod.sent) == 2
    assert prod.sent[0][0] == "shipments.live"


def test_consume_and_ingest_microbatch():
    batch = generate_shipment_batch(n=2, seed=42, hubs=DUMMY_HUBS)

    class FakeConsumer:
        def poll(self, timeout_ms=0, max_records=None):
            return {"tp0": [SimpleNamespace(value=row) for row in batch]}

    pushed = []
    total = consume_and_ingest(
        api_url="http://fake-api:8000",
        max_polls=1,
        consumer=FakeConsumer(),
        sender=lambda rows, api_url: pushed.append((api_url, len(rows))),
    )

    assert total == 2
    assert pushed == [("http://fake-api:8000", 2)]
