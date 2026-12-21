import argparse
import json
import os

from kafka import KafkaProducer

from src.streaming.simulator import generate_shipment_batch
from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_TOPIC = "shipments.live"
DEFAULT_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "127.0.0.1:9092")


def create_producer(bootstrap_servers=DEFAULT_BOOTSTRAP):
    """Create a KafkaProducer that serializes keys/JSON dicts to UTF-8 bytes."""
    return KafkaProducer(
        bootstrap_servers=bootstrap_servers,
        key_serializer=lambda k: str(k).encode("utf-8"),
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )


def publish_shipments(
    batch,
    topic=DEFAULT_TOPIC,
    bootstrap_servers=DEFAULT_BOOTSTRAP,
    producer=None,
):
    """Send a list of shipment dicts to Kafka topic and flush."""
    own_producer = producer is None
    client = create_producer(bootstrap_servers) if own_producer else producer

    try:
        for order in batch:
            client.send(topic, key=order["shipment_id"], value=order)
        client.flush()
        logger.info(f"Published {len(batch)} shipments to Kafka topic '{topic}'")
        return len(batch)
    finally:
        if own_producer:
            client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Publish Faker T0 orders to Kafka.")
    parser.add_argument("-n", type=int, default=10)
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--bootstrap", default=DEFAULT_BOOTSTRAP)
    args = parser.parse_args()

    orders = generate_shipment_batch(n=args.n, seed=None)
    print(
        "Published:",
        publish_shipments(orders, topic=args.topic, bootstrap_servers=args.bootstrap),
    )
