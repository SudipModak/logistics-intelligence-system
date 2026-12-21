import argparse
import json
import os

from kafka import KafkaConsumer

from src.streaming.kafka_producer import DEFAULT_BOOTSTRAP, DEFAULT_TOPIC
from src.streaming.simulator import push_batch_to_api
from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_API_URL = os.getenv("LOGISTICS_API_URL", "http://127.0.0.1:8000")


def create_consumer(
    topic=DEFAULT_TOPIC,
    bootstrap_servers=DEFAULT_BOOTSTRAP,
    group_id="logistics-scoring-group",
):
    """Create a KafkaConsumer that decodes UTF-8 JSON payloads."""
    return KafkaConsumer(
        topic,
        bootstrap_servers=bootstrap_servers,
        group_id=group_id,
        auto_offset_reset="earliest",
        value_deserializer=lambda m: json.loads(m.decode("utf-8")),
    )


def consume_and_ingest(
    topic=DEFAULT_TOPIC,
    bootstrap_servers=DEFAULT_BOOTSTRAP,
    api_url=DEFAULT_API_URL,
    max_polls=None,
    consumer=None,
    sender=None,
):
    """Poll Kafka micro-batches and push them to FastAPI /queue/ingest."""
    own_consumer = consumer is None
    client = create_consumer(topic, bootstrap_servers) if own_consumer else consumer
    push_fn = sender if sender is not None else push_batch_to_api

    polls = 0
    total_ingested = 0

    try:
        while max_polls is None or polls < max_polls:
            records = client.poll(timeout_ms=2000, max_records=50)
            polls += 1
            batch = [msg.value for msgs in records.values() for msg in msgs]
            if not batch:
                continue
            push_fn(batch, api_url=api_url)
            total_ingested += len(batch)
            logger.info(
                f"Consumed & ingested {len(batch)} orders (total={total_ingested})"
            )
        return total_ingested
    finally:
        if own_consumer:
            client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Consume Kafka shipments into FastAPI."
    )
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--bootstrap", default=DEFAULT_BOOTSTRAP)
    parser.add_argument("--api-url", default=DEFAULT_API_URL)
    args = parser.parse_args()

    consume_and_ingest(
        topic=args.topic,
        bootstrap_servers=args.bootstrap,
        api_url=args.api_url,
    )
