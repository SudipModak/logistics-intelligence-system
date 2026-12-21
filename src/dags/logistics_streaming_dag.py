import os
import sys
import time
from datetime import datetime, timedelta

import httpx
from airflow import DAG
from airflow.operators.python import PythonOperator

PROJECT_ROOT = os.getenv("LOGISTICS_PROJECT_ROOT", "/opt/airflow/project")
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.streaming.kafka_producer import publish_shipments
from src.streaming.simulator import generate_shipment_batch


def run_producer_task(**context):
    """Generate 25 fresh T0 Faker orders and publish them to Kafka."""
    os.chdir(PROJECT_ROOT)
    batch = generate_shipment_batch(n=25, seed=None)
    count = publish_shipments(batch)
    return f"Published {count} shipments to Kafka"


def verify_api_health_task(**context):
    """Give consumer a moment to ingest and confirm FastAPI queue health."""
    time.sleep(3)
    api_url = os.getenv("LOGISTICS_API_URL", "http://api:8000").rstrip("/")
    resp = httpx.get(f"{api_url}/health", timeout=10.0)
    resp.raise_for_status()
    return resp.json()


default_args = {"owner": "sudip", "retries": 1, "retry_delay": timedelta(minutes=1)}

with DAG(
    dag_id="logistics_streaming_pipeline",
    default_args=default_args,
    description="Generate Faker shipments every 5 min -> Kafka -> FastAPI FIFO queue",
    schedule="*/5 * * * *",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    tags=["logistics", "kafka", "streaming"],
) as dag:
    publish_task = PythonOperator(
        task_id="publish_faker_shipments_to_kafka",
        python_callable=run_producer_task,
    )
    verify_task = PythonOperator(
        task_id="verify_fastapi_queue_health",
        python_callable=verify_api_health_task,
    )
    publish_task >> verify_task
