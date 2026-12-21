import argparse
import random
import time
from datetime import datetime, timedelta

import httpx
import pandas as pd
from faker import Faker

from src.data.loader import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)

CARRIER_PRIORS = {
    "CAR0001": (0.404, 12000),
    "CAR0002": (0.346, 3100),
    "CAR0003": (0.322, 21700),
    "CAR0004": (0.321, 17600),
    "CAR0005": (0.254, 9000),
    "CAR0006": (0.260, 5600),
    "CAR0007": (0.258, 5700),
    "CAR0008": (0.416, 19700),
}


def load_hub_profiles(config_path="configs/config.yaml"):
    """Load real hub attributes from hubs.csv so synthetic orders stay consistent."""
    cfg = load_config(config_path)
    hubs_path = f"{cfg['data']['raw_dir']}/{cfg['data']['files']['hubs']}"
    hubs = pd.read_csv(hubs_path)
    return hubs.to_dict(orient="records")


def generate_shipment_batch(n=10, seed=42, hubs=None):
    """Generate n realistic, constraint-checked T0 shipment payloads using Faker."""
    if seed is None:
        seed = int(time.time())
    fake = Faker("en_IN")
    fake.seed_instance(seed)
    rng = random.Random(seed)
    hubs = hubs or load_hub_profiles()
    now = datetime.now().replace(second=0, microsecond=0)

    batch = []
    for _ in range(n):
        hub = rng.choice(hubs)
        carrier_id = rng.choice(list(CARRIER_PRIORS.keys()))
        carrier_sla_rate, carrier_delivs = CARRIER_PRIORS[carrier_id]

        service = rng.choices(["Standard", "Express"], weights=[0.80, 0.20])[0]
        payment_mode = rng.choices(
            ["COD", "Prepaid", "UPI", "Card"], weights=[0.39, 0.37, 0.16, 0.08]
        )[0]

        lead_hrs = round(rng.uniform(2.0, 47.5), 2)
        order_dt = now - timedelta(hours=lead_hrs)

        if service == "Express":
            distance = round(rng.uniform(15.0, 600.0), 1)
            promised_sla = float(rng.choice([24, 36, 48]))
        else:
            distance = round(rng.uniform(80.0, 2600.0), 1)
            promised_sla = float(rng.choice([72, 84, 96, 120, 144]))

        prior_orders = rng.randint(0, 6)
        prior_rtos = rng.randint(0, min(2, prior_orders))

        payload = {
            "shipment_id": f"LIVE_{fake.unique.numerify('######')}",
            "order_datetime": order_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "shipment_datetime": now.strftime("%Y-%m-%d %H:%M:%S"),
            "carrier_id": carrier_id,
            "origin_hub_id": hub["hub_id"],
            "shipping_service": service,
            "payment_mode": payment_mode,
            "order_channel": rng.choice(
                ["Mobile App", "Marketplace", "Website", "Retail Partner"]
            ),
            "product_category": rng.choice(
                [
                    "Fashion",
                    "Electronics",
                    "Home & Kitchen",
                    "Grocery",
                    "Beauty & Personal Care",
                ]
            ),
            "order_priority": rng.choices(
                ["Low", "Medium", "High"], weights=[0.58, 0.34, 0.08]
            )[0],
            "customer_type": rng.choices(
                ["Individual", "Small Business"], weights=[0.88, 0.12]
            )[0],
            "city_tier": rng.choices(["Tier 1", "Tier 2"], weights=[0.74, 0.26])[0],
            "hubtype": hub["hubtype"],
            "region_hub": hub["region"],
            "package_weight_kg": round(rng.uniform(0.4, 18.0), 2),
            "distance_km": distance,
            "promised_sla_hours": promised_sla,
            "order_value": round(rng.uniform(250.0, 15000.0), 2),
            "carrier_past_sla_rate": carrier_sla_rate,
            "item_count": rng.randint(1, 6),
            "daily_processecing_capacity": float(hub["daily_processecing_capacity"]),
            "carrier_past_deliv_count": carrier_delivs,
            "cust_prior_orders": prior_orders,
            "cust_prior_rto_count": prior_rtos,
            "hub_prior_shipments_today": rng.randint(
                0, int(hub["daily_processecing_capacity"])
            ),
        }
        batch.append(payload)

    logger.info(f"Generated {len(batch)} synthetic T0 shipments (seed={seed})")
    return batch


def push_batch_to_api(batch, api_url="http://127.0.0.1:8000"):
    """Send generated batch to FastAPI rolling FIFO queue (/queue/ingest)."""
    resp = httpx.post(f"{api_url.rstrip('/')}/queue/ingest", json=batch, timeout=15.0)
    resp.raise_for_status()
    result = resp.json()
    logger.info(f"Pushed batch to API -> {result}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simulate live T0 shipments.")
    parser.add_argument("-n", type=int, default=10, help="Number of Shipments")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument(
        "--api-url", default="http://127.0.0.1:8000", help="FastAPI URL"
    )
    args = parser.parse_args()

    orders = generate_shipment_batch(n=args.n, seed=args.seed)
    print(push_batch_to_api(orders, api_url=args.api_url))
