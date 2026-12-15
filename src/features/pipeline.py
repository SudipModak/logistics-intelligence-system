from src.features.historical_features import (
    add_carrier_history,
    add_customer_history,
    add_hub_history,
)
from src.features.static_features import add_static_features
from src.utils.logger import get_logger

logger = get_logger(__name__)

NUMERIC_FEATURES = [
    "package_weight_kg",
    "distance_km",
    "promised_sla_hours",
    "order_value",
    "item_count",
    "daily_processecing_capacity",
    "order_to_ship_hrs",
    "remaining_sla_hrs",
    "sla_consumed_ratio",
    "required_speed_kmph",
    "is_cod",
    "dispatch_hour",
    "dispatch_day_of_week",
    "is_weekend_dispatch",
    "carrier_past_deliv_count",
    "carrier_past_sla_rate",
    "cust_prior_orders",
    "cust_prior_rto_count",
    "cust_has_prior_rto",
    "hub_prior_shipments_today",
    "hub_load_ratio",
]

CATEGORICAL_FEATURES = [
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
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_features(df, raw_tables, config):
    """Run static + point-in-time historical feature pipeline with leakage check."""
    forbidden = set(config["leakage"]["forbidden_t0_columns"])
    leaked = set(FEATURE_COLUMNS).intersection(forbidden)
    if leaked:
        raise ValueError(f"Leakage detected in FEATURE_COLUMNS: {leaked}")

    out = add_static_features(df)
    out = add_carrier_history(out, raw_tables["shipment"], raw_tables["outcomes"])
    out = add_customer_history(
        out, raw_tables["orders"], raw_tables["shipment"], raw_tables["outcomes"]
    )
    out = add_hub_history(out, raw_tables["shipment"])

    logger.info(f"Features pipeline complete: {len(FEATURE_COLUMNS)} feature ready")

    return out


def chronological_split(df, train_end="2026-06", val_end="2026-09"):
    """Split mature cohort by order_month into train, val, and test DataFrames."""
    train = df[df["order_month"] <= train_end].copy()
    val = df[(df["order_month"] > train_end) & (df["order_month"] <= val_end)].copy()
    test = df[df["order_month"] > val_end].copy()

    logger.info(
        f"Chronological split -> train={len(train):,}, val={len(val):,}, test={len(test):,}"
    )

    return train, val, test
