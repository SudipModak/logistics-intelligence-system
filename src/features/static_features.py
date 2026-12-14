import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def add_static_features(df):
    """Add leakage-free T0 (pre-dispatch) promise, payment, and calendar features."""
    out = df.copy()

    for col in ["order_datetime", "shipment_datetime"]:
        out[col] = pd.to_datetime(out[col])

    # 1. Promise Pressure features (EDA Section 5 discovery)
    out["order_to_ship_hrs"] = (
        out["shipment_datetime"] - out["order_datetime"]
    ).dt.total_seconds() / 3600.0
    out["remaining_sla_hrs"] = out["promised_sla_hours"] - out["order_to_ship_hrs"]
    out["sla_consumed_ratio"] = out["order_to_ship_hrs"] / out[
        "promised_sla_hours"
    ].clip(lower=1.0)
    out["required_speed_kmph"] = out["distance_km"] / out["remaining_sla_hrs"].clip(
        lower=1.0
    )

    # 2. Dominant RTO signal
    out["is_cod"] = (out["payment_mode"] == "COD").astype(int)

    # 3. Dispatch calendar features
    out["dispatch_hour"] = out["shipment_datetime"].dt.hour
    out["dispatch_day_of_week"] = out["shipment_datetime"].dt.day_of_week
    out["is_weekend_dispatch"] = (out["dispatch_day_of_week"] >= 5).astype(int)

    logger.info(f"Added 8 static T0 features -> shape={out.shape}")
    return out
