import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def add_carrier_history(df, raw_shipment, raw_outcomes, prior_rate=0.338, smoothing=20):
    """Add leakage-safe past-only carrier delivery count and smoothed SLA breach rate."""
    out = df.copy()
    out["shipment_datetime"] = pd.to_datetime(out["shipment_datetime"])

    # 1. Past completed deliveries timeline banao (sirf jinki delivery ho chuki hai)
    delivered = raw_outcomes[raw_outcomes["final_status"] == "Delivered"][
        ["shipment_id", "delivery_datetime", "is_sla_breach"]
    ].copy()
    delivered["delivery_datetime"] = pd.to_datetime(delivered["delivery_datetime"])
    delivered = delivered.merge(
        raw_shipment[["shipment_id", "carrier_id"]], on="shipment_id", how="left"
    ).dropna(subset=["delivery_datetime"])

    # 2. Delivery time ke order me lagao aur har carrier ka running total nikalo
    delivered = delivered.sort_values("delivery_datetime")
    delivered["cum_deliv"] = delivered.groupby("carrier_id").cumcount() + 1
    delivered["cum_breach"] = delivered.groupby("carrier_id")["is_sla_breach"].cumsum()

    # 3. Har shipment ke liye strictly usse PEHLE ki latest delivery match karo
    out = out.sort_values("shipment_datetime")
    merged = pd.merge_asof(
        out,
        delivered[["delivery_datetime", "carrier_id", "cum_deliv", "cum_breach"]],
        left_on="shipment_datetime",
        right_on="delivery_datetime",
        by="carrier_id",
        direction="backward",
        allow_exact_matches=False,
    )

    cum_deliv = merged["cum_deliv"].fillna(0)
    cum_breach = merged["cum_breach"].fillna(0)

    merged["carrier_past_deliv_count"] = cum_deliv.astype(int)
    merged["carrier_past_sla_rate"] = (cum_breach + smoothing * prior_rate) / (
        cum_deliv + smoothing
    )

    merged = merged.drop(columns=["delivery_datetime", "cum_deliv", "cum_breach"])
    logger.info("Added leakage-safe carrier history features")
    return merged


def add_customer_history(df, raw_orders, raw_shipment, raw_outcomes):
    """Add leakage-safe prior order count and confirmed past RTO count (rto_datetime < T0)."""
    out = df.copy()
    out["shipment_datetime"] = pd.to_datetime(out["shipment_datetime"])

    # 1. Total prior orders (saari orders se, order_datetime ke order me)
    orders_sorted = raw_orders[["order_id", "customer_id", "order_datetime"]].copy()
    orders_sorted["order_datetime"] = pd.to_datetime(orders_sorted["order_datetime"])
    orders_sorted = orders_sorted.sort_values(
        ["customer_id", "order_datetime", "order_id"]
    )
    orders_sorted["cust_prior_orders"] = orders_sorted.groupby("customer_id").cumcount()

    out = out.merge(
        orders_sorted[["order_id", "cust_prior_orders"]], on="order_id", how="left"
    )

    # 2. Confirmed past RTOs (sirf jinka rto_datetime < current shipment_datetime)
    rto_events = raw_outcomes[raw_outcomes["is_rto"] == 1][
        ["shipment_id", "rto_datetime"]
    ].copy()
    rto_events["rto_datetime"] = pd.to_datetime(rto_events["rto_datetime"])
    rto_events = (
        rto_events.merge(
            raw_shipment[["shipment_id", "order_id"]], on="shipment_id", how="left"
        )
        .merge(raw_orders[["order_id", "customer_id"]], on="order_id", how="left")
        .dropna(subset=["rto_datetime"])
        .sort_values("rto_datetime")
    )
    rto_events["cum_rto"] = rto_events.groupby("customer_id").cumcount() + 1

    out = out.sort_values("shipment_datetime")
    merged = pd.merge_asof(
        out,
        rto_events[["rto_datetime", "customer_id", "cum_rto"]],
        left_on="shipment_datetime",
        right_on="rto_datetime",
        by="customer_id",
        direction="backward",
        allow_exact_matches=False,
    )

    merged["cust_prior_rto_count"] = merged["cum_rto"].fillna(0).astype(int)
    merged["cust_has_prior_rto"] = (merged["cust_prior_rto_count"] > 0).astype(int)
    merged = merged.drop(columns=["rto_datetime", "cum_rto"])

    logger.info("Added leakage-safe customer history features")
    return merged


def add_hub_history(df, raw_shipment):
    """Add leakage-safe same-day prior hub load and capacity utilization ratio."""
    out = df.copy()

    ship_sorted = raw_shipment[
        ["shipment_id", "origin_hub_id", "shipment_datetime"]
    ].copy()
    ship_sorted["shipment_datetime"] = pd.to_datetime(ship_sorted["shipment_datetime"])
    ship_sorted["dispatch_date"] = ship_sorted["shipment_datetime"].dt.date
    ship_sorted = ship_sorted.sort_values(
        ["origin_hub_id", "shipment_datetime", "shipment_id"]
    )

    # Count only parcels dispatched from this hub EARLIER on the same day
    ship_sorted["hub_prior_shipments_today"] = ship_sorted.groupby(
        ["origin_hub_id", "dispatch_date"]
    ).cumcount()

    out = out.merge(
        ship_sorted[["shipment_id", "hub_prior_shipments_today"]],
        on="shipment_id",
        how="left",
    )
    out["hub_load_ratio"] = out["hub_prior_shipments_today"] / out[
        "daily_processecing_capacity"
    ].clip(lower=1.0)

    logger.info("Added leakage-safe hub congestion features")
    return out
