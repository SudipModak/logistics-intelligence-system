from pathlib import Path

from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_base_table(tables):
    """Merge shipment, orders, customer, hubs, and outcomes at 1-to-1 shipment grain."""
    df = (
        tables["shipment"]
        .drop(columns=["shipment_status"])
        .merge(
            tables["orders"].drop(columns=["data_source"]), on="order_id", how="inner"
        )
        .merge(
            tables["customer"].drop(columns=["data_source"]),
            on="customer_id",
            how="inner",
        )
        .merge(
            tables["hubs"].drop(columns=["data_source"]),
            left_on="origin_hub_id",
            right_on="hub_id",
            how="left",
            suffixes=("", "_hub"),
        )
        .merge(
            tables["outcomes"][
                ["shipment_id", "final_status", "is_rto", "is_sla_breach"]
            ],
            on="shipment_id",
            how="inner",
        )
    )
    expected = len(tables["shipment"])
    if len(df) != expected:
        raise ValueError(
            f"Join grain broken: expected {expected} rows , got{len(df)}rows"
        )

    df["order_month"] = df["order_datetime"].dt.to_period("M").astype(str)
    logger.info(f"Built base table: {len(df):,}rows, {df.shape[1]} cols ")
    return df


def build_model_cohorts(df_base, config):
    """Split base table into mature SLA, mature RTO, and open live-scoring cohorts."""
    cutoff = config["cohort"]["mature_cutoff_month"]
    df_mature = df_base[df_base["order_month"] <= cutoff]

    sla_statuses = config["cohort"]["sla_valid_statuses"]
    rto_statuses = config["cohort"]["rto_valid_statuses"]
    open_statuses = ["Pending Dispatch", "In_Transit", "Out for Delivery"]

    cohorts = {
        "sla": df_mature[df_mature["final_status"].isin(sla_statuses)].copy(),
        "rto": df_mature[df_mature["final_status"].isin(rto_statuses)].copy(),
        "open": df_base[df_base["final_status"].isin(open_statuses)].copy(),
    }

    for name, cdf in cohorts.items():
        logger.info(f"Cohort '{name}': {len(cdf):,} rows")
    return cohorts


def save_cohorts(cohorts, config, base_dir="."):
    """Save SLA, RTO, and open cohorts as CSV files in processed_dir."""
    out_dir = Path(base_dir) / config["data"]["processed_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = {}
    for name, df in cohorts.items():
        path = out_dir / f"{name}_cohort.csv"
        df.to_csv(path, index=False)
        logger.info(f"Saved '{name}' cohort to {path}")
        saved_paths[name] = path
    return saved_paths
