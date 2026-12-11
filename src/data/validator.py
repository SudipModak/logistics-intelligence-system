from src.utils.logger import get_logger

logger = get_logger(__name__)

PK_MAP = {
    "customer": "customer_id",
    "orders": "order_id",
    "hubs": "hub_id",
    "shipment": "shipment_id",
    "attempts": "attempt_id",
    "financials": "financial_id",
    "outcomes": "outcome_id",
}

FK_CHECKS = [
    ("orders", "customer_id", "customer", "customer_id"),
    ("shipment", "order_id", "orders", "order_id"),
    ("shipment", "origin_hub_id", "hubs", "hub_id"),
    ("attempts", "shipment_id", "shipment", "shipment_id"),
    ("financials", "shipment_id", "shipment", "shipment_id"),
    ("outcomes", "shipment_id", "shipment", "shipment_id"),
]


def check_primary_keys(tables):
    """Check that every table's primary key has 0 nulls and 0 duplicates."""
    errors = []
    for name, pk in PK_MAP.items():
        df = tables[name]
        nulls = int(df[pk].isna().sum())
        dups = int(len(df) - df[pk].nunique(dropna=False))
        if nulls > 0 or dups > 0:
            errors.append(f"PK failed on {name}.{pk}: nulls={nulls}, duplicates={dups}")
    return errors


def check_foreign_keys(tables):
    """Check that all foreign keys exist in their parent table."""
    errors = []
    for child, fk, parent, pk in FK_CHECKS:
        missing = int((~tables[child][fk].isin(tables[parent][pk])).sum())
        if missing > 0:
            errors.append(
                f"FK failed on {child}.{fk} -> {parent}.{pk}: missing={missing}"
            )
    return errors


def check_chronology(tables):
    """Check timestamp parsing and order <= shipment <= delivery/rto chronology."""
    errors = []
    df = (
        tables["shipment"][["shipment_id", "order_id", "shipment_datetime"]]
        .merge(tables["orders"][["order_id", "order_datetime"]], on="order_id", how="left")
        .merge(
            tables["outcomes"][["shipment_id", "delivery_datetime", "rto_datetime"]],
            on="shipment_id",
            how="left",
        )
    )

    
    if df["order_datetime"].isna().any() or df["shipment_datetime"].isna().any():
        errors.append(
            f"Unparsed timestamps: order_na={int(df['order_datetime'].isna().sum())}, "
            f"ship_na={int(df['shipment_datetime'].isna().sum())}"
        )

    bad_ship = int((df["shipment_datetime"] < df["order_datetime"]).sum())
    if bad_ship > 0:
        errors.append(f"Chronology failed: {bad_ship} rows have shipment < order time")

    delivered = df.dropna(subset=["delivery_datetime"])
    bad_deliv = int((delivered["delivery_datetime"] < delivered["shipment_datetime"]).sum())
    if bad_deliv > 0:
        errors.append(f"Chronology failed: {bad_deliv} rows have delivery < shipment time")

    returned = df.dropna(subset=["rto_datetime"])
    bad_rto = int((returned["rto_datetime"] < returned["shipment_datetime"]).sum())
    if bad_rto > 0:
        errors.append(f"Chronology failed: {bad_rto} rows have rto < shipment time")

    return errors

def validate_all(tables):
    """Run all quality gates; raise ValueError if any check fails."""
    logger.info("Running Data Validation gates (PK,FK,Chronology)....")
    errors = (
        check_primary_keys(tables)
        + check_foreign_keys(tables)
        + check_chronology(tables)
    )
    if errors:
        for err in errors:
            logger.error(err)
        raise ValueError("Data validation failed:\n" + "\n".join(errors))
    logger.info("All data validation gates passed")
    return True
