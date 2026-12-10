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
    """Check that order <= shipment <= delivery timestamps have no negative gaps."""
    errors = []
    df = (
        tables["shipment"][["shipment_id", "order_id", "shipment_datetime"]]
        .merge(
            tables["orders"][["order_id", "order_datetime"]], on="order_id", how="left"
        )
        .merge(
            tables["outcomes"][["shipment_id", "delivery_datetime"]],
            on="shipment_id",
            how="left",
        )
    )

    bad_ship = int((df["shipment_datetime"] < df["order_datetime"]).sum())
    if bad_ship > 0:
        errors.append(f"Chronology failed: {bad_ship} rows have shipment < order time")

    delivered = df.dropna(subset=["delivery_datetime"])
    bad_deliv = int(
        (delivered["delivery_datetime"] < delivered["shipment_datetime"]).sum()
    )
    if bad_deliv > 0:
        errors.append(
            f"Chronology failed: {bad_deliv} rows have delivery < shipment time"
        )

    return errors


def validate_all(tables):
    """Run all quality gates; raise ValueError if any check fails."""
    errors = (
        check_primary_keys(tables)
        + check_foreign_keys(tables)
        + check_chronology(tables)
    )
    if errors:
        raise ValueError("Data validation failed:\n" + "\n".join(errors))
    return True
