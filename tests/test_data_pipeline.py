import pandas as pd
import pytest

from src.data.cohort import build_base_table, build_model_cohorts
from src.data.validator import validate_all


@pytest.fixture
def valid_tables():
    """Minimal valid 2-row relational dataset for fast unit tests."""
    return {
        "customer": pd.DataFrame({"customer_id": ["C1", "C2"]}),
        "hubs": pd.DataFrame({"hub_id": ["H1", "H2"]}),
        "orders": pd.DataFrame(
            {
                "order_id": ["O1", "O2"],
                "customer_id": ["C1", "C2"],
                "order_datetime": pd.to_datetime(
                    ["2026-01-01 10:00", "2026-01-02 10:00"]
                ),
            }
        ),
        "shipment": pd.DataFrame(
            {
                "shipment_id": ["S1", "S2"],
                "order_id": ["O1", "O2"],
                "origin_hub_id": ["H1", "H2"],
                "shipment_datetime": pd.to_datetime(
                    ["2026-01-01 14:00", "2026-01-02 14:00"]
                ),
            }
        ),
        "attempts": pd.DataFrame(
            {
                "attempt_id": ["A1", "A2"],
                "shipment_id": ["S1", "S2"],
            }
        ),
        "financials": pd.DataFrame(
            {
                "financial_id": ["F1", "F2"],
                "shipment_id": ["S1", "S2"],
            }
        ),
        "outcomes": pd.DataFrame(
            {
                "outcome_id": ["OUT1", "OUT2"],
                "shipment_id": ["S1", "S2"],
                "delivery_datetime": pd.to_datetime(["2026-01-03 12:00", None]),
                "rto_datetime": pd.to_datetime([None, "2026-01-05 12:00"]),
            }
        ),
    }


def test_validate_all_passes_on_valid_data(valid_tables):
    assert validate_all(valid_tables) is True


def test_duplicate_pk_raises_error(valid_tables):
    valid_tables["orders"].loc[1, "order_id"] = "O1"  # Duplicate PK inject kiya
    with pytest.raises(ValueError, match="PK failed"):
        validate_all(valid_tables)


def test_orphan_fk_raises_error(valid_tables):
    valid_tables["shipment"].loc[0, "origin_hub_id"] = "H999"  # Fake hub inject kiya
    with pytest.raises(ValueError, match="FK failed"):
        validate_all(valid_tables)


def test_negative_chronology_raises_error(valid_tables):
    valid_tables["shipment"].loc[0, "shipment_datetime"] = pd.Timestamp(
        "2025-12-31 09:00"
    )
    with pytest.raises(ValueError, match="Chronology failed"):
        validate_all(valid_tables)


def test_unparsed_nat_timestamp_raises_error(valid_tables):
    valid_tables["orders"].loc[0, "order_datetime"] = pd.NaT
    with pytest.raises(ValueError, match="Unparsed timestamps"):
        validate_all(valid_tables)


def test_rto_before_shipment_raises_error(valid_tables):
    valid_tables["outcomes"].loc[1, "rto_datetime"] = pd.Timestamp("2026-01-01 00:00")
    with pytest.raises(ValueError, match="rto < shipment"):
        validate_all(valid_tables)


def test_cohort_filtering_and_leakage_guard():
    tables = {
        "customer": pd.DataFrame({"customer_id": ["C1"], "data_source": ["Synthetic"]}),
        "hubs": pd.DataFrame({"hub_id": ["H1"], "data_source": ["Synthetic"]}),
        "orders": pd.DataFrame(
            {
                "order_id": ["O1", "O2", "O3", "O4", "O5"],
                "customer_id": ["C1"] * 5,
                "order_datetime": pd.to_datetime(
                    [
                        "2026-11-10 10:00",
                        "2026-11-11 10:00",
                        "2026-11-12 10:00",
                        "2026-12-02 10:00",
                        "2026-12-03 10:00",
                    ]
                ),
                "data_source": ["Synthetic"] * 5,
            }
        ),
        "shipment": pd.DataFrame(
            {
                "shipment_id": ["S1", "S2", "S3", "S4", "S5"],
                "order_id": ["O1", "O2", "O3", "O4", "O5"],
                "origin_hub_id": ["H1"] * 5,
                "shipment_status": [
                    "Delivered",
                    "Returned",
                    "Cancelled",
                    "In_Transit",
                    "Delivered",
                ],
            }
        ),
        "outcomes": pd.DataFrame(
            {
                "shipment_id": ["S1", "S2", "S3", "S4", "S5"],
                "final_status": [
                    "Delivered",
                    "Returned",
                    "Cancelled",
                    "In_Transit",
                    "Delivered",
                ],
                "is_rto": [0, 1, 0, 0, 0],
                "is_sla_breach": [1, 0, 0, 0, 0],
                "delivery_datetime": pd.to_datetime(
                    ["2026-11-12", None, None, None, "2026-12-04"]
                ),
                "rto_datetime": pd.to_datetime([None, "2026-11-15", None, None, None]),
            }
        ),
    }
    config = {
        "cohort": {
            "mature_cutoff_month": "2026-11",
            "sla_valid_statuses": ["Delivered"],
            "rto_valid_statuses": ["Delivered", "Returned"],
        }
    }

    df_base = build_base_table(tables)
    cohorts = build_model_cohorts(df_base, config)

    assert list(cohorts["sla"]["shipment_id"]) == ["S1"]
    assert list(cohorts["rto"]["shipment_id"]) == ["S1", "S2"]
    assert list(cohorts["open"]["shipment_id"]) == ["S4"]
    for bad_col in [
        "shipment_status",
        "delivery_datetime",
        "rto_datetime",
        "data_source",
    ]:
        assert bad_col not in df_base.columns
