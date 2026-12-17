import pandas as pd

from src.explainability.decision_engine import _pick_action, build_action_queue
from src.features.pipeline import FEATURE_COLUMNS
from src.models.finalize import build_winner_pipeline


def test_pick_action_routing_rules():
    assert (
        _pick_action(
            {
                "p_sla": 0.60,
                "p_rto": 0.08,
                "sla_reasons": "Hub",
                "carrier_id": "C1",
                "origin_hub_id": "H1",
            }
        )[2]
        == "Control Tower"
    )
    assert (
        _pick_action(
            {
                "p_sla": 0.60,
                "p_rto": 0.02,
                "sla_reasons": "Carrier C1 risk",
                "carrier_id": "C1",
                "origin_hub_id": "H1",
            }
        )[2]
        == "Carrier Manager"
    )
    assert (
        _pick_action(
            {
                "p_sla": 0.20,
                "p_rto": 0.08,
                "sla_reasons": "Baseline",
                "carrier_id": "C1",
                "origin_hub_id": "H1",
            }
        )[2]
        == "Customer Support"
    )
    assert (
        _pick_action(
            {
                "p_sla": 0.20,
                "p_rto": 0.02,
                "sla_reasons": "Baseline",
                "carrier_id": "C1",
                "origin_hub_id": "H1",
            }
        )[2]
        == "Auto-Pass"
    )


def test_build_action_queue_end_to_end():
    n = 12
    df = pd.DataFrame(
        {
            col: [1.0 + i for i in range(n)] if i < 21 else ["A"] * n
            for i, col in enumerate(FEATURE_COLUMNS)
        }
    )
    df["shipment_id"] = [f"S{i}" for i in range(n)]
    df["carrier_id"] = "CAR0001"
    df["origin_hub_id"] = "HUB00001"
    y = pd.Series([0, 1] * (n // 2))

    sla_m = build_winner_pipeline("is_sla_breach", seed=42).fit(df[FEATURE_COLUMNS], y)
    rto_m = build_winner_pipeline("is_rto", seed=42).fit(df[FEATURE_COLUMNS], y)
    cfg = {
        "costs_inr": {
            "sla_breach_incremental_loss": 42.06,
            "rto_incremental_loss": 226.29,
        }
    }

    queue = build_action_queue(df, sla_m, rto_m, cfg)
    assert len(queue) == n
    assert queue["total_expected_loss_inr"].is_monotonic_decreasing
    assert set(queue["priority"]).issubset({"Critical", "High", "Medium", "Low"})
    for col in [
        "p_sla",
        "p_rto",
        "sla_reasons",
        "rto_reasons",
        "recommended_action",
        "owner",
    ]:
        assert col in queue.columns
