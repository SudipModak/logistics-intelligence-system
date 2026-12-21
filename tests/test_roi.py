import pandas as pd

from src.models.roi_analysis import compute_counterfactual_roi


def test_counterfactual_roi_math_and_breakeven():
    df = pd.DataFrame(
        {
            "priority": ["Critical", "High", "Low", "Low"],
            "is_sla_breach": [1, 0, 1, 0],
            "is_rto": [0, 1, 0, 0],
        }
    )
    res = compute_counterfactual_roi(
        df,
        sla_cost=40.0,
        rto_cost=200.0,
        intervention_cost_per_order=12.0,
        capture_rates=(0.10, 0.50),
    )
    # Targeted = 2 rows (Critical + High): 1 SLA (40) + 1 RTO (200) = 240 actual loss
    # Spend = 2 * 12 = 24 -> break-even = 24 / 240 = 10.0%
    assert res["flagged_orders"] == 2
    assert res["actual_preventable_loss_inr"] == 240.0
    assert res["total_intervention_spend_inr"] == 24.0
    assert res["break_even_capture_pct"] == 10.0
    assert res["scenarios"][0]["net_savings_inr"] == 0.0
    assert res["scenarios"][1]["net_savings_inr"] == 96.0
