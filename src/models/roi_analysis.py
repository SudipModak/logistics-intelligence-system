import json
from pathlib import Path

import joblib
import pandas as pd

from src.data.loader import load_config, load_raw_tables
from src.explainability.decision_engine import build_action_queue
from src.features.pipeline import build_features, chronological_split
from src.utils.logger import get_logger

logger = get_logger(__name__)


def compute_counterfactual_roi(
    scored_df,
    sla_cost=42.06,
    rto_cost=226.29,
    intervention_cost_per_order=10.0,
    capture_rates=(0.15, 0.25, 0.35),
    target_priorities=("Critical", "High"),
):
    """Simulate counterfactual INR savings & break-even rate on flagged orders."""
    targeted = scored_df[scored_df["priority"].isin(target_priorities)]
    flagged_orders = len(targeted)

    actual_sla = int(targeted["is_sla_breach"].sum())
    actual_rto = int(targeted["is_rto"].sum())
    actual_loss_inr = round((actual_sla * sla_cost) + (actual_rto * rto_cost), 2)
    intervention_spend = round(flagged_orders * intervention_cost_per_order, 2)

    break_even_pct = (
        round((intervention_spend / actual_loss_inr) * 100, 2)
        if actual_loss_inr > 0
        else 0.0
    )

    scenarios = []
    for rate in capture_rates:
        gross_saved = round(actual_loss_inr * rate, 2)
        net_saved = round(gross_saved - intervention_spend, 2)
        roi_pct = (
            round((net_saved / intervention_spend) * 100, 1)
            if intervention_spend > 0
            else 0.0
        )
        scenarios.append(
            {
                "capture_rate_pct": int(round(rate * 100)),
                "gross_savings_inr": gross_saved,
                "net_savings_inr": net_saved,
                "roi_pct": roi_pct,
            }
        )

    return {
        "total_test_orders": len(scored_df),
        "target_priorities": list(target_priorities),
        "flagged_orders": flagged_orders,
        "flagged_share_pct": round((flagged_orders / max(len(scored_df), 1)) * 100, 2),
        "actual_sla_breaches_caught": actual_sla,
        "actual_rto_caught": actual_rto,
        "actual_preventable_loss_inr": actual_loss_inr,
        "intervention_cost_per_order_inr": intervention_cost_per_order,
        "total_intervention_spend_inr": intervention_spend,
        "break_even_capture_pct": break_even_pct,
        "scenarios": scenarios,
    }


def run_roi_analysis(output_json="reports/roi_summary.json"):
    """Evaluate Decision Engine ROI on unseen Holdout Test (2026-10..11)."""
    cfg = load_config()
    raw = load_raw_tables(cfg)
    sla_model = joblib.load(Path("artifacts/sla_model.joblib"))
    rto_model = joblib.load(Path("artifacts/rto_model.joblib"))

    rto_df = build_features(
        pd.read_csv(Path(cfg["data"]["processed_dir"]) / "rto_cohort.csv"), raw, cfg
    )
    _, _, test_df = chronological_split(rto_df)
    scored_test = build_action_queue(test_df, sla_model, rto_model, cfg)

    sla_cost = cfg["costs_inr"]["sla_breach_incremental_loss"]
    rto_cost = cfg["costs_inr"]["rto_incremental_loss"]
    summary = {
        "manual_critical_high_10inr": compute_counterfactual_roi(
            scored_test, sla_cost, rto_cost, intervention_cost_per_order=10.0, target_priorities=("Critical", "High")
        ),
        "automated_critical_high_3inr": compute_counterfactual_roi(
            scored_test, sla_cost, rto_cost, intervention_cost_per_order=3.0, target_priorities=("Critical", "High")
        ),
        "manual_critical_only_10inr": compute_counterfactual_roi(
            scored_test, sla_cost, rto_cost, intervention_cost_per_order=10.0, target_priorities=("Critical",)
        ),
    }
    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(f"ROI summary saved to {out_path}")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_roi_analysis(), indent=2))
