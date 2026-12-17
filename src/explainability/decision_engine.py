from src.explainability.reason_codes import get_top_reasons
from src.features.pipeline import FEATURE_COLUMNS
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Thresholds derived from Validation (2026-07..09) 75th & 90th percentiles
SLA_HIGH_TH = 0.52
SLA_MED_TH = 0.40
RTO_HIGH_TH = 0.069
RTO_MED_TH = 0.060


def _pick_action(row):
    """Map risk bands + SHAP drivers to (priority, action, owner)."""
    high_sla = row["p_sla"] >= SLA_HIGH_TH
    med_sla = row["p_sla"] >= SLA_MED_TH
    high_rto = row["p_rto"] >= RTO_HIGH_TH
    med_rto = row["p_rto"] >= RTO_MED_TH

    if high_sla and high_rto:
        return (
            "Critical",
            "Expedite dispatch & confirm COD/address immediately",
            "Control Tower",
        )
    if high_sla:
        if "Carrier" in row["sla_reasons"]:
            return (
                "High",
                f"Escalate carrier {row['carrier_id']} or switch express lane",
                "Carrier Manager",
            )
        return (
            "High",
            f"Expedite processing at hub {row['origin_hub_id']}",
            "Hub Manager",
        )
    if high_rto:
        return (
            "High",
            "Trigger WhatsApp/IVR COD & address confirmation",
            "Customer Support",
        )
    if med_sla or med_rto:
        return (
            "Medium",
            "Monitor shipment & send automated confirmation",
            "Control Tower",
        )
    return ("Low", "Standard dispatch — no intervention needed", "Auto-Pass")


def build_action_queue(df, sla_model, rto_model, config):
    """Score shipments, add SHAP reason codes, expected INR loss, and action queue."""
    out = df.copy()
    X = out[FEATURE_COLUMNS]

    out["p_sla"] = sla_model.predict_proba(X)[:, 1].round(4)
    out["p_rto"] = rto_model.predict_proba(X)[:, 1].round(4)

    out["sla_reasons"] = get_top_reasons(sla_model, out, top_n=3)
    out["rto_reasons"] = get_top_reasons(rto_model, out, top_n=3)

    sla_cost = config["costs_inr"]["sla_breach_incremental_loss"]
    rto_cost = config["costs_inr"]["rto_incremental_loss"]

    out["expected_sla_loss_inr"] = (out["p_sla"] * sla_cost).round(2)
    out["expected_rto_loss_inr"] = (out["p_rto"] * rto_cost).round(2)
    out["total_expected_loss_inr"] = (
        out["expected_sla_loss_inr"] + out["expected_rto_loss_inr"]
    ).round(2)

    actions = out.apply(_pick_action, axis=1, result_type="expand")
    out[["priority", "recommended_action", "owner"]] = actions

    queue = out.sort_values("total_expected_loss_inr", ascending=False).reset_index(
        drop=True
    )
    logger.info(f"Built action queue for {len(queue):,} shipments")
    return queue
