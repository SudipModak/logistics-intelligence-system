import numpy as np
import shap

from src.features.pipeline import FEATURE_COLUMNS
from src.utils.logger import get_logger

logger = get_logger(__name__)


REASON_TEMPLATES = {
    "sla_consumed_ratio": lambda r: f"SLA buffer used ({r['sla_consumed_ratio']:.0%})",
    "remaining_sla_hrs": lambda r: f"Tight remaining SLA ({r['remaining_sla_hrs']:.1f}h left)",
    "promised_sla_hours": lambda r: f"Tight promised window ({int(r['promised_sla_hours'])}h SLA)",
    "order_to_ship_hrs": lambda r: f"Slow warehouse dispatch ({r['order_to_ship_hrs']:.1f}h)",
    "required_speed_kmph": lambda r: f"High transit speed needed ({r['required_speed_kmph']:.1f} km/h)",
    "distance_km": lambda r: f"Route distance ({r['distance_km']:.0f} km)",
    "package_weight_kg": lambda r: f"Package weight ({r['package_weight_kg']:.1f} kg)",
    "order_value": lambda r: f"Order value (₹{r['order_value']:,.0f})",
    "item_count": lambda r: f"Multi-item order ({int(r['item_count'])} items)",
    "daily_processecing_capacity": lambda r: f"Hub capacity ({int(r['daily_processecing_capacity'])}/day)",
    "carrier_past_sla_rate": lambda r: f"Carrier {r['carrier_id']} breach history ({r['carrier_past_sla_rate']:.0%})",
    "carrier_past_deliv_count": lambda r: f"Carrier delivery volume ({int(r['carrier_past_deliv_count']):,} past)",
    "is_cod": lambda r: "Cash-on-Delivery order",
    "payment_mode_COD": lambda r: "Cash-on-Delivery order",
    "cust_prior_orders": lambda r: f"Customer order history ({int(r['cust_prior_orders'])} prior)",
    "cust_prior_rto_count": lambda r: f"Customer prior RTOs ({int(r['cust_prior_rto_count'])})",
    "cust_has_prior_rto": lambda r: "Customer has prior RTO history",
    "hub_load_ratio": lambda r: f"High hub load ({r['hub_load_ratio']:.0%} capacity)",
    "hub_prior_shipments_today": lambda r: f"Hub busy today ({int(r['hub_prior_shipments_today'])} prior)",
    "dispatch_hour": lambda r: f"Dispatch timing ({int(r['dispatch_hour']):02d}:00)",
    "dispatch_day_of_week": lambda r: "Dispatch weekday schedule",
    "is_weekend_dispatch": lambda r: "Weekend dispatch",
    "shipping_service_Express": lambda r: "Express tight SLA service",
    "shipping_service_Standard": lambda r: "Standard delivery service",
}


def unwrap_pipeline(model):
    """Extract underlying sklearn Pipeline from CalibratedClassifierCV if wrapped."""
    if hasattr(model, "estimator") and hasattr(model.estimator, "estimator"):
        return model.estimator.estimator
    return model


def compute_shap_matrix(model, df):
    """Return (shap_values, transformed_X, feature_names) for a fitted pipeline."""
    pipe = unwrap_pipeline(model)
    prep = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]

    X_trans = prep.transform(df[FEATURE_COLUMNS])
    feat_names = list(prep.get_feature_names_out())

    if clf.__class__.__name__ == "LogisticRegression":
        bg = X_trans if len(X_trans) > 1 else np.zeros((1, X_trans.shape[1]))
        sv = shap.LinearExplainer(clf, bg).shap_values(X_trans)
    else:
        sv = shap.TreeExplainer(clf).shap_values(X_trans)

    return np.asarray(sv), np.asarray(X_trans), feat_names


def _format_reason(raw_name, row):
    clean = raw_name.replace("num__", "").replace("cat__", "")
    if clean in REASON_TEMPLATES:
        return REASON_TEMPLATES[clean](row)
    if clean.startswith("carrier_id_"):
        return f"Carrier {row['carrier_id']} risk"
    if clean.startswith("origin_hub_id_"):
        return f"Origin hub {row['origin_hub_id']} risk"
    if clean.startswith("city_tier_"):
        return f"City {clean.replace('city_tier_', '')}"
    if clean.startswith("customer_type_"):
        return f"Customer Type: {clean.replace('customer_type_', '')}"
    if clean.startswith("payment_mode_"):
        return f"Payment Mode: {clean.replace('payment_mode_', '')}"
    if clean.startswith("hubtype_"):
        return f"Hub Type: {clean.replace('hubtype_', '')}"
    if clean.startswith("region_hub_"):
        return f"Hub Region: {clean.replace('region_hub_', '')}"
    if clean.startswith("order_channel_"):
        return f"Channel: {clean.replace('order_channel_', '')}"
    if clean.startswith("order_priority_"):
        return f"Priority: {clean.replace('order_priority_', '')}"
    if clean.startswith("product_category_"):
        return f"Category: {clean.replace('product_category_', '')}"
    return clean.replace("_", " ").title()


def get_top_reasons(model, df, top_n=3):
    """Return list of top N human-readable positive risk drivers per row."""
    sv, X_trans, feat_names = compute_shap_matrix(model, df)
    reasons_list = []

    for i in range(len(df)):
        row = df.iloc[i]
        row_sv = sv[i]
        ranked_idx = np.argsort(row_sv)[::-1]

        picked = []
        for j in ranked_idx:
            if row_sv[j] <= 0:
                break
            name = feat_names[j]

            if name.startswith("cat__") and X_trans[i, j] <= 0.5:
                continue
            label = _format_reason(name, row)
            if label not in picked:
                picked.append(label)
            if len(picked) == top_n:
                break

        reasons_list.append("; ".join(picked) if picked else "Baseline risk")

    logger.info(f"Generated SHAP top-{top_n} reasons for {len(df):,} rows")
    return reasons_list
