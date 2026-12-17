import numpy as np
import shap

from src.features.pipeline import FEATURE_COLUMNS
from src.utils.logger import get_logger

logger = get_logger(__name__)


REASON_TEMPLATES = {
    "sla_consumed_ratio": lambda r: f"SLA buffer used ({r['sla_consumed_ratio']:.0%})",
    "remaining_sla_hrs": lambda r: f"Tight remaining SLA ({r['remaining_sla_hrs']:.1f}h left)",
    "order_to_ship_hrs": lambda r: f"Slow dispatch ({r['order_to_ship_hrs']:.1f}h)",
    "required_speed_kmph": lambda r: f"High speed needed ({r['required_speed_kmph']:.1f} km/h)",
    "carrier_past_sla_rate": lambda r: f"Carrier {r['carrier_id']} breach history ({r['carrier_past_sla_rate']:.0%})",
    "is_cod": lambda r: "Cash-on-Delivery order",
    "payment_mode_COD": lambda r: "Cash-on-Delivery order",
    "cust_prior_rto_count": lambda r: f"Customer prior RTOs ({int(r['cust_prior_rto_count'])})",
    "cust_has_prior_rto": lambda r: "Customer has prior RTO history",
    "hub_load_ratio": lambda r: f"High hub load ({r['hub_load_ratio']:.0%} capacity)",
    "hub_activity": lambda r: f"Hub busy today ({int(r['hub_prior_shipments_today'])} prior)",
    "shipping_service_Express": lambda r: "Express tight SLA service",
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
    return clean.replace("_", " ")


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
