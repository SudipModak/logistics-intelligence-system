import os
from pathlib import Path

import httpx
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.data.loader import load_config, load_raw_tables
from src.explainability.decision_engine import build_action_queue
from src.explainability.reason_codes import compute_shap_matrix
from src.features.pipeline import (
    FEATURE_COLUMNS,
    build_features,
    chronological_split,
)
from src.features.static_features import add_static_features

API_URL = os.getenv("LOGISTICS_API_URL", "http://127.0.0.1:8000")


@st.cache_resource
def load_ui_bundle():
    """Load config, raw tables, and calibrated SLA/RTO models once."""
    cfg = load_config()
    raw = load_raw_tables(cfg)
    sla_model = joblib.load(Path("artifacts/sla_model.joblib"))
    rto_model = joblib.load(Path("artifacts/rto_model.joblib"))
    return cfg, raw, sla_model, rto_model


def _attach_hub_city(df, raw):
    """Map origin_hub_id to human-readable hub_city using raw hubs master table."""
    out = df.copy()
    hub_city_map = dict(zip(raw["hubs"]["hub_id"], raw["hubs"]["hub_city"]))
    if "origin_hub_id" in out.columns:
        mapped = out["origin_hub_id"].map(hub_city_map)
        out["hub_city"] = mapped.fillna(out["origin_hub_id"])
    return out


@st.cache_data(ttl=300)
def load_live_queue():
    """Fetch scored open queue from FastAPI /queue, falling back to local models offline."""
    cfg, raw, sla_model, rto_model = load_ui_bundle()
    try:
        resp = httpx.get(f"{API_URL}/queue", params={"limit": 2000}, timeout=4.0)
        resp.raise_for_status()
        items = resp.json().get("items", [])
        if items:
            df_api = _attach_hub_city(pd.DataFrame(items), raw)
            return df_api, "FastAPI Live"
    except httpx.HTTPError:
        pass

    open_path = Path(cfg["data"]["processed_dir"]) / "open_cohort.csv"
    df_open = build_features(pd.read_csv(open_path), raw, cfg)
    df_local = build_action_queue(df_open, sla_model, rto_model, cfg)
    return _attach_hub_city(df_local, raw), "Local Fallback"


@st.cache_data
def load_historical_analytics():
    """Compute historical trends, carrier/hub aggregations, and financial cost table."""
    cfg, raw, _, _ = load_ui_bundle()
    sla_df = pd.read_csv(Path(cfg["data"]["processed_dir"]) / "sla_cohort.csv")
    rto_df = pd.read_csv(Path(cfg["data"]["processed_dir"]) / "rto_cohort.csv")

    monthly = pd.DataFrame({
        "sla_orders": sla_df.groupby("order_month")["shipment_id"].count(),
        "sla_breach_pct": (sla_df.groupby("order_month")["is_sla_breach"].mean() * 100).round(2),
        "rto_orders": rto_df.groupby("order_month")["shipment_id"].count(),
        "rto_rate_pct": (rto_df.groupby("order_month")["is_rto"].mean() * 100).round(2),
    }).reset_index()

    carrier_sla = (
        sla_df.groupby("carrier_id")["is_sla_breach"]
        .agg(shipments="count", sla_breach_pct=lambda s: round(s.mean() * 100, 2))
        .reset_index()
    )
    carrier_rto = (
        rto_df.groupby("carrier_id")["is_rto"]
        .agg(rto_rate_pct=lambda s: round(s.mean() * 100, 2))
        .reset_index()
    )
    carrier_summary = carrier_sla.merge(carrier_rto, on="carrier_id").sort_values(
        "sla_breach_pct", ascending=False
    )

    hub_heatmap = (
        sla_df.groupby(["hub_city", "shipping_service"])["is_sla_breach"]
        .mean()
        .mul(100)
        .round(2)
        .unstack()
    )

    # Financial cost matrix by outcome group
    outcomes = raw["outcomes"][["shipment_id", "final_status", "is_rto", "is_sla_breach"]]
    df_fin = outcomes.merge(raw["financials"], on="shipment_id", how="inner")
    df_fin["outcome_group"] = np.select(
        [
            df_fin["final_status"] == "Returned",
            (df_fin["final_status"] == "Delivered") & (df_fin["is_sla_breach"] == 1),
            (df_fin["final_status"] == "Delivered") & (df_fin["is_sla_breach"] == 0),
        ],
        ["Returned (RTO)", "Delivered (SLA Breach)", "Delivered (On-Time)"],
        default=df_fin["final_status"],
    )
    cost_cols = [
        "forward_shipping_cost",
        "reverse_shipping_cost",
        "packaging_cost",
        "cod_collection_fees",
        "sla_penalty_amount",
        "other_operational_cost",
    ]
    fin_summary = (
        df_fin.groupby("outcome_group")[cost_cols]
        .mean()
        .round(2)
        .reindex(["Delivered (On-Time)", "Delivered (SLA Breach)", "Returned (RTO)", "Cancelled"])
    )

    hub_lookup = (
        raw["hubs"][["hub_id", "hub_city", "region", "hubtype", "daily_processecing_capacity"]]
        .rename(columns={"region": "region_hub"})
        .set_index("hub_id")
        .to_dict(orient="index")
    )
    carrier_sla_map = dict(
        zip(carrier_summary["carrier_id"], (carrier_summary["sla_breach_pct"] / 100.0).round(4))
    )

    return {
        "sla_count": len(sla_df),
        "rto_count": len(rto_df),
        "sla_base_pct": round(float(sla_df["is_sla_breach"].mean() * 100), 2),
        "rto_base_pct": round(float(rto_df["is_rto"].mean() * 100), 2),
        "monthly": monthly,
        "carrier_summary": carrier_summary,
        "hub_heatmap": hub_heatmap,
        "fin_summary": fin_summary,
        "hub_lookup": hub_lookup,
        "carrier_sla_map": carrier_sla_map,
    }


@st.cache_data
def load_test_diagnostics():
    """Run Holdout Test (2026-10..11) predictions and sample SHAP importances."""
    cfg, raw, sla_model, rto_model = load_ui_bundle()

    sla_df = build_features(pd.read_csv(Path(cfg["data"]["processed_dir"]) / "sla_cohort.csv"), raw, cfg)
    rto_df = build_features(pd.read_csv(Path(cfg["data"]["processed_dir"]) / "rto_cohort.csv"), raw, cfg)

    _, _, sla_test = chronological_split(sla_df)
    _, _, rto_test = chronological_split(rto_df)

    sla_probs = sla_model.predict_proba(sla_test[FEATURE_COLUMNS])[:, 1]
    rto_probs = rto_model.predict_proba(rto_test[FEATURE_COLUMNS])[:, 1]

    # Sample 600 test rows for crisp, instant global SHAP feature importance
    sla_sample = sla_test.sample(min(600, len(sla_test)), random_state=42)
    rto_sample = rto_test.sample(min(600, len(rto_test)), random_state=42)

    sv_sla, _, names_sla = compute_shap_matrix(sla_model, sla_sample)
    sv_rto, _, names_rto = compute_shap_matrix(rto_model, rto_sample)

    return {
        "y_sla": sla_test["is_sla_breach"].to_numpy(),
        "p_sla": sla_probs,
        "y_rto": rto_test["is_rto"].to_numpy(),
        "p_rto": rto_probs,
        "sla_imp": pd.Series(np.abs(sv_sla).mean(axis=0), index=names_sla).sort_values(ascending=False).head(10),
        "rto_imp": pd.Series(np.abs(sv_rto).mean(axis=0), index=names_rto).sort_values(ascending=False).head(10),
    }


def score_single_shipment(payload):
    """Score one simulated T0 shipment via FastAPI /predict (with local SHAP chart bars)."""
    cfg, _, sla_model, rto_model = load_ui_bundle()
    df = pd.DataFrame([payload])
    df = add_static_features(df)
    df["hub_load_ratio"] = df["hub_prior_shipments_today"] / df["daily_processecing_capacity"].clip(lower=1.0)

    api_result = None
    try:
        resp = httpx.post(f"{API_URL}/predict", json=payload, timeout=4.0)
        if resp.status_code == 200:
            api_result = resp.json()
    except httpx.HTTPError:
        api_result = None

    queue_row = api_result if api_result is not None else build_action_queue(df, sla_model, rto_model, cfg).iloc[0]

    sv_sla, _, names_sla = compute_shap_matrix(sla_model, df)
    sv_rto, _, names_rto = compute_shap_matrix(rto_model, df)

    sla_contrib = pd.Series(sv_sla[0], index=[n.replace("num__", "").replace("cat__", "") for n in names_sla])
    rto_contrib = pd.Series(sv_rto[0], index=[n.replace("num__", "").replace("cat__", "") for n in names_rto])

    top_sla = sla_contrib.reindex(sla_contrib.abs().sort_values(ascending=False).head(8).index)
    top_rto = rto_contrib.reindex(rto_contrib.abs().sort_values(ascending=False).head(8).index)

    return queue_row, top_sla, top_rto
