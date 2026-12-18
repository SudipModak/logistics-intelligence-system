from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.data.loader import load_config, load_raw_tables
from src.explainability.decision_engine import build_action_queue
from src.features.pipeline import build_features
from src.features.static_features import add_static_features
from src.utils.logger import get_logger

logger = get_logger(__name__)
ARTIFACTS_DIR = Path("artifacts")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load config, models, and initial live queue once when API starts."""
    logger.info("Starting Logistics Intelligence API...")
    cfg = load_config()
    raw = load_raw_tables(cfg)
    sla_model = joblib.load(ARTIFACTS_DIR / "sla_model.joblib")
    rto_model = joblib.load(ARTIFACTS_DIR / "rto_model.joblib")

    open_path = Path(cfg["data"]["processed_dir"]) / "open_cohort.csv"
    df_open = build_features(pd.read_csv(open_path), raw, cfg)
    queue_df = build_action_queue(df_open, sla_model, rto_model, cfg)
    queue_df["_seq"] = range(1, len(queue_df) + 1)
    app.state.max_queue_size = len(queue_df)
    app.state.next_seq = len(queue_df) + 1

    app.state.config = cfg
    app.state.raw = raw
    app.state.sla_model = sla_model
    app.state.rto_model = rto_model
    app.state.queue_df = queue_df
    logger.info(f"API ready | Loaded {len(queue_df):,} open shipments")
    yield
    logger.info("Shutting down Logistics Intelligence API...")


app = FastAPI(
    title="Dynamic SLA Breach & RTO Prevention API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health_check():
    """Verify API server, trained models, and live queue readiness."""
    queue_df = getattr(app.state, "queue_df", None)
    return {
        "status": "ok",
        "models_loaded": hasattr(app.state, "sla_model")
        and hasattr(app.state, "rto_model"),
        "queue_size": len(queue_df) if queue_df is not None else 0,
    }


class ShipmentInput(BaseModel):
    """Incoming pre-dispatch (T0) order payload for live risk scoring."""

    shipment_id: str = Field(..., examples=["SHP999001"])
    order_datetime: str = Field(..., examples=["2026-12-18 09:30:00"])
    shipment_datetime: str = Field(..., examples=["2026-12-18 18:00:00"])
    carrier_id: str = Field(..., examples=["CAR0008"])
    origin_hub_id: str = Field(..., examples=["HUB00011"])
    shipping_service: str = Field(default="Express")
    payment_mode: str = Field(default="COD")
    order_channel: str = Field(default="Mobile App")
    product_category: str = Field(default="Electronics")
    order_priority: str = Field(default="High")
    customer_type: str = Field(default="Individual")
    city_tier: str = Field(default="Tier 1")
    hubtype: str = Field(default="Regional")
    region_hub: str = Field(default="South")
    package_weight_kg: float = Field(..., gt=0)
    distance_km: float = Field(..., gt=0)
    promised_sla_hours: float = Field(..., gt=0)
    order_value: float = Field(..., gt=0)
    carrier_past_sla_rate: float = Field(default=0.33, ge=0.0, le=1.0)
    item_count: int = Field(default=1, ge=1)
    daily_processecing_capacity: float = Field(default=45.0, gt=0)
    carrier_past_deliv_count: int = Field(default=1000, ge=0)
    cust_prior_orders: int = Field(default=1, ge=0)
    cust_prior_rto_count: int = Field(default=0, ge=0)
    hub_prior_shipments_today: int = Field(default=15, ge=0)


class PredictionResponse(BaseModel):
    """Scored SLA/RTO probabilities, ₹ loss, priority, and SHAP explanations."""

    shipment_id: str
    p_sla: float
    p_rto: float
    priority: str
    owner: str
    recommended_action: str
    expected_sla_loss_inr: float
    expected_rto_loss_inr: float
    total_expected_loss_inr: float
    sla_reasons: str
    rto_reasons: str


QUEUE_COLUMNS = [
    "shipment_id",
    "order_datetime",
    "shipment_datetime",
    "carrier_id",
    "origin_hub_id",
    "shipping_service",
    "payment_mode",
    "p_sla",
    "p_rto",
    "priority",
    "owner",
    "recommended_action",
    "expected_sla_loss_inr",
    "expected_rto_loss_inr",
    "total_expected_loss_inr",
    "sla_reasons",
    "rto_reasons",
]


def _score_dataframe(items: list[ShipmentInput]) -> pd.DataFrame:
    """Convert validated payloads into T0 features and run SLA/RTO + SHAP scoring."""
    df = pd.DataFrame([item.model_dump() for item in items])
    df["cust_has_prior_rto"] = (df["cust_prior_rto_count"] > 0).astype(int)
    df = add_static_features(df)
    df["hub_load_ratio"] = df["hub_prior_shipments_today"] / df[
        "daily_processecing_capacity"
    ].clip(lower=1.0)
    return build_action_queue(
        df, app.state.sla_model, app.state.rto_model, app.state.config
    )


@app.post("/predict", response_model=PredictionResponse)
def predict_shipment(payload: ShipmentInput):
    """Score a single T0 shipment and return probabilities, ₹ loss, action, and SHAP drivers."""

    try:
        scored = _score_dataframe([payload]).iloc[0]
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Prediction failed: {exc}"
        ) from exc

    return PredictionResponse(
        shipment_id=str(scored["shipment_id"]),
        p_sla=float(scored["p_sla"]),
        p_rto=float(scored["p_rto"]),
        priority=str(scored["priority"]),
        owner=str(scored["owner"]),
        recommended_action=str(scored["recommended_action"]),
        expected_sla_loss_inr=float(scored["expected_sla_loss_inr"]),
        expected_rto_loss_inr=float(scored["expected_rto_loss_inr"]),
        total_expected_loss_inr=float(scored["total_expected_loss_inr"]),
        sla_reasons=str(scored["sla_reasons"]),
        rto_reasons=str(scored["rto_reasons"]),
    )


@app.get("/queue")
def get_action_queue(
    priority: str | None = Query(default=None),
    carrier_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=2000),
):
    """Return prioritized open orders from the rolling FIFO queue."""
    view = app.state.queue_df.copy()
    if priority:
        view = view[view["priority"].str.lower() == priority.lower()]
    if carrier_id:
        view = view[view["carrier_id"] == carrier_id]

    view = view.sort_values("total_expected_loss_inr", ascending=False).head(limit)
    for col in ["order_datetime", "shipment_datetime"]:
        view[col] = view[col].astype(str)

    return {
        "total_in_queue": len(app.state.queue_df),
        "returned": len(view),
        "items": view[QUEUE_COLUMNS].to_dict(orient="records"),
    }


@app.post("/queue/ingest")
def ingest_orders(items: list[ShipmentInput]):
    """Score incoming batch (Faker/Kafka) and replace oldest orders using FIFO window."""
    if not items:
        raise HTTPException(status_code=400, detail="Batch cannot be empty")
    try:

        scored_new = _score_dataframe(items)
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Batch ingest failed: {exc}"
        ) from exc

    start = app.state.next_seq
    scored_new["_seq"] = range(start, start + len(scored_new))
    app.state.next_seq = start + len(scored_new)

    combined = pd.concat([app.state.queue_df, scored_new], ignore_index=True)
    combined = combined.drop_duplicates(subset=["shipment_id"], keep="last")
    combined = (
        combined.sort_values("_seq")
        .tail(app.state.max_queue_size)
        .reset_index(drop=True)
    )
    app.state.queue_df = combined

    return {
        "ingested": len(scored_new),
        "queue_size": len(app.state.queue_df),
    }
