import json
from pathlib import Path

import joblib
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from src.data.loader import load_config, load_raw_tables
from src.features.pipeline import FEATURE_COLUMNS, build_features, chronological_split
from src.utils.logger import get_logger

logger = get_logger(__name__)
MONITORED_COLUMNS = FEATURE_COLUMNS + ["p_sla", "p_rto"]


def _attach_predictions(df, sla_model, rto_model):
    """Add model probabilities so Evidently tracks both data and prediction drift."""
    out = df.copy()
    X = out[FEATURE_COLUMNS]
    out["p_sla"] = sla_model.predict_proba(X)[:, 1]
    out["p_rto"] = rto_model.predict_proba(X)[:, 1]
    return out[MONITORED_COLUMNS]


def generate_drift_report(
    ref_df,
    cur_df,
    output_html="reports/drift_report.html",
    output_json="reports/drift_summary.json",
):
    """Run Evidently DataDriftPreset and save HTML report + JSON summary."""
    snapshot = Report([DataDriftPreset()]).run(
        cur_df[MONITORED_COLUMNS], ref_df[MONITORED_COLUMNS]
    )

    html_path = Path(output_html)
    json_path = Path(output_json)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(html_path))

    drift_val = snapshot.dict()["metrics"][0]["value"]
    drifted_count = int(drift_val["count"])
    drifted_share = round(float(drift_val["share"]), 4)
    summary = {
        "total_columns": len(MONITORED_COLUMNS),
        "drifted_columns": drifted_count,
        "drifted_share": drifted_share,
        "dataset_drift_detected": drifted_share >= 0.5,
        "reference_rows": len(ref_df),
        "current_rows": len(cur_df),
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(f"Drift check complete: {summary}")
    return summary


def run_monitoring():
    """Compare Holdout Test (2026-10..11) vs Live Open Cohort (2026-12)."""
    cfg = load_config()
    raw = load_raw_tables(cfg)
    sla_model = joblib.load(Path("artifacts/sla_model.joblib"))
    rto_model = joblib.load(Path("artifacts/rto_model.joblib"))

    sla_df = build_features(
        pd.read_csv(Path(cfg["data"]["processed_dir"]) / "sla_cohort.csv"), raw, cfg
    )
    _, _, ref_test = chronological_split(sla_df)
    cur_open = build_features(
        pd.read_csv(Path(cfg["data"]["processed_dir"]) / "open_cohort.csv"), raw, cfg
    )

    ref_data = _attach_predictions(ref_test, sla_model, rto_model)
    cur_data = _attach_predictions(cur_open, sla_model, rto_model)

    return generate_drift_report(ref_data, cur_data)


if __name__ == "__main__":
    print(run_monitoring())
