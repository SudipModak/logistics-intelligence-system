from pathlib import Path
import os
import joblib
import mlflow
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data.loader import load_config, load_raw_tables
from src.features.pipeline import (
    FEATURE_COLUMNS,
    build_features,
    chronological_split,
)
from src.models.baseline import build_preprocessor
from src.models.metrics import evaluate_predictions
from src.models.train import build_tree_preprocessor
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_winner_pipeline(target_col, seed=42):
    """Return the winning model pipeline for SLA or RTO."""
    if target_col == "is_sla_breach":
        return Pipeline(
            [
                ("prep", build_tree_preprocessor()),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=200,
                        learning_rate=0.05,
                        max_leaf_nodes=31,
                        min_samples_leaf=30,
                        random_state=seed,
                    ),
                ),
            ]
        )
    return Pipeline(
        [
            ("prep", build_preprocessor()),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ]
    )


def train_calibrate_and_save(
    train_df, val_df, test_df, target_col, artifact_path, seed=42
):
    """Train on train, calibrate on val, evaluate once on holdout test, and save."""
    pipe = build_winner_pipeline(target_col, seed=seed)
    pipe.fit(train_df[FEATURE_COLUMNS], train_df[target_col])

    # Calibrate probabilities on Validation split without retraining the model
    calibrated = CalibratedClassifierCV(FrozenEstimator(pipe), method="sigmoid")
    calibrated.fit(val_df[FEATURE_COLUMNS], val_df[target_col])

    # Evaluate Raw vs Calibrated ONCE on untouched Holdout Test
    raw_probs = pipe.predict_proba(test_df[FEATURE_COLUMNS])[:, 1]
    cal_probs = calibrated.predict_proba(test_df[FEATURE_COLUMNS])[:, 1]

    raw_test = evaluate_predictions(test_df[target_col], raw_probs)
    cal_test = evaluate_predictions(test_df[target_col], cal_probs)

    final_model = (
        calibrated if cal_test["brier_score"] <= raw_test["brier_score"] else pipe
    )
    final_scores = cal_test if final_model is calibrated else raw_test

    Path(artifact_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, artifact_path)

    with mlflow.start_run(run_name=f"FINAL_TEST_{target_col}"):
        mlflow.log_params(
            {"target": target_col, "calibrated": final_model is calibrated}
        )
        mlflow.log_metrics(final_scores)

    logger.info(f"[{target_col}] Raw Test   : {raw_test}")
    logger.info(f"[{target_col}] Calib Test : {cal_test}")
    logger.info(f"[{target_col}] Saved final model -> {artifact_path}")
    return final_model, raw_test, cal_test


def run_finalization():
    cfg = load_config()
    raw = load_raw_tables(cfg)
    seed = cfg["project"]["random_state"]

    Path("mlruns").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(os.getenv("sqlite:///mlruns/mlflow.db"))
    mlflow.set_experiment("logistics-sla-rto")

    jobs = [
        (
            "data/processed/sla_cohort.csv",
            "is_sla_breach",
            "artifacts/sla_model.joblib",
        ),
        ("data/processed/rto_cohort.csv", "is_rto", "artifacts/rto_model.joblib"),
    ]

    for cohort_path, target_col, out_path in jobs:
        df = build_features(pd.read_csv(cohort_path), raw, cfg)
        train_df, val_df, test_df = chronological_split(df)
        train_calibrate_and_save(
            train_df, val_df, test_df, target_col, out_path, seed=seed
        )


if __name__ == "__main__":
    run_finalization()
