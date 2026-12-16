from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.data.loader import load_config, load_raw_tables
from src.features.pipeline import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    build_features,
    chronological_split,
)
from src.models.baseline import build_preprocessor
from src.models.metrics import evaluate_predictions
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_tree_preprocessor():
    """Keep numeric features as-is and dense one-hot encode categoricals."""
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def get_candidate_models(seed=42):
    """Return dictionary of tree-based candidate models."""
    return {
        "LogisticReg": LogisticRegression(max_iter=1000, random_state=seed),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=20,
            n_jobs=-1,
            random_state=seed,
        ),
        "HistGB": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            random_state=seed,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=30,
            random_state=seed,
            verbose=-1,
        ),
    }


def evaluate_candidates(train_df, val_df, target_col, seed=42):
    """Train each candidate model and return Validation scorecard."""
    results = {}
    for name, model in get_candidate_models(seed=seed).items():
        prep = (
            build_preprocessor() if name == "LogisticReg" else build_tree_preprocessor()
        )
        pipe = Pipeline([("prep", prep), ("clf", model)])

        with mlflow.start_run(run_name=f"{target_col}_{name}"):
            pipe.fit(train_df[FEATURE_COLUMNS], train_df[target_col])
            val_probs = pipe.predict_proba(val_df[FEATURE_COLUMNS])[:, 1]
            scores = evaluate_predictions(val_df[target_col], val_probs)

            mlflow.log_params({"target": target_col, "model_name": name})
            mlflow.log_params(model.get_params())
            mlflow.log_metrics(scores)
            mlflow.sklearn.log_model(
                pipe, name="model", serialization_format="cloudpickle"
            )
        results[name] = scores
    return results


def run_training():
    cfg = load_config()
    raw = load_raw_tables(cfg)
    seed = cfg["project"]["random_state"]

    Path("mlruns").mkdir(exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///mlruns/mlflow.db")

    jobs = [
        ("SLA Breach", "data/processed/sla_cohort.csv", "is_sla_breach"),
        ("RTO Risk", "data/processed/rto_cohort.csv", "is_rto"),
    ]

    for label, path, target in jobs:
        df = build_features(pd.read_csv(path), raw, cfg)
        train_df, val_df, _ = chronological_split(df)

        logger.info(f"=== {label} Tree Model Benchmark (Validation) ===")
        scores = evaluate_candidates(train_df, val_df, target, seed=seed)
        for name, metrics in scores.items():
            logger.info(f"{name:14s}: {metrics}")


if __name__ == "__main__":
    run_training()
