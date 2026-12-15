import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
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
    }


def evaluate_candidates(train_df, val_df, target_col, seed=42):
    """Train each candidate model and return Validation scorecard."""
    results = {}
    for name, model in get_candidate_models(seed=seed).items():
        pipe = Pipeline([("prep", build_tree_preprocessor()), ("clf", model)])
        pipe.fit(train_df[FEATURE_COLUMNS], train_df[target_col])

        val_probs = pipe.predict_proba(val_df[FEATURE_COLUMNS])[:, 1]
        results[name] = evaluate_predictions(val_df[target_col], val_probs)
    return results


def run_training():
    cfg = load_config()
    raw = load_raw_tables(cfg)
    seed = cfg["project"]["random_state"]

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
