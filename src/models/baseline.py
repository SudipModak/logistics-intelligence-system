import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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


def build_preprocessor():
    """Scale numeric features and one-hot encode categoricals safely."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def rule_baseline_scores(df, target_col):
    """Simple domain heuristic without ML for fair benchmark comparison."""
    if target_col == "is_sla_breach":
        return df["sla_consumed_ratio"].clip(lower=0.05, upper=0.95)
    return df["is_cod"].map({1: 0.065, 0: 0.017})


def train_logistic_baseline(train_df, val_df, target_col, random_state=42):
    """Train LogisticRegression pipeline on train split and score on val split."""
    pipe = Pipeline(
        steps=[
            ("prep", build_preprocessor()),
            ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]
    )
    pipe.fit(train_df[FEATURE_COLUMNS], train_df[target_col])
    val_probs = pipe.predict_proba(val_df[FEATURE_COLUMNS])[:, 1]
    scores = evaluate_predictions(val_df[target_col], val_probs)

    return pipe, scores


def run_baseline():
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

        rule_scores = evaluate_predictions(
            val_df[target], rule_baseline_scores(val_df, target)
        )
        _, lr_scores = train_logistic_baseline(
            train_df, val_df, target, random_state=42
        )

        logger.info(f"=== {label} validation scorecard")
        logger.info(f"Rule Baseline: {rule_scores}")
        logger.info(f"logistics Reg: {lr_scores}")


if __name__ == "__main__":
    run_baseline()
