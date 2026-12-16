import pandas as pd

from src.features.pipeline import FEATURE_COLUMNS
from src.models.finalize import build_winner_pipeline
from src.models.metrics import evaluate_predictions


def test_evaluate_predictions_scores():
    y_true = [0, 0, 0, 0, 1, 1]
    y_prob = [0.1, 0.2, 0.1, 0.3, 0.9, 0.8]
    scores = evaluate_predictions(y_true, y_prob, top_k_pct=0.34)
    assert scores["roc_auc"] == 1.0
    assert scores["pr_auc"] == 1.0
    assert scores["brier_score"] < 0.05


def test_winner_pipelines_fit_and_predict():
    n = 12
    X = pd.DataFrame(
        {
            col: [1.0 + i for i in range(n)] if i < 21 else ["A"] * n
            for i, col in enumerate(FEATURE_COLUMNS)
        }
    )
    y = pd.Series([0, 1] * (n // 2))

    for target in ["is_sla_breach", "is_rto"]:
        pipe = build_winner_pipeline(target, seed=42)
        pipe.fit(X, y)
        probs = pipe.predict_proba(X)[:, 1]
        assert len(probs) == n
        assert ((probs >= 0.0) & (probs <= 1.0)).all()
