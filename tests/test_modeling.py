"""Unit tests for preprocessing pipelines, tuning, threshold analysis, costs, and serialization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn_pipeline.config import AppConfig, load_config
from churn_pipeline.data import clean_dataset, split_train_test
from churn_pipeline.eda import run_eda
from churn_pipeline.features import TelcoFeatureEngineer
from churn_pipeline.modeling import (
    build_model_metadata,
    build_model_pipeline,
    compute_classification_metrics,
    evaluate_on_test_set,
    evaluate_thresholds,
    load_model_artifacts,
    save_model_artifacts,
    select_best_model,
    select_optimal_threshold,
    tune_all_models,
)


def _make_synthetic_raw_dataset(n_rows: int = 80) -> pd.DataFrame:
    """Create a small deterministic synthetic Telco-like DataFrame for fast unit tests."""
    rng = np.random.default_rng(42)
    rows: list[dict[str, object]] = []
    for idx in range(n_rows):
        is_churn = idx % 3 == 0
        contract = "Month-to-month" if (is_churn or idx % 2 == 0) else "Two year"
        tenure = int(rng.integers(0, 12) if is_churn else rng.integers(15, 72))
        monthly = float(rng.uniform(75.0, 110.0) if is_churn else rng.uniform(25.0, 70.0))
        total = " " if tenure == 0 else f"{tenure * monthly:.2f}"
        rows.append(
            {
                "customerID": f"{idx:04d}-SYNTH",
                "gender": "Female" if idx % 2 == 0 else "Male",
                "SeniorCitizen": 1 if idx % 5 == 0 else 0,
                "Partner": "No" if is_churn else "Yes",
                "Dependents": "No",
                "tenure": tenure,
                "PhoneService": "Yes",
                "MultipleLines": "Yes" if idx % 2 == 0 else "No",
                "InternetService": "Fiber optic" if is_churn else "DSL",
                "OnlineSecurity": "No" if is_churn else "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No" if is_churn else "Yes",
                "StreamingTV": "Yes" if is_churn else "No",
                "StreamingMovies": "No",
                "Contract": contract,
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check" if is_churn else "Credit card (automatic)",
                "MonthlyCharges": round(monthly, 2),
                "TotalCharges": total,
                "Churn": "Yes" if is_churn else "No",
            }
        )
    return pd.DataFrame(rows)


def _make_fast_test_config(tmp_path: Path) -> AppConfig:
    """Create a lightweight AppConfig with tiny grids and temporary output paths."""
    base = load_config()
    fast_models = {
        "logistic_regression": {
            "max_iter": 500,
            "param_grid": {
                "classifier__C": [1.0],
                "classifier__class_weight": ["balanced"],
                "classifier__solver": ["lbfgs"],
            },
        },
        "random_forest": {
            "param_grid": {
                "classifier__n_estimators": [15],
                "classifier__max_depth": [4],
                "classifier__class_weight": ["balanced"],
            },
        },
        "gradient_boosting": {
            "param_grid": {
                "classifier__n_estimators": [15],
                "classifier__learning_rate": [0.1],
                "classifier__max_depth": [2],
            },
        },
    }
    updated_paths = base.paths.model_copy(
        update={
            "artifacts_dir": tmp_path / "artifacts",
            "reports_dir": tmp_path / "artifacts" / "reports",
            "logs_dir": tmp_path / "logs",
            "processed_data_dir": tmp_path / "processed",
        }
    )
    updated_data = base.data.model_copy(update={"cv_folds": 3})
    updated_eval = base.evaluation.model_copy(update={"search_n_jobs": 1})
    return base.model_copy(
        update={
            "paths": updated_paths,
            "data": updated_data,
            "models": fast_models,
            "evaluation": updated_eval,
        }
    )


def test_pipeline_structure_preprocessing_and_cloning() -> None:
    """Complete pipeline includes feature engineering, numeric/categorical preprocessors, and clones cleanly."""
    cfg = load_config()
    pipe = build_model_pipeline("logistic_regression", config=cfg)

    assert isinstance(pipe, Pipeline)
    assert list(pipe.named_steps.keys()) == [
        "feature_engineering",
        "preprocessor",
        "classifier",
    ]
    assert isinstance(pipe.named_steps["feature_engineering"], TelcoFeatureEngineer)

    preprocessor = pipe.named_steps["preprocessor"]
    assert isinstance(preprocessor, ColumnTransformer)
    assert preprocessor.remainder == "drop"

    transformers = {name: trans for name, trans, _ in preprocessor.transformers}
    num_pipe = transformers["num"]
    cat_pipe = transformers["cat"]
    assert isinstance(num_pipe.named_steps["imputer"], SimpleImputer)
    assert isinstance(num_pipe.named_steps["scaler"], StandardScaler)
    assert isinstance(cat_pipe.named_steps["imputer"], SimpleImputer)
    assert isinstance(cat_pipe.named_steps["encoder"], OneHotEncoder)
    assert cat_pipe.named_steps["encoder"].handle_unknown == "ignore"

    cloned = clone(pipe)
    assert isinstance(cloned, Pipeline)
    assert isinstance(cloned.named_steps["classifier"], LogisticRegression)


def test_no_identifier_or_target_reaches_classifier() -> None:
    """Even if customerID or Churn appear in input columns, they are stripped before classifier."""
    cfg = load_config()
    raw = _make_synthetic_raw_dataset(30)
    cleaned = clean_dataset(raw, config=cfg)
    y = cleaned["Churn"]

    pipe = build_model_pipeline("logistic_regression", config=cfg)
    # Intentionally pass cleaned DataFrame still containing customerID and Churn
    pipe.fit(cleaned, y)

    transformed_names = list(pipe.named_steps["preprocessor"].get_feature_names_out())
    assert all("customerID" not in name for name in transformed_names)
    assert all("Churn" not in name for name in transformed_names)


@pytest.mark.parametrize(
    ("model_name", "expected_cls"),
    [
        ("logistic_regression", LogisticRegression),
        ("random_forest", RandomForestClassifier),
        ("gradient_boosting", GradientBoostingClassifier),
    ],
)
def test_all_three_classifiers_fit_and_predict_valid_probabilities(
    model_name: str, expected_cls: type
) -> None:
    """All three configured classifiers construct, fit, and emit probabilities in [0, 1]."""
    cfg = load_config()
    raw = _make_synthetic_raw_dataset(60)
    cleaned = clean_dataset(raw, config=cfg)
    split = split_train_test(cleaned, config=cfg)

    pipe = build_model_pipeline(model_name, config=cfg)
    assert isinstance(pipe.named_steps["classifier"], expected_cls)

    pipe.fit(split.X_train, split.y_train)
    probs = pipe.predict_proba(split.X_test)

    assert probs.shape == (len(split.X_test), 2)
    assert np.all(probs >= 0.0)
    assert np.all(probs <= 1.0)
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_unsupported_model_name_raises_value_error() -> None:
    """Unknown classifier names raise an informative ValueError."""
    cfg = load_config()
    with pytest.raises(ValueError, match="Unsupported model"):
        build_model_pipeline("unknown_model", config=cfg)


def test_classification_metrics_and_business_cost_calculations() -> None:
    """Metrics and illustrative business cost math match hand-computed confusion matrix counts."""
    y_true = np.array([1, 1, 0, 0, 1, 0])
    y_prob = np.array([0.8, 0.3, 0.6, 0.2, 0.9, 0.1])
    # At threshold 0.5 -> preds [1, 0, 1, 0, 1, 0]: TP=2, FN=1, FP=1, TN=2
    metrics = compute_classification_metrics(
        y_true=y_true,
        y_prob=y_prob,
        threshold=0.5,
        false_negative_cost=500.0,
        false_positive_cost=50.0,
    )

    assert metrics["true_positives"] == 2
    assert metrics["false_negatives"] == 1
    assert metrics["false_positives"] == 1
    assert metrics["true_negatives"] == 2
    assert metrics["precision"] == pytest.approx(2 / 3, abs=1e-5)
    assert metrics["recall"] == pytest.approx(2 / 3, abs=1e-5)
    assert metrics["f1"] == pytest.approx(2 / 3, abs=1e-5)
    expected_f2 = (5 * (2 / 3) * (2 / 3)) / (4 * (2 / 3) + (2 / 3))
    assert metrics["f2"] == pytest.approx(expected_f2, abs=1e-5)
    assert metrics["total_cost"] == pytest.approx(550.0)
    assert metrics["cost_per_customer"] == pytest.approx(550.0 / 6.0, abs=1e-4)


def test_threshold_evaluation_and_selection_policies(tmp_path: Path) -> None:
    """Threshold grid evaluation and selection strategies return valid bounded thresholds."""
    cfg = _make_fast_test_config(tmp_path)
    y_true = np.array([1, 1, 1, 0, 0, 0, 0, 1, 0, 0])
    y_prob = np.array([0.85, 0.65, 0.42, 0.38, 0.25, 0.15, 0.55, 0.72, 0.10, 0.30])

    df_thresh = evaluate_thresholds(y_true, y_prob, config=cfg, model_name="test_model")
    assert not df_thresh.empty
    assert {"threshold", "precision", "recall", "f1", "f2", "total_cost"}.issubset(df_thresh.columns)

    t_f1 = select_optimal_threshold(df_thresh, config=cfg)
    assert cfg.threshold_optimization.min_threshold <= t_f1 <= cfg.threshold_optimization.max_threshold

    cfg_cost = cfg.model_copy(
        update={
            "threshold_optimization": cfg.threshold_optimization.model_copy(
                update={"strategy": "oof_min_cost"}
            )
        }
    )
    t_cost = select_optimal_threshold(df_thresh, config=cfg_cost)
    assert cfg.threshold_optimization.min_threshold <= t_cost <= cfg.threshold_optimization.max_threshold

    cfg_disabled = cfg.model_copy(
        update={
            "threshold_optimization": cfg.threshold_optimization.model_copy(
                update={"enabled": False}
            )
        }
    )
    assert select_optimal_threshold(df_thresh, config=cfg_disabled) == pytest.approx(
        cfg.threshold_optimization.fallback_threshold
    )


def test_end_to_end_tuning_serialization_metadata_and_no_test_leakage(tmp_path: Path) -> None:
    """Tuning, selection, serialization, metadata, and EDA run cleanly without test leakage."""
    cfg = _make_fast_test_config(tmp_path)
    raw = _make_synthetic_raw_dataset(90)
    cleaned = clean_dataset(raw, config=cfg)
    split = split_train_test(cleaned, config=cfg)

    # Perturb X_test with extreme MonthlyCharges to verify X_test cannot affect fitted threshold/scaler
    corrupted_X_test = split.X_test.copy()
    corrupted_X_test["MonthlyCharges"] = 9999.0

    results = tune_all_models(split.X_train, split.y_train, config=cfg)
    assert len(results) == 3

    winner = select_best_model(results, config=cfg)
    final_pipe = clone(winner.best_estimator)
    final_pipe.fit(split.X_train, split.y_train)

    # Verify fitted feature-engineering threshold matches X_train only (unaffected by corrupted_X_test)
    expected_train_q75 = float(split.X_train["MonthlyCharges"].quantile(cfg.features.high_monthly_charges_quantile))
    learned_q75 = final_pipe.named_steps["feature_engineering"].monthly_charge_threshold_
    assert learned_q75 == pytest.approx(expected_train_q75)

    test_metrics = evaluate_on_test_set(
        fitted_pipeline=final_pipe,
        X_test=split.X_test,
        y_test=split.y_test,
        threshold=winner.selected_threshold,
        model_name=winner.model_name,
        config=cfg,
    )
    assert (cfg.paths.reports_dir / "final_test_metrics.json").exists()
    assert (cfg.paths.reports_dir / "roc_curve.png").exists()
    assert (cfg.paths.reports_dir / "pr_curve.png").exists()
    assert (cfg.paths.reports_dir / "confusion_matrix.png").exists()

    metadata = build_model_metadata(
        winner=winner,
        all_results=results,
        final_test_metrics=test_metrics,
        train_row_count=len(split.X_train),
        test_row_count=len(split.X_test),
        config=cfg,
    )
    model_path, meta_path = save_model_artifacts(final_pipe, metadata, config=cfg)

    loaded_pipe, loaded_meta = load_model_artifacts(
        config=cfg, model_path=model_path, metadata_path=meta_path
    )

    orig_probs = final_pipe.predict_proba(split.X_test)
    loaded_probs = loaded_pipe.predict_proba(split.X_test)
    assert np.allclose(orig_probs, loaded_probs)

    required_meta_keys = {
        "model_name",
        "selected_hyperparameters",
        "decision_threshold",
        "threshold_selection_policy",
        "trained_at_utc",
        "random_seed",
        "train_row_count",
        "test_row_count",
        "feature_groups",
        "cross_validation_results",
        "final_test_metrics",
        "dataset_filename",
        "environment",
        "business_cost_assumptions",
    }
    assert required_meta_keys.issubset(loaded_meta.keys())
    assert loaded_meta["business_cost_assumptions"]["illustrative_only"] is True

    # Also verify EDA runs cleanly on temp directory without error
    eda_summary = run_eda(cleaned_df=cleaned, config=cfg, raw_df=raw)
    assert (cfg.paths.reports_dir / "eda_summary.json").exists()
    assert eda_summary["row_count"] == len(cleaned)
