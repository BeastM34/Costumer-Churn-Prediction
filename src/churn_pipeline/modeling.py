"""Leakage-safe preprocessing pipelines, CV hyperparameter tuning, OOF threshold tuning, evaluation, and serialization."""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, ParameterGrid, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn_pipeline.config import AppConfig, load_config
from churn_pipeline.features import (
    CATEGORICAL_FEATURES,
    ENGINEERED_CATEGORICAL_FEATURES,
    ENGINEERED_NUMERIC_FEATURES,
    NUMERIC_FEATURES,
    RAW_CATEGORICAL_FEATURES,
    RAW_NUMERIC_FEATURES,
    TelcoFeatureEngineer,
)
from churn_pipeline.logging_utils import setup_logging

logger = setup_logging(__name__)

SCORING_METRICS: dict[str, str] = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "f1": "f1",
    "precision": "precision",
    "recall": "recall",
    "accuracy": "accuracy",
}


@dataclass(frozen=True)
class ModelTuningResult:
    """Training-only cross-validation and OOF threshold results for a tuned model."""

    model_name: str
    best_estimator: Pipeline
    best_params: dict[str, Any]
    cv_metrics: dict[str, float]
    cv_elapsed_seconds: float
    n_candidates: int
    n_fits: int
    oof_probabilities: np.ndarray
    selected_threshold: float
    oof_metrics_at_threshold: dict[str, Any]
    threshold_table: pd.DataFrame


def verify_feature_coverage(
    id_column: str = "customerID",
    target_column: str = "Churn",
) -> None:
    """Validate that numeric and categorical feature lists are disjoint and exclude ID/target."""
    num_set = set(NUMERIC_FEATURES)
    cat_set = set(CATEGORICAL_FEATURES)
    overlap = num_set.intersection(cat_set)
    if overlap:
        raise ValueError(f"Features assigned to both numeric and categorical sets: {sorted(overlap)}")

    forbidden = {id_column, target_column}
    leaked = (num_set | cat_set).intersection(forbidden)
    if leaked:
        raise ValueError(f"Identifier or target columns must not appear in feature lists: {sorted(leaked)}")


def build_preprocessor() -> ColumnTransformer:
    """Build the ColumnTransformer with median+scaling for numerics and imputation+OHE for categoricals."""
    verify_feature_coverage()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, list(NUMERIC_FEATURES)),
            ("cat", categorical_transformer, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
    )


def build_classifier(model_name: str, config: AppConfig) -> Any:
    """Instantiate a supported classifier configured with the global random seed."""
    seed = config.project.random_seed
    model_cfg = config.models.get(model_name, {})

    if model_name == "logistic_regression":
        max_iter = int(model_cfg.get("max_iter", 2000))
        return LogisticRegression(max_iter=max_iter, random_state=seed)
    if model_name == "random_forest":
        return RandomForestClassifier(random_state=seed)
    if model_name == "gradient_boosting":
        return GradientBoostingClassifier(random_state=seed)

    raise ValueError(
        f"Unsupported model '{model_name}'. Expected one of: "
        "'logistic_regression', 'random_forest', 'gradient_boosting'."
    )


def build_model_pipeline(model_name: str, config: AppConfig | None = None) -> Pipeline:
    """Construct the complete leakage-safe sklearn Pipeline: FeatureEngineer -> Preprocessor -> Classifier."""
    cfg = config or load_config()
    verify_feature_coverage(
        id_column=cfg.data.id_column,
        target_column=cfg.data.target_column,
    )

    feature_engineer = TelcoFeatureEngineer(
        high_monthly_charges_quantile=cfg.features.high_monthly_charges_quantile,
        tenure_bins=tuple(cfg.features.tenure_bins),
        tenure_labels=tuple(cfg.features.tenure_labels),
        id_column=cfg.data.id_column,
        target_column=cfg.data.target_column,
    )
    preprocessor = build_preprocessor()
    classifier = build_classifier(model_name=model_name, config=cfg)

    return Pipeline(
        steps=[
            ("feature_engineering", feature_engineer),
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def get_cv_splitter(config: AppConfig) -> StratifiedKFold:
    """Create the reproducible StratifiedKFold cross-validator."""
    return StratifiedKFold(
        n_splits=config.data.cv_folds,
        shuffle=True,
        random_state=config.project.random_seed,
    )


def _normalize_param_grid(raw_grid: dict[str, list[Any]]) -> dict[str, list[Any]]:
    """Convert YAML parameter grid sequences into clean sklearn-compatible lists."""
    return {str(key): list(values) for key, values in raw_grid.items()}


def _serialize_param_dict(params: dict[str, Any]) -> dict[str, Any]:
    """Convert hyperparameter values into JSON-safe native Python types."""
    serialized: dict[str, Any] = {}
    for key, val in params.items():
        if isinstance(val, (np.integer,)):
            serialized[key] = int(val)
        elif isinstance(val, (np.floating,)):
            serialized[key] = float(val)
        else:
            serialized[key] = val
    return serialized


def compute_classification_metrics(
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    false_negative_cost: float,
    false_positive_cost: float,
) -> dict[str, Any]:
    """Compute threshold-dependent, threshold-independent, and business-cost metrics."""
    y_arr = np.asarray(y_true, dtype=int)
    prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (prob_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_arr, y_pred, labels=[0, 1]).ravel()
    total_cost = float((fn * false_negative_cost) + (fp * false_positive_cost))
    n_samples = len(y_arr)
    cost_per_customer = float(total_cost / n_samples) if n_samples > 0 else 0.0

    roc_auc = float(roc_auc_score(y_arr, prob_arr)) if len(np.unique(y_arr)) > 1 else float("nan")
    pr_auc = (
        float(average_precision_score(y_arr, prob_arr))
        if len(np.unique(y_arr)) > 1
        else float("nan")
    )

    return {
        "threshold": round(float(threshold), 4),
        "roc_auc": round(roc_auc, 6),
        "pr_auc": round(pr_auc, 6),
        "precision": round(float(precision_score(y_arr, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_arr, y_pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y_arr, y_pred, zero_division=0)), 6),
        "f2": round(float(fbeta_score(y_arr, y_pred, beta=2.0, zero_division=0)), 6),
        "accuracy": round(float(accuracy_score(y_arr, y_pred)), 6),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "total_cost": round(total_cost, 2),
        "cost_per_customer": round(cost_per_customer, 4),
    }


def evaluate_thresholds(
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    config: AppConfig,
    model_name: str = "",
) -> pd.DataFrame:
    """Evaluate classification and business-cost metrics across the configured threshold grid."""
    t_cfg = config.threshold_optimization
    cost_cfg = config.business_costs

    thresholds = np.round(
        np.arange(t_cfg.min_threshold, t_cfg.max_threshold + (t_cfg.step / 2.0), t_cfg.step),
        4,
    )
    thresholds = thresholds[(thresholds >= t_cfg.min_threshold) & (thresholds <= t_cfg.max_threshold)]

    rows: list[dict[str, Any]] = []
    for threshold in thresholds:
        metrics = compute_classification_metrics(
            y_true=y_true,
            y_prob=y_prob,
            threshold=float(threshold),
            false_negative_cost=cost_cfg.false_negative_cost,
            false_positive_cost=cost_cfg.false_positive_cost,
        )
        rows.append(
            {
                "model_name": model_name,
                "threshold": metrics["threshold"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "f2": metrics["f2"],
                "accuracy": metrics["accuracy"],
                "true_negatives": metrics["true_negatives"],
                "false_positives": metrics["false_positives"],
                "false_negatives": metrics["false_negatives"],
                "true_positives": metrics["true_positives"],
                "total_cost": metrics["total_cost"],
                "cost_per_customer": metrics["cost_per_customer"],
            }
        )

    return pd.DataFrame(rows)


def select_optimal_threshold(threshold_df: pd.DataFrame, config: AppConfig) -> float:
    """Select the decision threshold from training OOF metrics according to policy."""
    t_cfg = config.threshold_optimization
    if not t_cfg.enabled or threshold_df.empty:
        return float(t_cfg.fallback_threshold)

    work = threshold_df.copy()
    work["dist_to_half"] = (work["threshold"] - 0.50).abs()

    if t_cfg.strategy == "oof_f1_max":
        sorted_df = work.sort_values(
            by=["f1", "f2", "total_cost", "dist_to_half"],
            ascending=[False, False, True, True],
        )
    elif t_cfg.strategy == "oof_f2_max":
        sorted_df = work.sort_values(
            by=["f2", "f1", "total_cost", "dist_to_half"],
            ascending=[False, False, True, True],
        )
    elif t_cfg.strategy == "oof_min_cost":
        sorted_df = work.sort_values(
            by=["total_cost", "f1", "f2", "dist_to_half"],
            ascending=[True, False, False, True],
        )
    else:
        raise ValueError(
            f"Unsupported threshold_optimization.strategy '{t_cfg.strategy}'. "
            "Supported: 'oof_f1_max', 'oof_f2_max', 'oof_min_cost'."
        )

    return float(sorted_df.iloc[0]["threshold"])


def tune_single_model(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: AppConfig,
) -> ModelTuningResult:
    """Run stratified CV GridSearchCV and training-only OOF threshold tuning for one model."""
    pipeline = build_model_pipeline(model_name=model_name, config=config)
    raw_grid = config.models.get(model_name, {}).get("param_grid", {})
    param_grid = _normalize_param_grid(raw_grid)

    n_candidates = len(list(ParameterGrid(param_grid))) if param_grid else 1
    cv = get_cv_splitter(config)
    n_fits = n_candidates * config.data.cv_folds

    logger.info(
        "Starting GridSearchCV for '%s': %d parameter combinations x %d folds = %d total fits (n_jobs=%d).",
        model_name,
        n_candidates,
        config.data.cv_folds,
        n_fits,
        config.evaluation.search_n_jobs,
    )

    start_time = time.perf_counter()
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=SCORING_METRICS,
        refit=config.evaluation.primary_cv_metric,
        cv=cv,
        n_jobs=config.evaluation.search_n_jobs,
        return_train_score=False,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    elapsed = time.perf_counter() - start_time

    best_idx = int(search.best_index_)
    cv_results = search.cv_results_
    cv_metrics: dict[str, float] = {}
    for metric_name in SCORING_METRICS:
        cv_metrics[f"cv_{metric_name}_mean"] = round(
            float(cv_results[f"mean_test_{metric_name}"][best_idx]), 6
        )
        cv_metrics[f"cv_{metric_name}_std"] = round(
            float(cv_results[f"std_test_{metric_name}"][best_idx]), 6
        )

    logger.info(
        "Completed '%s' GridSearchCV in %.2fs | CV ROC-AUC=%.4f | CV PR-AUC=%.4f | CV F1=%.4f.",
        model_name,
        elapsed,
        cv_metrics["cv_roc_auc_mean"],
        cv_metrics["cv_pr_auc_mean"],
        cv_metrics["cv_f1_mean"],
    )

    # Generate training-only out-of-fold probabilities using the tuned hyperparameters.
    oof_probs = cross_val_predict(
        clone(search.best_estimator_),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=config.evaluation.search_n_jobs,
    )[:, 1]

    threshold_table = evaluate_thresholds(
        y_true=y_train,
        y_prob=oof_probs,
        config=config,
        model_name=model_name,
    )
    selected_threshold = select_optimal_threshold(threshold_table, config=config)
    oof_metrics = compute_classification_metrics(
        y_true=y_train,
        y_prob=oof_probs,
        threshold=selected_threshold,
        false_negative_cost=config.business_costs.false_negative_cost,
        false_positive_cost=config.business_costs.false_positive_cost,
    )

    logger.info(
        "OOF threshold tuning for '%s' (%s): threshold=%.2f | OOF F1=%.4f | OOF F2=%.4f | OOF Cost=%.2f.",
        model_name,
        config.threshold_optimization.strategy,
        selected_threshold,
        oof_metrics["f1"],
        oof_metrics["f2"],
        oof_metrics["total_cost"],
    )

    return ModelTuningResult(
        model_name=model_name,
        best_estimator=search.best_estimator_,
        best_params=_serialize_param_dict(search.best_params_),
        cv_metrics=cv_metrics,
        cv_elapsed_seconds=round(elapsed, 3),
        n_candidates=n_candidates,
        n_fits=n_fits,
        oof_probabilities=oof_probs,
        selected_threshold=selected_threshold,
        oof_metrics_at_threshold=oof_metrics,
        threshold_table=threshold_table,
    )


def tune_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: AppConfig,
) -> list[ModelTuningResult]:
    """Tune all configured candidate classifiers strictly on training data."""
    results: list[ModelTuningResult] = []
    for model_name in config.models:
        result = tune_single_model(
            model_name=model_name,
            X_train=X_train,
            y_train=y_train,
            config=config,
        )
        results.append(result)
    return results


def build_model_comparison_dataframe(results: list[ModelTuningResult]) -> pd.DataFrame:
    """Summarize CV and OOF metrics across all tuned models into a clean DataFrame."""
    rows: list[dict[str, Any]] = []
    for res in results:
        oof = res.oof_metrics_at_threshold
        rows.append(
            {
                "model_name": res.model_name,
                "n_candidates": res.n_candidates,
                "n_fits": res.n_fits,
                "cv_elapsed_seconds": res.cv_elapsed_seconds,
                "cv_roc_auc_mean": res.cv_metrics["cv_roc_auc_mean"],
                "cv_roc_auc_std": res.cv_metrics["cv_roc_auc_std"],
                "cv_pr_auc_mean": res.cv_metrics["cv_pr_auc_mean"],
                "cv_pr_auc_std": res.cv_metrics["cv_pr_auc_std"],
                "cv_f1_mean": res.cv_metrics["cv_f1_mean"],
                "cv_precision_mean": res.cv_metrics["cv_precision_mean"],
                "cv_recall_mean": res.cv_metrics["cv_recall_mean"],
                "cv_accuracy_mean": res.cv_metrics["cv_accuracy_mean"],
                "selected_threshold": res.selected_threshold,
                "oof_roc_auc": oof["roc_auc"],
                "oof_pr_auc": oof["pr_auc"],
                "oof_precision": oof["precision"],
                "oof_recall": oof["recall"],
                "oof_f1": oof["f1"],
                "oof_f2": oof["f2"],
                "oof_accuracy": oof["accuracy"],
                "oof_false_positives": oof["false_positives"],
                "oof_false_negatives": oof["false_negatives"],
                "oof_total_cost": oof["total_cost"],
                "oof_cost_per_customer": oof["cost_per_customer"],
                "best_params": json.dumps(res.best_params),
            }
        )
    return pd.DataFrame(rows)


def select_best_model(results: list[ModelTuningResult], config: AppConfig) -> ModelTuningResult:
    """Select the winning model strictly from training-only CV/OOF results."""
    if not results:
        raise ValueError("Cannot select best model from an empty results list.")

    strategy = config.model_selection.strategy
    if strategy == "cv_roc_auc":
        ranked = sorted(
            results,
            key=lambda r: (
                r.cv_metrics["cv_roc_auc_mean"],
                r.cv_metrics["cv_pr_auc_mean"],
                r.oof_metrics_at_threshold["f1"],
                -r.oof_metrics_at_threshold["total_cost"],
            ),
            reverse=True,
        )
    elif strategy == "oof_f1":
        ranked = sorted(
            results,
            key=lambda r: (
                r.oof_metrics_at_threshold["f1"],
                r.cv_metrics["cv_roc_auc_mean"],
                r.cv_metrics["cv_pr_auc_mean"],
            ),
            reverse=True,
        )
    elif strategy == "oof_min_cost":
        ranked = sorted(
            results,
            key=lambda r: (
                -r.oof_metrics_at_threshold["total_cost"],
                r.cv_metrics["cv_roc_auc_mean"],
                r.oof_metrics_at_threshold["f1"],
            ),
            reverse=True,
        )
    else:
        raise ValueError(f"Unsupported model_selection.strategy: {strategy}")

    winner = ranked[0]
    logger.info(
        "Selected best model '%s' via policy '%s' (CV ROC-AUC=%.4f, CV PR-AUC=%.4f, OOF F1=%.4f, threshold=%.2f).",
        winner.model_name,
        strategy,
        winner.cv_metrics["cv_roc_auc_mean"],
        winner.cv_metrics["cv_pr_auc_mean"],
        winner.oof_metrics_at_threshold["f1"],
        winner.selected_threshold,
    )
    return winner


def save_training_reports(
    results: list[ModelTuningResult],
    winner: ModelTuningResult,
    config: AppConfig,
    reports_dir: Path | None = None,
) -> Path:
    """Export CV model comparison and OOF threshold analysis reports."""
    out_dir = Path(reports_dir or config.paths.reports_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    comparison_df = build_model_comparison_dataframe(results)
    comparison_csv_path = out_dir / "model_comparison.csv"
    comparison_df.to_csv(comparison_csv_path, index=False)

    comparison_json = {
        "model_selection_policy": config.model_selection.strategy,
        "selected_model": winner.model_name,
        "selected_threshold": winner.selected_threshold,
        "threshold_selection_policy": config.threshold_optimization.strategy,
        "illustrative_business_costs": {
            "illustrative_only": config.business_costs.illustrative_only,
            "currency": config.business_costs.currency,
            "false_negative_cost": config.business_costs.false_negative_cost,
            "false_positive_cost": config.business_costs.false_positive_cost,
        },
        "statistical_note": (
            "OOF probabilities are generated on training folds using hyperparameters already chosen "
            "by training CV; therefore, OOF threshold metrics are training-only selection estimates "
            "and are not independent of hyperparameter tuning. The holdout test set provides the "
            "unbiased final evaluation."
        ),
        "models": [
            {
                "model_name": res.model_name,
                "best_params": res.best_params,
                "cv_metrics": res.cv_metrics,
                "cv_elapsed_seconds": res.cv_elapsed_seconds,
                "n_candidates": res.n_candidates,
                "n_fits": res.n_fits,
                "selected_threshold": res.selected_threshold,
                "oof_metrics_at_threshold": res.oof_metrics_at_threshold,
            }
            for res in results
        ],
    }
    (out_dir / "model_comparison.json").write_text(
        json.dumps(comparison_json, indent=2), encoding="utf-8"
    )

    all_thresholds = pd.concat([res.threshold_table for res in results], ignore_index=True)
    all_thresholds.to_csv(out_dir / "threshold_analysis.csv", index=False)
    logger.info("Saved model comparison and threshold analysis reports to %s.", out_dir)
    return out_dir


def _save_evaluation_plots(
    y_test: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    cm: np.ndarray,
    model_name: str,
    threshold: float,
    out_dir: Path,
) -> list[str]:
    """Generate ROC curve, Precision-Recall curve, and Confusion Matrix heatmap on holdout test data."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. ROC curve
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    RocCurveDisplay.from_predictions(y_test, y_prob, name=model_name, ax=ax)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Baseline")
    ax.set_title(f"Holdout Test ROC Curve ({model_name})", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right")
    fig.savefig(out_dir / "roc_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Precision-Recall curve
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    PrecisionRecallDisplay.from_predictions(y_test, y_prob, name=model_name, ax=ax)
    ax.set_title(f"Holdout Test Precision-Recall Curve ({model_name})", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right")
    fig.savefig(out_dir / "pr_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Confusion Matrix heatmap
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Predicted No (0)", "Predicted Yes (1)"],
        yticklabels=["Actual No (0)", "Actual Yes (1)"],
        ax=ax,
    )
    ax.set_title(
        f"Holdout Test Confusion Matrix ({model_name}, threshold={threshold:.2f})",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return ["roc_curve.png", "pr_curve.png", "confusion_matrix.png"]


def evaluate_on_test_set(
    fitted_pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float,
    model_name: str,
    config: AppConfig,
    reports_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate the final fitted pipeline once on the untouched holdout test set."""
    out_dir = Path(reports_dir or config.paths.reports_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    test_probs = fitted_pipeline.predict_proba(X_test)[:, 1]
    metrics = compute_classification_metrics(
        y_true=y_test,
        y_prob=test_probs,
        threshold=threshold,
        false_negative_cost=config.business_costs.false_negative_cost,
        false_positive_cost=config.business_costs.false_positive_cost,
    )
    metrics["model_name"] = model_name
    metrics["test_row_count"] = int(len(X_test))
    metrics["business_cost_assumptions"] = {
        "illustrative_only": config.business_costs.illustrative_only,
        "currency": config.business_costs.currency,
        "false_negative_cost": config.business_costs.false_negative_cost,
        "false_positive_cost": config.business_costs.false_positive_cost,
    }

    cm_array = np.array(metrics["confusion_matrix"], dtype=int)
    plots = _save_evaluation_plots(
        y_test=y_test,
        y_prob=test_probs,
        cm=cm_array,
        model_name=model_name,
        threshold=threshold,
        out_dir=out_dir,
    )
    metrics["generated_plots"] = plots

    (out_dir / "final_test_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    logger.info(
        "Final test evaluation (%s @ threshold=%.2f): ROC-AUC=%.4f | PR-AUC=%.4f | F1=%.4f | F2=%.4f | Recall=%.4f | Precision=%.4f | Accuracy=%.4f | Cost=%.2f.",
        model_name,
        threshold,
        metrics["roc_auc"],
        metrics["pr_auc"],
        metrics["f1"],
        metrics["f2"],
        metrics["recall"],
        metrics["precision"],
        metrics["accuracy"],
        metrics["total_cost"],
    )
    return metrics


def build_model_metadata(
    winner: ModelTuningResult,
    all_results: list[ModelTuningResult],
    final_test_metrics: dict[str, Any],
    train_row_count: int,
    test_row_count: int,
    config: AppConfig,
) -> dict[str, Any]:
    """Assemble structured metadata accompanying the serialized pipeline artifact."""
    return {
        "project_name": config.project.name,
        "project_version": config.project.version,
        "model_name": winner.model_name,
        "selected_hyperparameters": winner.best_params,
        "decision_threshold": winner.selected_threshold,
        "threshold_selection_policy": config.threshold_optimization.strategy,
        "model_selection_policy": config.model_selection.strategy,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": config.project.random_seed,
        "train_row_count": int(train_row_count),
        "test_row_count": int(test_row_count),
        "dataset_filename": config.paths.raw_data_path.name,
        "feature_groups": {
            "raw_numeric_features": list(RAW_NUMERIC_FEATURES),
            "raw_categorical_features": list(RAW_CATEGORICAL_FEATURES),
            "engineered_numeric_features": list(ENGINEERED_NUMERIC_FEATURES),
            "engineered_categorical_features": list(ENGINEERED_CATEGORICAL_FEATURES),
            "all_numeric_features": list(NUMERIC_FEATURES),
            "all_categorical_features": list(CATEGORICAL_FEATURES),
        },
        "cross_validation_results": {
            res.model_name: {
                "best_params": res.best_params,
                "cv_metrics": res.cv_metrics,
                "oof_selected_threshold": res.selected_threshold,
                "oof_metrics_at_threshold": res.oof_metrics_at_threshold,
            }
            for res in all_results
        },
        "final_test_metrics": final_test_metrics,
        "business_cost_assumptions": {
            "illustrative_only": config.business_costs.illustrative_only,
            "currency": config.business_costs.currency,
            "false_negative_cost": config.business_costs.false_negative_cost,
            "false_positive_cost": config.business_costs.false_positive_cost,
            "disclaimer": (
                "Cost values are illustrative assumptions configured for threshold trade-off "
                "analysis and do not represent audited company financial figures."
            ),
        },
        "statistical_notes": (
            "Decision threshold was tuned using training-only out-of-fold probabilities after "
            "hyperparameter selection; holdout test evaluation was performed once after both "
            "model and threshold selection completed."
        ),
        "environment": {
            "python_version": sys.version.split()[0],
            "scikit_learn_version": sklearn.__version__,
        },
    }


def save_model_artifacts(
    fitted_pipeline: Pipeline,
    metadata: dict[str, Any],
    config: AppConfig,
    model_path: Path | None = None,
    metadata_path: Path | None = None,
) -> tuple[Path, Path]:
    """Atomically serialize the fitted complete pipeline and metadata JSON."""
    target_model_path = Path(model_path or config.paths.model_path).resolve()
    target_metadata_path = Path(metadata_path or config.paths.metadata_path).resolve()

    target_model_path.parent.mkdir(parents=True, exist_ok=True)
    target_metadata_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_model_path = target_model_path.with_suffix(".joblib.tmp")
    tmp_meta_path = target_metadata_path.with_suffix(".json.tmp")

    try:
        joblib.dump(fitted_pipeline, tmp_model_path)
        tmp_meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        tmp_model_path.replace(target_model_path)
        tmp_meta_path.replace(target_metadata_path)
    finally:
        if tmp_model_path.exists():
            tmp_model_path.unlink(missing_ok=True)
        if tmp_meta_path.exists():
            tmp_meta_path.unlink(missing_ok=True)

    logger.info("Saved model pipeline to %s and metadata to %s.", target_model_path, target_metadata_path)
    return target_model_path, target_metadata_path


def load_model_artifacts(
    config: AppConfig | None = None,
    model_path: Path | None = None,
    metadata_path: Path | None = None,
) -> tuple[Pipeline, dict[str, Any]]:
    """Load the serialized pipeline and metadata JSON for downstream inference."""
    cfg = config or load_config()
    resolved_model_path = Path(model_path or cfg.paths.model_path).resolve()
    resolved_meta_path = Path(metadata_path or cfg.paths.metadata_path).resolve()

    if not resolved_model_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {resolved_model_path}")
    if not resolved_meta_path.exists():
        raise FileNotFoundError(f"Model metadata not found: {resolved_meta_path}")

    pipeline = joblib.load(resolved_model_path)
    metadata = json.loads(resolved_meta_path.read_text(encoding="utf-8"))
    return pipeline, metadata
