"""Command-line training entrypoint for the Customer Churn Prediction Pipeline."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from sklearn.base import clone

from churn_pipeline.config import AppConfig, load_config
from churn_pipeline.data import clean_dataset, load_raw_dataset, split_train_test
from churn_pipeline.eda import run_eda
from churn_pipeline.logging_utils import setup_logging
from churn_pipeline.modeling import (
    build_model_metadata,
    evaluate_on_test_set,
    save_model_artifacts,
    save_training_reports,
    select_best_model,
    tune_all_models,
)


def run_training_pipeline(
    config: AppConfig | None = None,
    skip_eda: bool = False,
) -> dict[str, object]:
    """Execute the end-to-end training, EDA, CV tuning, OOF threshold selection, test evaluation, and export."""
    cfg = config or load_config()
    logger = setup_logging(
        name="churn_pipeline",
        log_file=cfg.paths.logs_dir / "train.log",
    )

    overall_start = time.perf_counter()
    logger.info("Starting training pipeline: %s (seed=%d)", cfg.project.name, cfg.project.random_seed)

    raw_df = load_raw_dataset(config=cfg)
    cleaned_df = clean_dataset(raw_df, config=cfg)
    split = split_train_test(cleaned_df, config=cfg)

    eda_summary = None
    if not skip_eda:
        train_eda_df = cleaned_df.loc[split.X_train.index].copy()
        eda_summary = run_eda(
            cleaned_df=train_eda_df,
            config=cfg,
            eda_scope="training_split_only",
        )

    tuning_results = tune_all_models(
        X_train=split.X_train,
        y_train=split.y_train,
        config=cfg,
    )
    winner = select_best_model(tuning_results, config=cfg)
    save_training_reports(results=tuning_results, winner=winner, config=cfg)

    # Fit a clean clone of the winning pipeline strictly on training data before test evaluation.
    final_pipeline = clone(winner.best_estimator)
    final_pipeline.fit(split.X_train, split.y_train)

    final_test_metrics = evaluate_on_test_set(
        fitted_pipeline=final_pipeline,
        X_test=split.X_test,
        y_test=split.y_test,
        threshold=winner.selected_threshold,
        model_name=winner.model_name,
        config=cfg,
    )

    metadata = build_model_metadata(
        winner=winner,
        all_results=tuning_results,
        final_test_metrics=final_test_metrics,
        train_row_count=len(split.X_train),
        test_row_count=len(split.X_test),
        config=cfg,
    )
    model_path, metadata_path = save_model_artifacts(
        fitted_pipeline=final_pipeline,
        metadata=metadata,
        config=cfg,
    )

    elapsed = time.perf_counter() - overall_start
    logger.info("Training pipeline completed in %.2fs.", elapsed)

    return {
        "selected_model": winner.model_name,
        "selected_threshold": winner.selected_threshold,
        "final_test_metrics": final_test_metrics,
        "model_path": str(model_path),
        "metadata_path": str(metadata_path),
        "eda_generated": eda_summary is not None,
        "elapsed_seconds": round(elapsed, 2),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run EDA, cross-validated model training, threshold tuning, and evaluation."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to YAML configuration file.",
    )
    parser.add_argument(
        "--skip-eda",
        action="store_true",
        help="Skip generating EDA summary and plots.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""
    args = _parse_args()
    cfg = load_config(config_path=args.config)
    run_training_pipeline(config=cfg, skip_eda=args.skip_eda)


if __name__ == "__main__":
    main()
