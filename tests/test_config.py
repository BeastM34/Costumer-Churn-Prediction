"""Unit tests for configuration loading, validation, and path resolution."""

from __future__ import annotations

from pathlib import Path

import pytest

from churn_pipeline.config import ConfigurationError, PROJECT_ROOT, load_config


def test_load_default_config() -> None:
    """Default config.yaml loads cleanly with expected core parameters."""
    cfg = load_config()
    assert cfg.project.name == "Customer Churn Prediction Pipeline"
    assert cfg.project.random_seed == 42
    assert cfg.data.target_column == "Churn"
    assert cfg.data.positive_label == "Yes"
    assert cfg.data.test_size == 0.20
    assert cfg.data.cv_folds == 5
    assert "roc_auc" in cfg.evaluation.metrics
    assert cfg.threshold_optimization.enabled is True


def test_paths_resolve_against_project_root_regardless_of_cwd(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Relative paths must resolve against PROJECT_ROOT even when CWD changes."""
    monkeypatch.chdir(tmp_path)
    cfg = load_config()
    expected_root = PROJECT_ROOT.resolve()
    assert cfg.paths.raw_data_path == (
        expected_root / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    )
    assert cfg.paths.artifacts_dir == (expected_root / "artifacts")
    assert cfg.paths.model_path == (expected_root / "artifacts" / "churn_pipeline.joblib")
    assert cfg.paths.metadata_path == (expected_root / "artifacts" / "model_metadata.json")


def test_missing_config_raises_configuration_error(tmp_path: Path) -> None:
    """Missing configuration file produces a clear ConfigurationError."""
    missing = tmp_path / "nonexistent.yaml"
    with pytest.raises(ConfigurationError, match="Configuration file not found"):
        load_config(config_path=missing)


def test_invalid_yaml_raises_configuration_error(tmp_path: Path) -> None:
    """Malformed YAML produces ConfigurationError."""
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("project:\n  name: [unclosed\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Malformed YAML"):
        load_config(config_path=bad_yaml)


def test_invalid_schema_raises_configuration_error(tmp_path: Path) -> None:
    """Invalid configuration values trigger descriptive ConfigurationError."""
    invalid_cfg = tmp_path / "invalid.yaml"
    invalid_cfg.write_text(
        """
project:
  name: "Test"
  version: "0.1.0"
  random_seed: 42
paths:
  raw_data_path: "data/raw/telco.csv"
  processed_data_dir: "data/processed"
  artifacts_dir: "artifacts"
  reports_dir: "artifacts/reports"
  logs_dir: "logs"
  model_filename: "model.joblib"
  metadata_filename: "meta.json"
data:
  id_column: "customerID"
  target_column: "Churn"
  positive_label: "Yes"
  negative_label: "Yes"
  test_size: 0.2
  cv_folds: 5
features:
  high_monthly_charges_quantile: 0.75
  tenure_bins: [0, 12, 24]
  tenure_labels: ["0-12m", "13-24m"]
models:
  logistic_regression: {}
evaluation:
  primary_cv_metric: "roc_auc"
  metrics: ["roc_auc"]
threshold_optimization:
  enabled: true
  strategy: "oof_f1_max"
  min_threshold: 0.1
  max_threshold: 0.9
  step: 0.01
  fallback_threshold: 0.5
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="Invalid configuration"):
        load_config(config_path=invalid_cfg, project_root=tmp_path)
