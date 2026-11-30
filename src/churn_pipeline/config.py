"""Centralized configuration loading, validation, and path resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "config" / "config.yaml"


class ConfigurationError(Exception):
    """Raised when configuration loading or validation fails."""


class ProjectConfig(BaseModel):
    """Project-level metadata and reproducibility settings."""

    name: str = Field(..., min_length=1)
    version: str = Field(..., min_length=1)
    random_seed: int = Field(..., ge=0)


class PathsConfig(BaseModel):
    """Filesystem paths resolved relative to the project root."""

    raw_data_path: Path
    processed_data_dir: Path
    artifacts_dir: Path
    reports_dir: Path
    logs_dir: Path
    model_filename: str = Field(..., min_length=1)
    metadata_filename: str = Field(..., min_length=1)

    @property
    def model_path(self) -> Path:
        """Full path to the serialized model pipeline."""
        return self.artifacts_dir / self.model_filename

    @property
    def metadata_path(self) -> Path:
        """Full path to the model metadata JSON file."""
        return self.artifacts_dir / self.metadata_filename

    def resolve_against(self, root: Path) -> "PathsConfig":
        """Resolve any relative path against the given project root."""
        resolved_root = root.resolve()

        def _resolve(path_value: Path) -> Path:
            return path_value if path_value.is_absolute() else (resolved_root / path_value).resolve()

        return PathsConfig(
            raw_data_path=_resolve(self.raw_data_path),
            processed_data_dir=_resolve(self.processed_data_dir),
            artifacts_dir=_resolve(self.artifacts_dir),
            reports_dir=_resolve(self.reports_dir),
            logs_dir=_resolve(self.logs_dir),
            model_filename=self.model_filename,
            metadata_filename=self.metadata_filename,
        )


class DataConfig(BaseModel):
    """Dataset schema, splitting, and cross-validation configuration."""

    id_column: str = Field(..., min_length=1)
    target_column: str = Field(..., min_length=1)
    positive_label: str = Field(..., min_length=1)
    negative_label: str = Field(..., min_length=1)
    test_size: float = Field(..., gt=0.0, lt=1.0)
    cv_folds: int = Field(..., ge=2, le=20)

    @model_validator(mode="after")
    def validate_distinct_labels(self) -> "DataConfig":
        """Ensure positive and negative target labels are distinct."""
        if self.positive_label == self.negative_label:
            raise ValueError("positive_label and negative_label must be different.")
        return self


class FeaturesConfig(BaseModel):
    """Feature engineering parameters."""

    high_monthly_charges_quantile: float = Field(..., gt=0.0, lt=1.0)
    tenure_bins: list[int] = Field(..., min_length=2)
    tenure_labels: list[str] = Field(..., min_length=1)

    @model_validator(mode="after")
    def validate_bins_and_labels(self) -> "FeaturesConfig":
        """Ensure tenure bins are strictly increasing and match label count."""
        if any(b1 >= b2 for b1, b2 in zip(self.tenure_bins, self.tenure_bins[1:])):
            raise ValueError("tenure_bins must be strictly increasing.")
        if len(self.tenure_labels) != len(self.tenure_bins) - 1:
            raise ValueError("tenure_labels must have length len(tenure_bins) - 1.")
        return self


class EvaluationConfig(BaseModel):
    """Model evaluation metrics configuration."""

    primary_cv_metric: str = Field(..., min_length=1)
    search_n_jobs: int = Field(default=2, ge=-1)
    metrics: list[str] = Field(..., min_length=1)

    @model_validator(mode="after")
    def validate_primary_metric(self) -> "EvaluationConfig":
        """Ensure primary CV metric is present in the configured metric list."""
        if self.primary_cv_metric not in self.metrics:
            raise ValueError(
                f"primary_cv_metric '{self.primary_cv_metric}' must be included in evaluation.metrics."
            )
        if self.search_n_jobs == 0:
            raise ValueError("search_n_jobs cannot be 0; use 1, a positive integer, or -1.")
        return self


class ModelSelectionConfig(BaseModel):
    """Policy for choosing the winning model using training-only metrics."""

    strategy: str = Field(default="cv_roc_auc", min_length=1)

    @field_validator("strategy")
    @classmethod
    def validate_strategy(cls, value: str) -> str:
        """Restrict selection strategy to supported training-only policies."""
        allowed = {"cv_roc_auc", "oof_f1", "oof_min_cost"}
        if value not in allowed:
            raise ValueError(f"model_selection.strategy must be one of {sorted(allowed)}.")
        return value


class BusinessCostsConfig(BaseModel):
    """Illustrative cost assumptions for threshold and confusion-matrix analysis."""

    illustrative_only: bool = True
    currency: str = Field(default="USD", min_length=1)
    false_negative_cost: float = Field(default=500.0, ge=0.0)
    false_positive_cost: float = Field(default=50.0, ge=0.0)


class ThresholdOptimizationConfig(BaseModel):
    """Decision threshold tuning policy."""

    enabled: bool
    strategy: str = Field(..., min_length=1)
    min_threshold: float = Field(..., gt=0.0, lt=1.0)
    max_threshold: float = Field(..., gt=0.0, lt=1.0)
    step: float = Field(..., gt=0.0, lt=0.5)
    fallback_threshold: float = Field(..., gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def validate_bounds(self) -> "ThresholdOptimizationConfig":
        """Ensure threshold search bounds are ordered properly."""
        if self.min_threshold >= self.max_threshold:
            raise ValueError("min_threshold must be strictly less than max_threshold.")
        return self


class AppConfig(BaseModel):
    """Root application configuration."""

    project: ProjectConfig
    paths: PathsConfig
    data: DataConfig
    features: FeaturesConfig
    models: dict[str, dict[str, Any]] = Field(..., min_length=1)
    evaluation: EvaluationConfig
    model_selection: ModelSelectionConfig = Field(default_factory=ModelSelectionConfig)
    threshold_optimization: ThresholdOptimizationConfig
    business_costs: BusinessCostsConfig = Field(default_factory=BusinessCostsConfig)

    @field_validator("models")
    @classmethod
    def validate_models_non_empty(cls, value: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """Ensure at least one model configuration block is provided."""
        if not value:
            raise ValueError("models configuration cannot be empty.")
        return value


def load_config(
    config_path: Path | str | None = None,
    project_root: Path | None = None,
) -> AppConfig:
    """Load, validate, and resolve application configuration from YAML.

    Args:
        config_path: Optional path to a YAML configuration file. Defaults to
            `<project_root>/config/config.yaml`.
        project_root: Optional root directory used for resolving relative paths.
            Defaults to the repository root derived from this module's location.

    Returns:
        Validated `AppConfig` instance with all paths resolved against `project_root`.

    Raises:
        ConfigurationError: If the file does not exist, contains invalid YAML,
            or fails schema validation.
    """
    resolved_root = (project_root or PROJECT_ROOT).resolve()
    if config_path is None:
        resolved_config_path = resolved_root / "config" / "config.yaml"
    else:
        candidate = Path(config_path)
        resolved_config_path = (
            candidate if candidate.is_absolute() else (resolved_root / candidate).resolve()
        )

    if not resolved_config_path.exists():
        raise ConfigurationError(f"Configuration file not found: {resolved_config_path}")

    try:
        with resolved_config_path.open("r", encoding="utf-8") as file:
            raw_data = yaml.safe_load(file)
    except yaml.YAMLError as exc:
        raise ConfigurationError(
            f"Malformed YAML in configuration file {resolved_config_path}: {exc}"
        ) from exc

    if not isinstance(raw_data, dict):
        raise ConfigurationError(
            f"Configuration root in {resolved_config_path} must be a YAML mapping."
        )

    try:
        config = AppConfig.model_validate(raw_data)
    except ValidationError as exc:
        raise ConfigurationError(
            f"Invalid configuration in {resolved_config_path}:\n{exc}"
        ) from exc

    return config.model_copy(update={"paths": config.paths.resolve_against(resolved_root)})
