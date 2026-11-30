"""Focused tests verifying training-only EDA scope and holdout exclusion."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from churn_pipeline import train as train_module
from churn_pipeline.config import load_config
from churn_pipeline.data import clean_dataset, split_train_test
from churn_pipeline.eda import run_eda


def _make_distinct_split_dataset() -> pd.DataFrame:
    """Build a synthetic cleaned-compatible dataset with 20 train-eligible and holdout rows."""
    rows: list[dict[str, object]] = []
    for idx in range(25):
        is_churn = idx % 5 == 0  # 5 positives (20%), 20 negatives (80%)
        rows.append(
            {
                "customerID": f"{idx:04d}-EDA",
                "gender": "Female" if idx % 2 == 0 else "Male",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 12 + idx,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "Yes",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month" if is_churn else "One year",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 50.0 + idx,
                "TotalCharges": str((12 + idx) * (50.0 + idx)),
                "Churn": "Yes" if is_churn else "No",
            }
        )
    return pd.DataFrame(rows)


def test_run_eda_records_training_split_only_scope_and_excludes_holdout_rows(
    tmp_path: Path,
) -> None:
    """EDA computed on cleaned_df.loc[split.X_train.index] excludes all holdout records."""
    cfg = load_config()
    raw = _make_distinct_split_dataset()
    cleaned = clean_dataset(raw, config=cfg)
    split = split_train_test(cleaned, config=cfg)

    # Inject a unique sentinel contract category ONLY into holdout test rows in a copy
    # to prove holdout rows never enter training-scoped EDA outputs.
    marked = cleaned.copy()
    marked.loc[split.X_test.index, "Contract"] = "Two year"
    train_eda_df = marked.loc[split.X_train.index].copy()

    summary = run_eda(
        cleaned_df=train_eda_df,
        config=cfg,
        reports_dir=tmp_path / "reports",
        eda_scope="training_split_only",
    )

    saved = json.loads((tmp_path / "reports" / "eda_summary.json").read_text(encoding="utf-8"))
    assert summary["eda_scope"] == "training_split_only"
    assert saved["eda_scope"] == "training_split_only"
    assert saved["row_count"] == len(split.X_train)
    assert saved["target_distribution"]["1"]["count"] == int(split.y_train.sum())
    assert saved["target_distribution"]["0"]["count"] == int((split.y_train == 0).sum())

    # Holdout-only category ("Two year") must not appear in training EDA
    contract_names = {item["Contract"] for item in saved["churn_by_contract"]}
    assert "Two year" not in contract_names


def test_training_pipeline_passes_exact_training_indices_to_run_eda(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """run_training_pipeline passes cleaned_df.loc[split.X_train.index] with customerID and Churn to run_eda."""
    base_cfg = load_config()
    csv_path = tmp_path / "telco.csv"
    raw = _make_distinct_split_dataset()
    raw.to_csv(csv_path, index=False)

    test_cfg = base_cfg.model_copy(
        update={
            "paths": base_cfg.paths.model_copy(
                update={
                    "raw_data_path": csv_path,
                    "artifacts_dir": tmp_path / "artifacts",
                    "reports_dir": tmp_path / "artifacts" / "reports",
                    "logs_dir": tmp_path / "logs",
                }
            )
        }
    )

    cleaned_expected = clean_dataset(raw, config=test_cfg)
    split_expected = split_train_test(cleaned_expected, config=test_cfg)

    captured: dict[str, object] = {}

    def _fake_run_eda(*, cleaned_df: pd.DataFrame, config: object, eda_scope: str, **kwargs: object) -> dict[str, object]:
        captured["eda_df"] = cleaned_df.copy()
        captured["eda_scope"] = eda_scope
        captured["raw_df"] = kwargs.get("raw_df")
        return {"eda_scope": eda_scope, "row_count": len(cleaned_df)}

    fake_winner = MagicMock()
    fake_winner.model_name = "logistic_regression"
    fake_winner.selected_threshold = 0.5
    fake_winner.best_estimator = MagicMock()

    monkeypatch.setattr(train_module, "run_eda", _fake_run_eda)
    monkeypatch.setattr(train_module, "tune_all_models", lambda **kwargs: [fake_winner])
    monkeypatch.setattr(train_module, "select_best_model", lambda *args, **kwargs: fake_winner)
    monkeypatch.setattr(train_module, "save_training_reports", lambda **kwargs: tmp_path / "artifacts" / "reports")
    monkeypatch.setattr(train_module, "clone", lambda est: MagicMock())
    monkeypatch.setattr(train_module, "evaluate_on_test_set", lambda **kwargs: {"roc_auc": 0.8})
    monkeypatch.setattr(train_module, "build_model_metadata", lambda **kwargs: {"model_name": "logistic_regression"})
    monkeypatch.setattr(
        train_module,
        "save_model_artifacts",
        lambda **kwargs: (tmp_path / "m.joblib", tmp_path / "m.json"),
    )

    train_module.run_training_pipeline(config=test_cfg, skip_eda=False)

    eda_df = captured["eda_df"]
    assert isinstance(eda_df, pd.DataFrame)
    assert captured["eda_scope"] == "training_split_only"
    assert captured["raw_df"] is None
    assert len(eda_df) == len(split_expected.X_train)
    assert list(eda_df.index) == list(split_expected.X_train.index)
    assert "customerID" in eda_df.columns
    assert "Churn" in eda_df.columns
    pd.testing.assert_series_equal(eda_df["Churn"], split_expected.y_train)
