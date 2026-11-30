"""Exploratory Data Analysis (EDA) reporting and visualization for Telco Churn."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from churn_pipeline.config import AppConfig, load_config
from churn_pipeline.data import summarize_dataset
from churn_pipeline.logging_utils import setup_logging

logger = setup_logging(__name__)

IMPORTANT_CATEGORICAL_COLUMNS: tuple[str, ...] = (
    "Contract",
    "InternetService",
    "PaymentMethod",
    "PaperlessBilling",
    "OnlineSecurity",
    "TechSupport",
    "Partner",
    "Dependents",
)


def _group_churn_stats(df: pd.DataFrame, group_col: str, target_col: str) -> list[dict[str, Any]]:
    """Compute aggregate counts and churn rates per category without exposing row-level data."""
    grouped = (
        df.groupby(group_col, observed=False)[target_col]
        .agg(total_customers="count", churn_count="sum", churn_rate="mean")
        .reset_index()
    )
    records: list[dict[str, Any]] = []
    for _, row in grouped.iterrows():
        total = int(row["total_customers"])
        churned = int(row["churn_count"])
        records.append(
            {
                group_col: str(row[group_col]),
                "total_customers": total,
                "churn_count": churned,
                "retained_count": total - churned,
                "churn_rate_pct": round(float(row["churn_rate"]) * 100.0, 2),
            }
        )
    return records


def _save_figure(fig: plt.Figure, output_path: Path) -> None:
    """Save figure safely with tight layout and close it immediately."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_eda(
    cleaned_df: pd.DataFrame,
    config: AppConfig | None = None,
    raw_df: pd.DataFrame | None = None,
    reports_dir: Path | None = None,
    eda_scope: str = "training_split_only",
) -> dict[str, Any]:
    """Perform descriptive EDA on the training split and export JSON summary and plots.

    Note: All statistics and plots here are strictly descriptive cohort summaries (not
    model-based feature importances) computed on the training split only, and do not
    fit or persist learned transformations.

    Args:
        cleaned_df: Cleaned training-split Telco DataFrame with numeric target `Churn` (0/1).
        config: Optional `AppConfig`. Loaded automatically if omitted.
        raw_df: Optional raw DataFrame used strictly for non-modeling dataset provenance counts.
        reports_dir: Optional directory override for saving EDA artifacts.
        eda_scope: Scope label recorded in `eda_summary.json` (default: `"training_split_only"`).

    Returns:
        Dictionary containing the structured EDA summary written to `eda_summary.json`.
    """
    cfg = config or load_config()
    out_dir = Path(reports_dir or cfg.paths.reports_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    target_col = cfg.data.target_column
    id_col = cfg.data.id_column

    sns.set_theme(style="whitegrid")

    # Build temporary descriptive copy with churn labels and deterministic tenure buckets.
    eda_df = cleaned_df.drop(columns=[col for col in (id_col,) if col in cleaned_df.columns]).copy()
    eda_df["churn_label"] = eda_df[target_col].map({0: "No (Retained)", 1: "Yes (Churned)"})

    bins = list(cfg.features.tenure_bins)
    effective_bins = [bins[0], *bins[1:-1], float("inf")]
    eda_df["tenure_group"] = pd.cut(
        eda_df["tenure"],
        bins=effective_bins,
        labels=list(cfg.features.tenure_labels),
        include_lowest=True,
        right=True,
    )

    dataset_overview = summarize_dataset(cleaned_df, target_column=target_col, id_column=id_col)
    dataset_provenance = (
        {
            "raw_row_count": int(len(raw_df)),
            "raw_column_count": int(raw_df.shape[1]),
        }
        if raw_df is not None
        else None
    )

    churn_by_contract = _group_churn_stats(eda_df, "Contract", target_col)
    churn_by_tenure_group = _group_churn_stats(eda_df, "tenure_group", target_col)
    churn_by_payment_method = _group_churn_stats(eda_df, "PaymentMethod", target_col)

    categorical_distributions: dict[str, list[dict[str, Any]]] = {}
    for col in IMPORTANT_CATEGORICAL_COLUMNS:
        if col in eda_df.columns:
            categorical_distributions[col] = _group_churn_stats(eda_df, col, target_col)

    numeric_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", target_col]
    present_num_cols = [col for col in numeric_cols if col in eda_df.columns]
    corr_matrix = eda_df[present_num_cols].corr(numeric_only=True)
    numeric_correlations = {
        str(r): {str(c): round(float(corr_matrix.loc[r, c]), 4) for c in corr_matrix.columns}
        for r in corr_matrix.index
    }

    # 1. Target distribution plot
    fig, ax = plt.subplots(figsize=(7, 4.5))
    order = ["No (Retained)", "Yes (Churned)"]
    counts = eda_df["churn_label"].value_counts().reindex(order).fillna(0)
    bars = ax.bar(counts.index, counts.values, color=["#2E86AB", "#D95F02"], width=0.55)
    total_n = len(eda_df)
    for bar, count in zip(bars, counts.values):
        pct = (count / total_n * 100.0) if total_n > 0 else 0.0
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(total_n * 0.015, 1.0),
            f"{int(count):,} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title(f"Customer Churn Distribution (Training Split, n={total_n:,})", fontsize=13, fontweight="bold")
    ax.set_xlabel("Churn Status")
    ax.set_ylabel("Customer Count")
    ax.set_ylim(0, max(counts.values) * 1.15 if len(counts) else 10)
    _save_figure(fig, out_dir / "churn_distribution.png")

    # 2. Churn by contract type
    fig, ax = plt.subplots(figsize=(8, 4.8))
    contract_df = pd.DataFrame(churn_by_contract)
    sns.barplot(data=contract_df, x="Contract", y="churn_rate_pct", hue="Contract", palette="viridis", legend=False, ax=ax)
    for idx, row in contract_df.iterrows():
        ax.text(
            idx,
            row["churn_rate_pct"] + 1.0,
            f"{row['churn_rate_pct']:.1f}%\n(n={row['total_customers']:,})",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_title("Churn Rate by Contract Type (Training Split)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Contract Type")
    ax.set_ylabel("Churn Rate (%)")
    ax.set_ylim(0, min(100.0, contract_df["churn_rate_pct"].max() * 1.25 + 5.0))
    _save_figure(fig, out_dir / "churn_by_contract.png")

    # 3. Churn by tenure group
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    tenure_df = pd.DataFrame(churn_by_tenure_group)
    sns.barplot(
        data=tenure_df,
        x="tenure_group",
        y="churn_rate_pct",
        hue="tenure_group",
        palette="magma",
        legend=False,
        ax=ax,
    )
    for idx, row in tenure_df.iterrows():
        ax.text(
            idx,
            row["churn_rate_pct"] + 1.0,
            f"{row['churn_rate_pct']:.1f}%\n(n={row['total_customers']:,})",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_title("Churn Rate by Tenure Group (Training Split)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Tenure Cohort")
    ax.set_ylabel("Churn Rate (%)")
    ax.set_ylim(0, min(100.0, tenure_df["churn_rate_pct"].max() * 1.25 + 5.0))
    _save_figure(fig, out_dir / "churn_by_tenure_group.png")

    # 4. Churn by payment method
    fig, ax = plt.subplots(figsize=(9, 4.8))
    pay_df = pd.DataFrame(churn_by_payment_method).sort_values("churn_rate_pct", ascending=False).reset_index(drop=True)
    sns.barplot(data=pay_df, x="PaymentMethod", y="churn_rate_pct", hue="PaymentMethod", palette="rocket", legend=False, ax=ax)
    for idx, row in pay_df.iterrows():
        ax.text(
            idx,
            row["churn_rate_pct"] + 1.0,
            f"{row['churn_rate_pct']:.1f}%\n(n={row['total_customers']:,})",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_title("Churn Rate by Payment Method (Training Split)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Payment Method")
    ax.set_ylabel("Churn Rate (%)")
    ax.tick_params(axis="x", rotation=15)
    ax.set_ylim(0, min(100.0, pay_df["churn_rate_pct"].max() * 1.25 + 5.0))
    _save_figure(fig, out_dir / "churn_by_payment_method.png")

    # 5. MonthlyCharges and Tenure distributions by Churn
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    sns.histplot(
        data=eda_df,
        x="MonthlyCharges",
        hue="churn_label",
        bins=30,
        kde=True,
        stat="density",
        common_norm=False,
        palette={"No (Retained)": "#2E86AB", "Yes (Churned)": "#D95F02"},
        ax=axes[0],
    )
    axes[0].set_title("Monthly Charges by Churn (Training Split)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Monthly Charges (USD)")
    axes[0].set_ylabel("Density")

    sns.histplot(
        data=eda_df,
        x="tenure",
        hue="churn_label",
        bins=30,
        kde=True,
        stat="density",
        common_norm=False,
        palette={"No (Retained)": "#2E86AB", "Yes (Churned)": "#D95F02"},
        ax=axes[1],
    )
    axes[1].set_title("Tenure Distribution by Churn (Training Split)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Tenure (Months)")
    axes[1].set_ylabel("Density")
    _save_figure(fig, out_dir / "monthly_charges_distribution.png")

    # 6. Numeric correlation heatmap
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Numeric Feature Correlations (Training Split)", fontsize=13, fontweight="bold")
    _save_figure(fig, out_dir / "numeric_correlation.png")

    # 7. Important categorical feature distributions
    panel_cols = ["InternetService", "OnlineSecurity", "TechSupport", "PaperlessBilling"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    for ax, col in zip(axes.flat, panel_cols):
        if col in eda_df.columns:
            sns.countplot(
                data=eda_df,
                x=col,
                hue="churn_label",
                palette={"No (Retained)": "#2E86AB", "Yes (Churned)": "#D95F02"},
                ax=ax,
            )
            ax.set_title(f"Churn Breakdown by {col}", fontsize=11, fontweight="bold")
            ax.set_xlabel(col)
            ax.set_ylabel("Customer Count")
            ax.tick_params(axis="x", rotation=15)
            ax.legend(title="Churn")
    fig.suptitle("Key Categorical Distributions by Churn (Training Split)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_figure(fig, out_dir / "categorical_distributions.png")

    eda_summary: dict[str, Any] = {
        "analysis_type": "Descriptive EDA (distinct from model-based feature importance)",
        "eda_scope": eda_scope,
        "row_count": dataset_overview["row_count"],
        "column_count": dataset_overview["column_count"],
        "dtypes": dataset_overview["dtypes"],
        "missing_counts_cleaned": dataset_overview["missing_counts"],
        "dataset_provenance": dataset_provenance,
        "target_distribution": dataset_overview["target_distribution"],
        "numeric_summary": dataset_overview["numeric_summary"],
        "numeric_correlations": numeric_correlations,
        "churn_by_contract": churn_by_contract,
        "churn_by_tenure_group": churn_by_tenure_group,
        "churn_by_payment_method": churn_by_payment_method,
        "categorical_distributions": categorical_distributions,
        "generated_plots": [
            "churn_distribution.png",
            "churn_by_contract.png",
            "churn_by_tenure_group.png",
            "churn_by_payment_method.png",
            "monthly_charges_distribution.png",
            "numeric_correlation.png",
            "categorical_distributions.png",
        ],
    }

    summary_path = out_dir / "eda_summary.json"
    summary_path.write_text(json.dumps(eda_summary, indent=2), encoding="utf-8")
    logger.info("Saved EDA summary and %d plots to %s.", len(eda_summary["generated_plots"]), out_dir)
    return eda_summary
