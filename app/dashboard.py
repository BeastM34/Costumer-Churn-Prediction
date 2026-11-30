"""Streamlit Customer Churn Prediction Dashboard.

Consumes the FastAPI inference service over HTTP and displays held-out evaluation
reports without loading any serialized model artifacts locally.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Ensure project root is importable when launched via `streamlit run app/dashboard.py`.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.client import (  # noqa: E402
    CONTRACT_OPTIONS,
    GENDER_OPTIONS,
    INTERNET_ADDON_OPTIONS,
    INTERNET_SERVICE_OPTIONS,
    MULTIPLE_LINES_OPTIONS,
    PAYMENT_METHOD_OPTIONS,
    YES_NO_OPTIONS,
    ApiPredictionResult,
    build_customer_payload,
    check_api_health,
    describe_threshold_decision,
    load_performance_reports,
    request_prediction,
    resolve_api_base_url,
)


def _get_default_api_url() -> str:
    """Resolve API base URL from Streamlit secrets (if configured), env var, or localhost default."""
    secret_url: str | None = None
    try:
        raw_secret = st.secrets.get("api_base_url")
        if isinstance(raw_secret, str) and raw_secret.strip():
            secret_url = raw_secret.strip()
    except Exception:
        secret_url = None
    return resolve_api_base_url(secret_url)


def _render_sidebar(default_api_url: str) -> str:
    """Render API connection settings and live GET /health readiness status."""
    st.sidebar.header("FastAPI Service")
    api_url_input = st.sidebar.text_input(
        "API Base URL",
        value=default_api_url,
        help="Base URL of the running FastAPI inference server (default: http://127.0.0.1:8000).",
    )
    st.sidebar.button("Refresh API Status", width="stretch")

    health = check_api_health(api_url_input)
    if health.is_ready:
        st.sidebar.success("API Status: Healthy & Model Ready")
        st.sidebar.markdown(f"**Model:** `{health.model_name}`")
        if health.decision_threshold is not None:
            st.sidebar.markdown(f"**Threshold:** `{health.decision_threshold:.2f}`")
        if health.trained_at_utc:
            st.sidebar.caption(f"Trained (UTC): {health.trained_at_utc}")
    elif health.is_reachable:
        st.sidebar.warning(f"API Reachable, Model Not Ready ({health.status})")
        if health.error_message:
            st.sidebar.caption(health.error_message)
    else:
        st.sidebar.error("API Unavailable")
        if health.error_message:
            st.sidebar.caption(health.error_message)

    st.sidebar.divider()
    st.sidebar.caption(
        "Start FastAPI separately:\n"
        "`python -m uvicorn churn_pipeline.api.main:app --reload`"
    )
    return api_url_input


def _render_prediction_result(result: ApiPredictionResult) -> None:
    """Render structured prediction metrics or a user-friendly API error."""
    st.subheader("Prediction Results")
    if not result.success:
        st.error(result.error_message or "Prediction request failed.")
        return

    assert result.churn_probability is not None
    assert result.churn_prediction is not None
    assert result.decision_threshold is not None
    assert result.model_name is not None

    prob_pct = result.churn_probability * 100.0
    thresh_pct = result.decision_threshold * 100.0
    label_text = result.churn_label or ("Yes" if result.churn_prediction == 1 else "No")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted Churn", label_text)
    c2.metric("Churn Probability", f"{prob_pct:.2f}%")
    c3.metric("Decision Threshold", f"{result.decision_threshold:.2f} ({thresh_pct:.0f}%)")
    c4.metric("Model Name", result.model_name)

    st.progress(
        min(max(result.churn_probability, 0.0), 1.0),
        text=f"Estimated Churn Probability: {prob_pct:.2f}%",
    )
    st.info(
        describe_threshold_decision(
            churn_probability=result.churn_probability,
            decision_threshold=result.decision_threshold,
            churn_prediction=result.churn_prediction,
        )
    )


def _render_performance_overview() -> None:
    """Render held-out test metrics and model comparison from existing artifact reports."""
    st.subheader("Model Performance Overview (Held-Out Test Results)")
    st.caption(
        "Metrics below are **held-out test results** evaluated once on 1,409 untouched test "
        "records—not live production performance."
    )

    reports = load_performance_reports(_PROJECT_ROOT)
    for warning in reports.warnings:
        st.warning(warning)

    metrics = reports.final_test_metrics
    metadata = reports.model_metadata
    if metrics is not None:
        selected_name = metrics.get("model_name") or (metadata.get("model_name") if metadata else "N/A")
        threshold = metrics.get("threshold")
        test_n = metrics.get("test_row_count")
        st.markdown(
            f"**Selected Model:** `{selected_name}` | "
            f"**Decision Threshold:** `{threshold}` | "
            f"**Holdout Test Samples:** `{test_n}`"
        )

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
        m2.metric("PR-AUC", f"{metrics['pr_auc']:.4f}")
        m3.metric("Precision", f"{metrics['precision']:.4f}")
        m4.metric("Recall", f"{metrics['recall']:.4f}")
        m5.metric("F1-Score", f"{metrics['f1']:.4f}")
        m6.metric("Accuracy", f"{metrics['accuracy']:.4f}")

        cm = metrics.get("confusion_matrix")
        if isinstance(cm, list) and len(cm) == 2:
            cm_df = pd.DataFrame(
                cm,
                index=["Actual: No (0)", "Actual: Yes (1)"],
                columns=["Predicted: No (0)", "Predicted: Yes (1)"],
            )
            with st.expander("Held-Out Test Confusion Matrix", expanded=False):
                st.dataframe(cm_df, width="stretch")

    comparison_df = reports.model_comparison_df
    if comparison_df is not None and not comparison_df.empty:
        selected_model = metadata.get("model_name") if metadata else None
        display_cols = [
            col
            for col in (
                "model_name",
                "cv_roc_auc_mean",
                "cv_pr_auc_mean",
                "selected_threshold",
                "oof_precision",
                "oof_recall",
                "oof_f1",
                "oof_f2",
            )
            if col in comparison_df.columns
        ]
        table_df = comparison_df[display_cols].copy()
        if selected_model and "model_name" in table_df.columns:
            table_df.insert(
                1,
                "selected",
                table_df["model_name"].map(lambda name: "Selected" if name == selected_model else ""),
            )
        st.markdown("**Cross-Validation & Training OOF Model Comparison**")
        st.dataframe(table_df, width="stretch", hide_index=True)


def _render_interpretation_guide(threshold_value: float | None) -> None:
    """Render concise plain-language guidance on interpreting churn predictions."""
    threshold_display = f"{threshold_value:.2f}" if threshold_value is not None else "0.33"
    st.subheader("How to Interpret Predictions")
    st.markdown(
        f"""
- **What churn prediction means:** Identifies subscription customers who share characteristics associated with canceling service in historical billing cycles.
- **What churn probability represents:** A model-estimated score between `0%` and `100%` reflecting how strongly the subscription profile resembles historical churners in the IBM Telco dataset.
- **How the `{threshold_display}` decision threshold works:** Rather than using a default `0.50` cutoff, the threshold was tuned on training out-of-fold predictions to maximize F1-score. When `churn_probability >= {threshold_display}`, the API classifies the customer as **Yes**; otherwise **No**.
- **Probability is not certainty:** Even a high churn probability does not guarantee a customer will cancel, and a **No** prediction does not guarantee retention.
- **Association, not causation:** Predictions reflect statistical patterns learned from historical Telco records and do not establish causal effects.
        """.strip()
    )


def main() -> None:
    """Render the Streamlit Customer Churn Prediction Dashboard."""
    st.set_page_config(
        page_title="Customer Churn Prediction Dashboard",
        layout="wide",
    )

    st.title("Customer Churn Prediction Dashboard")
    st.markdown(
        "Interactive frontend for entering telecom customer subscription details, submitting "
        "prediction requests to the **FastAPI** inference service, and reviewing held-out model "
        "evaluation benchmarks."
    )

    default_url = _get_default_api_url()
    api_url = _render_sidebar(default_url)

    st.divider()
    st.subheader("Customer Subscription Input")

    with st.form("churn_prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Demographics & Tenure**")
            gender = st.selectbox("Gender", options=GENDER_OPTIONS, index=0)
            senior_choice = st.selectbox("Senior Citizen", options=("No (0)", "Yes (1)"), index=0)
            senior_citizen = 1 if senior_choice.startswith("Yes") else 0
            partner = st.selectbox("Partner", options=YES_NO_OPTIONS, index=0)
            dependents = st.selectbox("Dependents", options=YES_NO_OPTIONS, index=0)
            tenure = st.slider(
                "Tenure (Months)",
                min_value=0,
                max_value=72,
                value=3,
                help="Observed Telco dataset domain: 0 to 72 months.",
            )

        with col2:
            st.markdown("**Subscribed Services**")
            phone_service = st.selectbox("Phone Service", options=YES_NO_OPTIONS, index=1)
            multiple_lines = st.selectbox("Multiple Lines", options=MULTIPLE_LINES_OPTIONS, index=0)
            internet_service = st.selectbox("Internet Service", options=INTERNET_SERVICE_OPTIONS, index=1)
            online_security = st.selectbox("Online Security", options=INTERNET_ADDON_OPTIONS, index=0)
            online_backup = st.selectbox("Online Backup", options=INTERNET_ADDON_OPTIONS, index=0)
            device_protection = st.selectbox("Device Protection", options=INTERNET_ADDON_OPTIONS, index=0)
            tech_support = st.selectbox("Tech Support", options=INTERNET_ADDON_OPTIONS, index=0)
            streaming_tv = st.selectbox("Streaming TV", options=INTERNET_ADDON_OPTIONS, index=2)
            streaming_movies = st.selectbox("Streaming Movies", options=INTERNET_ADDON_OPTIONS, index=2)

        with col3:
            st.markdown("**Contract & Billing**")
            contract = st.selectbox("Contract", options=CONTRACT_OPTIONS, index=0)
            paperless_billing = st.selectbox("Paperless Billing", options=YES_NO_OPTIONS, index=1)
            payment_method = st.selectbox("Payment Method", options=PAYMENT_METHOD_OPTIONS, index=2)
            monthly_charges = st.number_input(
                "Monthly Charges ($)",
                min_value=0.0,
                max_value=500.0,
                value=89.50,
                step=1.0,
            )
            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=20000.0,
                value=268.50,
                step=5.0,
                help="Cumulative billed amount. When tenure == 0, you may set 0.0 or omit via the checkbox below.",
            )
            omit_total_zero_tenure = st.checkbox(
                "Omit TotalCharges (send null when tenure = 0)",
                value=False,
                help="Matches blank TotalCharges values for zero-tenure customers in the Telco dataset.",
            )

        submitted = st.form_submit_button("Predict Churn", type="primary")

    if submitted:
        if omit_total_zero_tenure and tenure > 0:
            st.error(
                "Input error: TotalCharges can only be omitted (null) when tenure is 0 months. "
                "Uncheck the zero-tenure option or set tenure to 0."
            )
        else:
            payload = build_customer_payload(
                gender=gender,
                senior_citizen=senior_citizen,
                partner=partner,
                dependents=dependents,
                tenure=tenure,
                phone_service=phone_service,
                multiple_lines=multiple_lines,
                internet_service=internet_service,
                online_security=online_security,
                online_backup=online_backup,
                device_protection=device_protection,
                tech_support=tech_support,
                streaming_tv=streaming_tv,
                streaming_movies=streaming_movies,
                contract=contract,
                paperless_billing=paperless_billing,
                payment_method=payment_method,
                monthly_charges=monthly_charges,
                total_charges=total_charges,
                omit_total_charges_for_zero_tenure=omit_total_zero_tenure,
            )
            with st.spinner("Requesting prediction from FastAPI..."):
                prediction_result = request_prediction(base_url=api_url, payload=payload)
            st.session_state["last_prediction_result"] = prediction_result

    if "last_prediction_result" in st.session_state:
        _render_prediction_result(st.session_state["last_prediction_result"])

    st.divider()
    _render_performance_overview()
    st.divider()
    reports_for_threshold = load_performance_reports(_PROJECT_ROOT)
    meta_threshold = (
        reports_for_threshold.model_metadata.get("decision_threshold")
        if reports_for_threshold.model_metadata
        else None
    )
    _render_interpretation_guide(meta_threshold)


if __name__ == "__main__":
    main()
