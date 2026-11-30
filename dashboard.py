"""Interactive Streamlit dashboard for customer segmentation and profiling."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from customer_intelligence import (
    AGE,
    INCOME,
    REQUIRED_COLUMNS,
    SPENDING,
    build_segments,
    fit_spending_models,
)


st.set_page_config(
    page_title="Customer Intelligence | Growth Lab",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1440px;}
      [data-testid="stMetric"] {background:#f5f7fb !important; border:1px solid #d9e0eb;
        padding:16px 18px; border-radius:14px;}
      [data-testid="stMetric"] *,
      [data-testid="stMetricLabel"],
      [data-testid="stMetricValue"],
      [data-testid="stMetricDelta"] {color:#17243a !important; opacity:1 !important;}
      h1, h2, h3 {letter-spacing:-0.03em;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def read_customers(raw: bytes, source_name: str) -> pd.DataFrame:
    del source_name  # Included in cache key so different sources don't share stale results.
    frame = pd.read_csv(BytesIO(raw))
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    for column in (AGE, INCOME, SPENDING):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=[AGE, INCOME, SPENDING]).reset_index(drop=True)
    if len(frame) < 10:
        raise ValueError("Please provide at least 10 usable rows for analysis.")
    return frame


@st.cache_data(show_spinner="Analyzing customer data…")
def analyze_customers(
    data: pd.DataFrame, cluster_count: int, threshold: int
) -> tuple[pd.DataFrame, pd.DataFrame, int, float, float, dict, str, pd.DataFrame, pd.DataFrame]:
    segmented, profile, selected_k, silhouette, db_index = build_segments(data, cluster_count)
    metrics, classification, predictions, comparison = fit_spending_models(segmented, threshold)
    return segmented, profile, selected_k, silhouette, db_index, metrics, classification, predictions, comparison


def main() -> None:
    st.title("Customer Intelligence")
    st.caption("Find customer groups, understand their value, and explore data-led growth actions.")

    with st.sidebar:
        st.header("Analysis settings")
        upload = st.file_uploader("Customer CSV", type=["csv"])
        default_file = Path(__file__).resolve().with_name("Mall_Customers.csv")
        if upload is None:
            if not default_file.is_file():
                st.error("Upload a customer CSV to get started.")
                st.stop()
            raw = default_file.read_bytes()
            source = default_file.name
            st.caption(f"Using bundled sample: {source}")
        else:
            raw = upload.getvalue()
            source = upload.name
        threshold = st.slider("Low-spending threshold", 1, 100, 40)

    try:
        data = read_customers(raw, source)
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    max_clusters = min(10, len(data) - 1)
    cluster_count = st.sidebar.slider("Number of segments", 2, max_clusters, min(6, max_clusters))
    (
        segmented,
        profile,
        selected_k,
        silhouette,
        db_index,
        metrics,
        classification,
        predictions,
        comparison,
    ) = analyze_customers(data, cluster_count, threshold)

    high_spend = int((segmented[SPENDING] >= segmented[SPENDING].median()).sum())
    st.caption(f"Source: {source} · {len(segmented):,} usable customers · {selected_k} segments")
    cards = st.columns(4)
    cards[0].metric("Customers", f"{len(segmented):,}")
    cards[1].metric("Segments", selected_k)
    cards[2].metric("Silhouette", f"{silhouette:.3f}", help="Higher can indicate more separated clusters; inspect usefulness as well.")
    cards[3].metric("Above-median spend", f"{high_spend / len(segmented):.0%}")

    tab_overview, tab_segments, tab_explorer, tab_models, tab_data = st.tabs(
        ["Overview", "Segment strategy", "Customer explorer", "Model lab", "Data & downloads"]
    )

    with tab_overview:
        left, right = st.columns(2)
        fig = px.scatter(
            segmented, x=INCOME, y=SPENDING, color=segmented["Segment"].astype(str),
            size=AGE, hover_data=[AGE], labels={"color": "Segment"},
            title="Income and spending map", color_discrete_sequence=px.colors.qualitative.Set2,
        )
        left.plotly_chart(fig, width="stretch")
        count_data = profile.reset_index()
        fig = px.bar(
            count_data, x="Segment", y="Customer_Count", color="Persona",
            title="Customer mix by segment", text_auto=True,
        )
        right.plotly_chart(fig, width="stretch")
        st.info(
            f"Clustering quality: silhouette {silhouette:.3f}; Davies–Bouldin {db_index:.3f}. "
            "Use these as diagnostics, then confirm segments are stable and actionable with real customer data."
        )

    with tab_segments:
        st.subheader("Segment profiles and suggested actions")
        st.dataframe(profile, width="stretch")
        fig = px.scatter(
            profile.reset_index(), x="Average_Annual_Income", y="Average_Spending_Score",
            size="Customer_Count", color="Persona", text="Segment",
            hover_data=["Average_Age", "Suggested_Action"],
            title="Segment opportunity map", color_discrete_sequence=px.colors.qualitative.Set2,
        )
        st.plotly_chart(fig, width="stretch")
        st.caption("Personas use median income and spending as descriptive cutoffs, not validated customer value tiers.")

    with tab_explorer:
        st.subheader("Explore customers")
        st.caption("Filter the analyzed customer list, inspect matching records, and export a targeted working list.")
        filter_cols = st.columns(3)
        segment_options = ["All segments"] + [str(value) for value in sorted(segmented["Segment"].unique())]
        chosen_segment = filter_cols[0].selectbox("Segment", segment_options)
        min_age = int(data[AGE].min())
        max_age = int(data[AGE].max())
        age_filter = filter_cols[1].slider("Age range", min_age, max_age, (min_age, max_age))
        gender_filter = "All"
        if "Gender" in segmented.columns:
            gender_options = ["All"] + sorted(segmented["Gender"].dropna().astype(str).unique())
            gender_filter = filter_cols[2].selectbox("Gender", gender_options)
        else:
            filter_cols[2].info("No Gender column in this dataset.")

        customers_view = segmented.loc[segmented[AGE].between(*age_filter)].copy()
        if chosen_segment != "All segments":
            customers_view = customers_view.loc[
                customers_view["Segment"].astype(str) == chosen_segment
            ]
        if gender_filter != "All":
            customers_view = customers_view.loc[
                customers_view["Gender"].astype(str) == gender_filter
            ]
        st.metric("Matching customers", f"{len(customers_view):,}")
        display_columns = [
            column for column in ["CustomerID", "Gender", AGE, INCOME, SPENDING, "Segment"]
            if column in customers_view.columns
        ]
        st.dataframe(
            customers_view[display_columns].sort_values("Segment"),
            width="stretch",
            hide_index=True,
        )
        st.download_button(
            "Download filtered customer list",
            customers_view.to_csv(index=False).encode("utf-8"),
            "filtered_customers.csv",
            "text/csv",
            disabled=customers_view.empty,
        )

    with tab_models:
        st.subheader("Spending score model comparison")
        st.caption("Features: age, annual income, and gender when present. Spending score is held out as the target.")
        model_col, score_col = st.columns([1.2, 1])
        model_col.dataframe(comparison.style.format({"CV_RMSE": "{:.2f}", "R2": "{:.3f}", "RMSE": "{:.2f}", "MAE": "{:.2f}"}), width="stretch", hide_index=True)
        score_col.metric("Best holdout model", str(metrics["best_model"]))
        score_col.metric("Holdout RMSE", f"{metrics['rmse']:.2f}", help=f"Mean baseline RMSE: {metrics['mean_baseline_rmse']:.2f}")
        fig = px.scatter(predictions, x="Actual", y="Predicted", title="Actual vs predicted spending score")
        fig.add_shape(type="line", x0=0, y0=0, x1=100, y1=100, line=dict(dash="dash", color="gray"))
        st.plotly_chart(fig, width="stretch")
        st.markdown("**Low-spending propensity diagnostic**")
        st.code(classification)
        st.warning("This dataset contains no observed churn events or customer history. Low spending is a rule-derived proxy, not churn.")

    with tab_data:
        st.subheader("Data quality and exports")
        raw_frame = pd.read_csv(BytesIO(raw))
        missing_required = int(raw_frame[list(REQUIRED_COLUMNS)].isna().any(axis=1).sum())
        non_numeric_required = 0
        for column in REQUIRED_COLUMNS:
            numeric_values = pd.to_numeric(raw_frame[column], errors="coerce")
            non_numeric_required += int((raw_frame[column].notna() & numeric_values.isna()).sum())
        duplicate_rows = int(raw_frame.duplicated().sum())
        quality = pd.DataFrame({
            "Check": [
                "Rows received", "Usable rows", "Rows with missing required values",
                "Non-numeric required values", "Duplicate rows",
            ],
            "Result": [len(raw_frame), len(segmented), missing_required, non_numeric_required, duplicate_rows],
        })
        st.dataframe(quality, hide_index=True, width="stretch")
        missing_by_column = raw_frame.isna().sum().rename("Missing values").to_frame()
        st.caption("Missing values by column")
        st.dataframe(missing_by_column, width="stretch")
        st.download_button("Download customer segments CSV", segmented.to_csv(index=False).encode("utf-8"), "customer_segments.csv", "text/csv")
        st.download_button("Download segment profiles CSV", profile.to_csv().encode("utf-8"), "segment_profile.csv", "text/csv")
        st.download_button("Download model comparison CSV", comparison.to_csv(index=False).encode("utf-8"), "model_comparison.csv", "text/csv")

    st.divider()
    st.caption("Sample dataset: 200 rows. Use a larger, privacy-approved customer dataset with transactions and outcomes before making business decisions.")


if __name__ == "__main__":
    main()

