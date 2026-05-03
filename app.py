"""
Streamlit dashboard for the AI Sales & Lead Scoring System.

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from utils import (
    ALL_FEATURE_COLS,
    DEFAULT_DATA_PATH,
    METADATA_PATH,
    PIPELINE_PATH,
    TARGET_COL,
    assign_lead_tier,
    ensure_sample_csv,
    extract_feature_importance,
    load_inference_frame,
    load_pipeline,
    predict_leads,
    train_and_persist,
)

st.set_page_config(page_title="Lead Scoring", layout="wide")
st.title("AI Sales & Lead Scoring")
st.caption("Upload leads, get conversion probability and a 0–100 score. Models: Logistic Regression vs Random Forest.")


@st.cache_resource
def get_pipeline():
    """Load or train the scoring pipeline once per session."""
    ensure_sample_csv()
    if not PIPELINE_PATH.exists():
        with st.spinner("Training models on sample data (first run)..."):
            train_and_persist()
    return load_pipeline()


def load_metadata():
    if METADATA_PATH.exists():
        return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return {}


pipeline = get_pipeline()
meta = load_metadata()

with st.sidebar:
    st.header("Controls")
    tier_filter = st.multiselect(
        "Filter by tier",
        options=["High", "Medium", "Low"],
        default=["High", "Medium", "Low"],
        help="High: score ≥ 70 · Medium: 40–69 · Low: < 40",
    )
    st.divider()
    st.subheader("Retrain on sample data")
    if st.button("Train / refresh model"):
        with st.spinner("Training..."):
            train_and_persist()
            get_pipeline.clear()
        st.success("Model updated.")
        st.rerun()
    st.caption(f"Sample training file: `{DEFAULT_DATA_PATH.name}`")

st.subheader("Upload leads (CSV)")
uploaded = st.file_uploader(
    "CSV must include: " + ", ".join(ALL_FEATURE_COLS),
    type=["csv"],
)

if uploaded is not None:
    raw = pd.read_csv(uploaded)
else:
    st.info("Using built-in sample file for demo. Upload your own CSV to score new leads.")
    ensure_sample_csv()
    raw = pd.read_csv(DEFAULT_DATA_PATH)

has_target = TARGET_COL in raw.columns

try:
    if has_target:
        df_features = raw[ALL_FEATURE_COLS + [TARGET_COL]].copy()
    else:
        load_inference_frame(raw)
        df_features = raw[ALL_FEATURE_COLS].copy()
except ValueError as e:
    st.error(str(e))
    st.stop()

# predict_leads only uses ALL_FEATURE_COLS; extra columns (e.g. Converted) are kept on the output table
scored = predict_leads(df_features, pipeline)

# Sidebar tier filter
mask = scored["Tier"].isin(tier_filter) if tier_filter else pd.Series(True, index=scored.index)
filtered = scored.loc[mask]

st.subheader("Predictions")
st.dataframe(filtered, use_container_width=True, hide_index=True)

c1, c2, c3 = st.columns(3)
with c1:
    st.metric("Rows shown", len(filtered))
with c2:
    st.metric("Mean lead score", f"{filtered['Lead Score (0-100)'].mean():.1f}")
with c3:
    st.metric("High-tier count", int((filtered["Tier"] == "High").sum()))

st.subheader("Lead score distribution")
st.bar_chart(filtered["Lead Score (0-100)"].value_counts().sort_index())

st.subheader("Tier mix")
tier_counts = filtered["Tier"].value_counts().reindex(["High", "Medium", "Low"]).fillna(0).astype(int)
st.bar_chart(tier_counts)

st.subheader("Feature importance (best model on training data)")
try:
    imp = extract_feature_importance(pipeline, top_n=15)
    st.bar_chart(imp.set_index("feature"))
except Exception as ex:  # noqa: BLE001 — show friendly message in UI
    st.warning(f"Could not compute feature importance: {ex}")

if meta.get("metrics"):
    st.subheader("Last training — model comparison")
    st.dataframe(pd.DataFrame(meta["metrics"]), hide_index=True)
    st.caption(f"Selected model: **{meta.get('best_model', 'n/a')}** (highest F1 on holdout).")

if has_target and st.checkbox("Show conversion rate by tier (uploaded data)", value=False):
    tmp = scored.copy()
    rate = tmp.groupby("Tier", observed=False)[TARGET_COL].mean().reindex(["High", "Medium", "Low"])
    st.bar_chart(rate)

st.divider()
st.markdown(
    "**How scoring works:** the model outputs P(converted). "
    "We set **Lead Score = round(P × 100)** so it stays in 0–100 and matches intuition."
)
