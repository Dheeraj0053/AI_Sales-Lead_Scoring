"""
Utility functions for the AI Sales & Lead Scoring System.

Handles:
- Synthetic data generation (when no CSV is available)
- Preprocessing (missing values, encoding, scaling)
- Model training and comparison (Logistic Regression vs Random Forest)
- Converting model probabilities into 0–100 lead scores
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Column configuration (must match your CSV / synthetic data)
# ---------------------------------------------------------------------------
TARGET_COL = "Converted"
CATEGORICAL_FEATURES = ["Lead Source", "Industry"]
NUMERIC_FEATURES = [
    "Number of Interactions",
    "Time to First Response",
    "Engagement Score",
]
ALL_FEATURE_COLS = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Paths for saved artifacts (relative to project root)
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_DATA_PATH = DATA_DIR / "sample_leads.csv"
PIPELINE_PATH = MODELS_DIR / "best_lead_scorer.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"


def generate_synthetic_leads(n_samples: int = 1200, random_state: int = 42) -> pd.DataFrame:
    """
    Create a realistic synthetic dataset for demos and tests.

    Conversion probability is influenced by:
    - Higher interactions and engagement → more likely to convert
    - Faster first response → more likely to convert
    - Some lead sources / industries have higher baseline conversion
    """
    rng = np.random.default_rng(random_state)

    lead_sources = ["Website", "Referral", "Paid Ads", "Event", "Cold Outreach", "Partner"]
    industries = ["SaaS", "Retail", "Healthcare", "Finance", "Manufacturing", "Education"]

    lead_source = rng.choice(lead_sources, size=n_samples)
    industry = rng.choice(industries, size=n_samples)

    # Numeric features with mild correlation structure
    interactions = rng.integers(0, 25, size=n_samples)
    time_to_first = rng.gamma(shape=2.0, scale=8.0, size=n_samples).clip(0.5, 120)
    engagement = rng.uniform(0, 100, size=n_samples)

    # Latent "propensity" used only to label Converted (not given to the model as a direct feature)
    source_boost = np.zeros(n_samples)
    for i, src in enumerate(lead_source):
        source_boost[i] = {"Referral": 1.2, "Partner": 1.0, "Website": 0.6}.get(src, 0.0)

    industry_boost = np.zeros(n_samples)
    for i, ind in enumerate(industry):
        industry_boost[i] = {"SaaS": 0.8, "Finance": 0.5, "Healthcare": 0.4}.get(ind, 0.0)

    z = (
        0.12 * interactions
        + 0.02 * engagement
        - 0.03 * time_to_first
        + source_boost
        + industry_boost
        + rng.normal(0, 1.0, size=n_samples)
    )
    prob = 1 / (1 + np.exp(-z))
    converted = (rng.random(n_samples) < prob).astype(int)

    df = pd.DataFrame(
        {
            "Lead Source": lead_source,
            "Industry": industry,
            "Number of Interactions": interactions,
            "Time to First Response": np.round(time_to_first, 2),
            "Engagement Score": np.round(engagement, 2),
            TARGET_COL: converted,
        }
    )
    return df


def ensure_sample_csv(path: Path | None = None, n_rows: int = 1200) -> Path:
    """Write sample_leads.csv if missing or if columns no longer match the pipeline schema."""
    path = path or DEFAULT_DATA_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    required = set(ALL_FEATURE_COLS + [TARGET_COL])
    if path.exists():
        try:
            cols = set(pd.read_csv(path, nrows=0).columns)
            if not required <= cols:
                path.unlink()
        except (OSError, ValueError, pd.errors.EmptyDataError):
            path.unlink(missing_ok=True)
    if not path.exists():
        df = generate_synthetic_leads(n_samples=n_rows)
        df.to_csv(path, index=False)
    return path


def build_preprocessor() -> ColumnTransformer:
    """
    Build preprocessing for mixed categorical + numeric data.

    - Missing categoricals → filled with "Unknown" then one-hot encoded
    - Missing numerics → median imputation then standardized
    """
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
            ("num", numeric_pipeline, NUMERIC_FEATURES),
        ]
    )


def train_and_compare(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Train Logistic Regression and Random Forest, compare metrics, pick the best by F1.

    Returns a dict with fitted pipelines, metric table, and winner name.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    preprocess = build_preprocessor()

    models: dict[str, Any] = {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", preprocess),
                (
                    "classifier",
                    LogisticRegression(max_iter=2000, class_weight="balanced", random_state=random_state),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=12,
                        min_samples_leaf=2,
                        class_weight="balanced",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    metrics_rows = []
    fitted: dict[str, Pipeline] = {}

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        # Probability of the positive class (converted = 1)
        if hasattr(pipe, "predict_proba"):
            y_proba = pipe.predict_proba(X_test)[:, 1]
        else:
            y_proba = pipe.decision_function(X_test)

        metrics_rows.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred, zero_division=0),
                "Recall": recall_score(y_test, y_pred, zero_division=0),
                "F1": f1_score(y_test, y_pred, zero_division=0),
            }
        )
        fitted[name] = pipe

    metrics_df = pd.DataFrame(metrics_rows).set_index("Model")

    # Select best model by F1 (good default when classes are imbalanced)
    best_name = metrics_df["F1"].idxmax()
    best_pipeline = fitted[best_name]

    return {
        "metrics": metrics_df,
        "best_name": best_name,
        "best_pipeline": best_pipeline,
        "fitted_all": fitted,
        "X_test": X_test,
        "y_test": y_test,
    }


def probability_to_lead_score(probability: float | np.ndarray) -> float | np.ndarray:
    """
    Map predicted P(converted) to an integer score from 0–100.

    Logic:
    - The model outputs a probability between 0 and 1 for the positive class.
    - We scale linearly: score = round(probability * 100).
      So 0.0 → 0, 0.5 → 50, 1.0 → 100.
    - This keeps the score interpretable: "out of 100, how hot is this lead?"
    """
    p = np.asarray(probability, dtype=float)
    scores = np.clip(np.round(p * 100), 0, 100)
    if scores.ndim == 0:
        return float(scores)
    return scores


def assign_lead_tier(score: float | np.ndarray) -> str | np.ndarray:
    """
    Bucket scores for dashboard filtering.

    High:   score >= 70  — prioritize sales outreach
    Medium: 40 <= score < 70 — nurture / follow up
    Low:    score < 40 — deprioritize or long-term nurture
    """
    s = np.asarray(score, dtype=float)
    out = np.full(s.shape, "Low", dtype=object)
    out[s >= 70] = "High"
    out[(s >= 40) & (s < 70)] = "Medium"
    if out.ndim == 0:
        return str(out.item())
    return out


def extract_feature_importance(pipeline: Pipeline, top_n: int = 15) -> pd.DataFrame:
    """
    Feature importance for tree models (Random Forest).
    For Logistic Regression, uses absolute coefficients (less directly comparable).
    """
    clf = pipeline.named_steps["classifier"]
    prep = pipeline.named_steps["preprocessor"]
    names = prep.get_feature_names_out()

    if hasattr(clf, "feature_importances_"):
        values = clf.feature_importances_
        label = "importance"
    else:
        values = np.abs(clf.coef_[0])
        label = "abs_coefficient"

    df = pd.DataFrame({"feature": names, label: values}).sort_values(label, ascending=False)
    return df.head(top_n)


def predict_leads(df: pd.DataFrame, pipeline: Pipeline) -> pd.DataFrame:
    """Return a copy of df with conversion probability, lead score, and tier."""
    X = df[ALL_FEATURE_COLS].copy()
    proba = pipeline.predict_proba(X)[:, 1]
    scores = probability_to_lead_score(proba)
    tiers = assign_lead_tier(scores)

    out = df.copy()
    out["Conversion Probability"] = np.round(proba, 4)
    out["Lead Score (0-100)"] = scores.astype(int)
    out["Tier"] = tiers
    return out


def save_artifacts(pipeline: Pipeline, best_name: str, metrics: pd.DataFrame) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, PIPELINE_PATH)
    meta = {
        "best_model": best_name,
        "metrics": metrics.reset_index().to_dict(orient="records"),
    }
    METADATA_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_pipeline() -> Pipeline:
    if not PIPELINE_PATH.exists():
        raise FileNotFoundError(
            f"No saved model at {PIPELINE_PATH}. Train first or run the Streamlit app once."
        )
    return joblib.load(PIPELINE_PATH)


def load_training_frame(path: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Load CSV with features + target for training. Returns (full_df, X, y)."""
    path = path or DEFAULT_DATA_PATH
    ensure_sample_csv(path)
    df = pd.read_csv(path)
    missing = set(ALL_FEATURE_COLS + [TARGET_COL]) - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")
    X = df[ALL_FEATURE_COLS]
    y = df[TARGET_COL]
    return df, X, y


def load_inference_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Validate uploaded leads have all feature columns (target optional)."""
    missing = set(ALL_FEATURE_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing required feature columns: {sorted(missing)}")
    return df[ALL_FEATURE_COLS].copy()


def train_and_persist(path: Path | None = None) -> dict[str, Any]:
    """End-to-end: load data, train, compare, save best pipeline + metadata."""
    _, X, y = load_training_frame(path)
    result = train_and_compare(X, y)
    save_artifacts(result["best_pipeline"], result["best_name"], result["metrics"])
    return result
