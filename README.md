# AI Sales & Lead Scoring System

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](https://streamlit.io/)

Machine learning pipeline that predicts **conversion probability** for sales leads, maps it to a **0–100 lead score**, and serves a **Streamlit** dashboard for uploads, charts, and tier filtering (High / Medium / Low).

**Repository:** [github.com/Dheeraj0053/AI_Sales-Lead_Scoring](https://github.com/Dheeraj0053/AI_Sales-Lead_Scoring)

---

## What this project does

| Capability | Description |
|------------|-------------|
| **Training** | Compares **Logistic Regression** vs **Random Forest** on a holdout set; keeps the best model (by **F1 score**). |
| **Preprocessing** | Handles missing values, one-hot encodes categories, scales numeric features. |
| **Scoring** | `Lead Score ≈ round(P(converted) × 100)` in the range 0–100. |
| **Dashboard** | Upload a CSV, view predictions, distributions, and feature importance. |

---

## Problem

Sales teams need a consistent way to **prioritize leads**. The system learns from historical leads labeled **converted / not converted**, then scores new leads so reps can focus on high-propensity opportunities.

---

## Approach

1. **Data** — Uses a **synthetic** dataset in `data/sample_leads.csv` (auto-created on first run if missing). Features: `Lead Source`, `Industry`, `Number of Interactions`, `Time to First Response`, `Engagement Score`; target: `Converted` (0/1). You can replace this with your own CRM export if column names match.

2. **Preprocessing** (`utils.py`) — Median imputation for numerics; constant `"Unknown"` for missing categories; **OneHotEncoder** + **StandardScaler** inside a sklearn `ColumnTransformer`.

3. **Models** — Both models use `class_weight="balanced"` to help with imbalance. Metrics on the test set: **accuracy, precision, recall, F1**. The winning **Pipeline** (preprocess + classifier) is saved to `models/best_lead_scorer.joblib`; metadata (metrics, model name) goes to `models/model_metadata.json`.

4. **Lead tiers** — **High** (score ≥ 70), **Medium** (40–69), **Low** (&lt; 40). Adjustable in `assign_lead_tier()` in `utils.py`.

---

## Project layout

```
data/
  sample_leads.csv          # Generated on first run if absent (training sample)
  upload_example.csv        # Small CSV you can upload in the app
lead_scoring_sample_upload.csv   # Same idea, at repo root for easy access
models/
  best_lead_scorer.joblib   # Created after training
  model_metadata.json
app.py                      # Streamlit dashboard
utils.py                    # Data, training, scoring helpers
requirements.txt
README.md
```

---

## Quick start

### 1. Clone the repository

```bash
git clone https://github.com/Dheeraj0053/AI_Sales-Lead_Scoring.git
cd AI_Sales-Lead_Scoring
```

### 2. Virtual environment and dependencies

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Run the app

```bash
streamlit run app.py
```

Open the URL shown in the terminal (typically **http://localhost:8501**).

On first launch, the app creates sample data if needed, **trains** both models, saves the best pipeline, then loads it for scoring.

---

## CSV format

**Scoring only** — Include:

- `Lead Source`, `Industry`, `Number of Interactions`, `Time to First Response`, `Engagement Score`

**Training / evaluation** — Also include `Converted` (0 or 1).

Example files: `data/upload_example.csv` or `lead_scoring_sample_upload.csv`.

---

## Retraining

In the app sidebar, use **Train / refresh model**, or from Python:

```python
from utils import train_and_persist
train_and_persist()
```

---

## Tech stack

- Python, **Pandas**, **NumPy**
- **scikit-learn** (pipelines, metrics, models)
- **Streamlit** (dashboard)
- **joblib** (model persistence)

**Python 3.10+** recommended.

---

## Pushing your local copy to GitHub

If you developed locally and want to connect this folder to the remote:

```bash
cd AI_Sales-Lead_Scoring
git init
git add .
git commit -m "Initial commit: AI Sales & Lead Scoring system"
git branch -M main
git remote add origin https://github.com/Dheeraj0053/AI_Sales-Lead_Scoring.git
git push -u origin main
```

If the remote already has a commit (e.g. README from GitHub), use `git pull origin main --rebase` before pushing, or follow GitHub’s instructions to merge.

---

## Ideas for extension

- Train on real CRM exports and tune hyperparameters.
- Add probability calibration if stakeholders rely on exact percentages.
- Add tests for the preprocessing schema and API-style scoring endpoint.

---

## Screenshots
<img width="1920" height="1080" alt="Screenshot (205)" src="https://github.com/user-attachments/assets/6a3f365c-0c09-4163-a2bb-67434b5f11df" />
<img width="1920" height="1080" alt="Screenshot (206)" src="https://github.com/user-attachments/assets/1db98100-1658-400e-aae5-29516c3c368b" />
<img width="1920" height="1080" alt="Screenshot (207)" src="https://github.com/user-attachments/assets/99c2fa02-c556-4134-81a1-3dce51fbcd60" />
<img width="1920" height="1080" alt="Screenshot (208)" src="https://github.com/user-attachments/assets/5d7e60d2-f0cb-483c-953e-26f6e903fe56" />


