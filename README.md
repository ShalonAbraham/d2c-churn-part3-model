# D2C Churn Intelligence — Part 3: Churn Prediction Model

Binary classification model predicting whether a customer will churn in the next 60 days (no purchase between 2025-10-01 and 2025-11-29).

**Final model:** Logistic Regression  
**Test ROC-AUC:** 0.8907 | **PR-AUC:** 0.8815 | **F1 (threshold=0.40):** 0.8412  
**Snapshot date:** 2025-09-30 | **Customers:** 2,400

---

## Repository Structure

```
d2c-churn-part3-model/
├── churn_model.ipynb       # Full modeling workflow: features, train, eval, threshold, interpretability
├── model.pkl               # Saved model payload (LR + GB + encoders + threshold)
├── metrics.json            # Key metrics from test set evaluation
├── error_analysis.md       # FP/FN analysis with 10 specific customer examples
├── model_card.md           # Structured model card for business and ethics review
├── charts/                 # 7 saved charts from the notebook
├── data/                   # Place dataset CSV files here (see below)
├── requirements.txt
└── README.md
```

---

## Data Setup

Download the dataset from the Google Drive link in the project brief. Place all CSV files in `data/`:

```
data/
├── rfm_modeling_snapshot.csv    # Primary modeling table (pre-built, no leakage)
├── intervention_history.csv     # Campaign signals
├── orders.csv                   # Used only for leakage verification
├── customers.csv
├── churn_labels.csv
└── ...
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Running the Notebook

```bash
jupyter notebook churn_model.ipynb
```

Run all cells top to bottom. The notebook will:
1. Load and verify data
2. Perform leakage check
3. Prepare features (27 total: 20 numeric + 7 categorical)
4. Train Logistic Regression (baseline) and Gradient Boosting (comparison)
5. Evaluate both models on the test set
6. Select threshold = 0.40 with business justification
7. Show feature importance / LR coefficients
8. Save `model.pkl` and `metrics.json`

---

## Loading the Saved Model

```python
import pickle
import pandas as pd

with open('model.pkl', 'rb') as f:
    payload = pickle.load(f)

model        = payload['model']           # Logistic Regression (final)
feat_cols    = payload['feature_cols']    # List of 27 feature names
cat_cols     = payload['cat_cols']        # Categorical columns
le_dict      = payload['label_encoders']  # LabelEncoders per categorical column
threshold    = payload['threshold']       # 0.40

# To score new data (df must have the same columns as rfm_modeling_snapshot + intervention_history):
for col in cat_cols:
    df[col] = df[col].fillna('None')
    df[col] = le_dict[col].transform(df[col])

proba = model.predict_proba(df[feat_cols])[:, 1]
pred  = (proba >= threshold).astype(int)
```

---

## Test Set Performance

| Metric | Logistic Regression | Gradient Boosting |
|---|---|---|
| ROC-AUC | **0.8907** | 0.8665 |
| PR-AUC | **0.8815** | 0.8366 |
| F1 @ 0.40 | **0.8412** | 0.8102 |
| Recall @ 0.40 | **89.9%** | 85.1% |
| Precision @ 0.40 | 79.1% | 77.3% |

**Threshold choice (0.40):** Recall is prioritised over precision because a missed churner (false negative) costs ~36x more in lost revenue than a false alarm (false positive). At threshold 0.40 the model catches 151 of 168 true churners in the 336-customer test set.

---

## Key Findings

**Top predictors (Gradient Boosting):**
- `recency_days` (50.7% importance) — days since last order is the dominant signal
- `monetary_180d` (10.5%) — total spend in the 180-day window
- `days_since_signup` (4.9%) — newer customers churn at higher rates

**Top predictors (Logistic Regression, by |coefficient|):**
- `return_rate_180d` — returns strongly predict churn
- `negative_ticket_rate_90d` — complaints with negative sentiment co-move with exit
- `campaign_clicks_30d` — higher click engagement = lower churn (protective)

**Notable errors (see error_analysis.md):**
- Worst FN: CUST02072 — 7 orders, ₹4,340 spend, 35-day recency — predicted stay, churned silently
- Worst FP: CUST01246 — 262-day dormant, ₹0 spend — predicted churn, returned anyway

---

## Output Files

- `model.pkl` — pickled dict containing trained LR model, GB model, encoders, feature list, threshold
- `metrics.json` — all key metrics in JSON format
- `error_analysis.md` — 5 FP + 5 FN cases with detailed interpretation
- `model_card.md` — intended use, limitations, ethical risks, monitoring plan
- `charts/` — ROC curves, PR curves, threshold analysis, confusion matrix, feature importance, probability distribution
