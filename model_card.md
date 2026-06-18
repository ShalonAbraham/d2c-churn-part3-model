# Model Card — D2C Customer Churn Prediction
## Version 1.0 | Snapshot Date: 2025-09-30 | Prepared for: Product, Marketing, CRM Teams

---

## 1. Intended Use

**What this model does:**  
Given a customer's transaction history, support interactions, and web activity as of a snapshot date, this model produces a probability (0–1) that the customer will make no purchase in the next 60 days. At threshold 0.40, customers scoring above this are flagged as "likely to churn."

**Who should use it:**  
- Retention marketing team: to prioritise which customers receive outreach campaigns
- CRM system: to automatically trigger segment-specific retention flows
- Customer success team: to identify high-value customers at risk before they leave quietly

**What it is NOT for:**  
- Predicting whether a customer has already churned (it predicts future churn, not past)
- Identifying the *reason* for churn (this model scores risk, not root cause)
- Real-time scoring during a session (it uses 30-day and 180-day aggregated features, not real-time clickstreams)
- Automated discounting decisions without human review — especially for Champions and High-Value customers where a discount can reduce margin without improving retention

---

## 2. Data Used

**Source:** `rfm_modeling_snapshot.csv` + `intervention_history.csv`  
**Snapshot date:** 2025-09-30  
**Target window:** 2025-10-01 to 2025-11-29 (60 days)  
**Training observations:** 1,728 customers  
**Validation:** 336 customers  
**Test:** 336 customers  
**Churn base rate:** ~47% (train), ~44% (val), ~50% (test)

**Features used (27 total):**

| Category | Features |
|---|---|
| Recency | `recency_days`, `last_visit_days_ago` |
| Frequency | `frequency_180d`, `category_diversity_180d` |
| Monetary | `monetary_180d`, `avg_discount_pct_180d`, `avg_rating_180d` |
| Returns | `return_rate_180d` |
| Support | `ticket_count_90d`, `negative_ticket_rate_90d`, `avg_resolution_hours_90d` |
| Web/App | `sessions_30d`, `product_views_30d`, `cart_adds_30d`, `wishlist_adds_30d`, `abandoned_carts_30d`, `email_opens_30d`, `campaign_clicks_30d` |
| Profile | `city_tier`, `age_group`, `acquisition_channel`, `loyalty_tier`, `preferred_category`, `marketing_consent`, `days_since_signup` |
| Campaign | `last_campaign_received`, `last_campaign_cost` |

**Leakage prevention:**  
All features are computed from data on or before 2025-09-30. Post-snapshot orders (dated 2025-10-01 to 2025-11-29) were used exclusively to define the churn label and are not present as model inputs.

---

## 3. Model Approach

**Final model:** Logistic Regression (`sklearn.linear_model.LogisticRegression`, max_iter=500, random_state=42)  
**Comparison model:** Gradient Boosting Classifier (n_estimators=200, learning_rate=0.05, max_depth=4, subsample=0.8)

**Why Logistic Regression was selected as final:**  
On the held-out test set, Logistic Regression achieved ROC-AUC of 0.8907 vs. 0.8665 for Gradient Boosting. Beyond raw performance, LR offers coefficient-level interpretability — each feature has a signed weight that can be directly audited by the business team. This matters when the model is used to justify retention spend to leadership or to explain to a customer why they were targeted.

**Threshold selection:** 0.40  
At this threshold, recall = 89.9% (catches 90% of churners) at precision = 79.1%. Given that a missed churner costs ~₹900–4,000 in lost revenue vs. ~₹25 for a false-alarm campaign, the asymmetric cost structure favours a lower threshold that maximises recall.

---

## 4. Performance

### Test Set (n=336, snapshot: 2025-09-30)

| Metric | Value |
|---|---|
| ROC-AUC | **0.8907** |
| PR-AUC | **0.8815** |
| Accuracy | 0.8304 |
| Precision (at 0.40) | 0.7906 |
| Recall (at 0.40) | **0.8988** |
| F1 (at 0.40) | **0.8412** |
| True Positives | 151 |
| False Positives | 40 |
| False Negatives | 17 |
| True Negatives | 128 |

### Comparison (Gradient Boosting, same threshold)

| Metric | Value |
|---|---|
| ROC-AUC | 0.8665 |
| PR-AUC | 0.8366 |
| F1 (at 0.40) | 0.8102 |

### Interpretation of performance
An ROC-AUC of 0.89 means that if you pick one churner and one non-churner at random, the model will correctly rank the churner as higher-risk 89% of the time. For a retention use case with ~47% churn base rate, this is meaningfully above chance and actionable.

The PR-AUC of 0.88 (vs. a naive baseline of 0.47) confirms that the model maintains strong precision even as recall is pushed high — critical when campaign budgets are finite.

---

## 5. Top Predictive Features

### Gradient Boosting (by tree-based importance):
1. `recency_days` (50.7%) — most powerful single predictor; long gaps since last order dominate
2. `monetary_180d` (10.5%) — total spend in last 6 months
3. `days_since_signup` (4.9%) — newer customers churn at higher rates
4. `last_visit_days_ago` (4.5%) — web engagement recency
5. `product_views_30d` (3.2%) — browsing activity in last 30 days

### Logistic Regression (by |coefficient| magnitude):
1. `return_rate_180d` (|coef|=0.57) — high return rate strongly predicts churn
2. `negative_ticket_rate_90d` (|coef|=0.38) — unresolved complaints drive exit
3. `campaign_clicks_30d` (|coef|=0.28) — higher engagement = lower churn (negative direction)
4. `marketing_consent` (|coef|=0.24) — customers without consent are harder to re-engage
5. `avg_rating_180d` (|coef|=0.20) — low ratings co-move with churn

Both models agree: recency and engagement signals are the primary levers. LR additionally highlights that complaints and returns are strong qualitative predictors — consistent with Part 1 EDA findings.

---

## 6. Limitations

1. **No competitor context:** The model cannot detect customers who are actively switching to another brand if they haven't yet changed their on-brand behaviour. FN Cases CUST02072 and CUST01990 (see error_analysis.md) illustrate this — high-spend customers who churned with no warning signal.

2. **180-day feature window:** Features like `frequency_180d` and `monetary_180d` are bounded by 6 months. A customer who spent ₹10,000 in months 7–12 but only ₹300 in the last 180 days looks like a low-value customer to this model.

3. **Loyalty tier missingness:** 1,386 of 2,400 customers (58%) have no loyalty tier (null → encoded as "None"). This is the single largest source of categorical uncertainty. If loyalty programme enrolment correlates with retention intent in ways not captured by other features, the model may systematically underperform for unenrolled customers.

4. **Static snapshot:** The model is trained on a single snapshot (2025-09-30). Seasonal behaviour (e.g., customers who reliably buy only in Q4 festival season) may cause false positives in Q3 scoring cycles.

5. **First-purchase buyers:** The model doesn't cleanly distinguish between a new customer who made only one trial purchase (high churn risk) and a loyal customer who happened to order once in the 180-day window (lower risk). A dedicated `is_first_purchase_only` feature would help.

6. **Recency dominance:** `recency_days` accounts for 50.7% of GB feature importance. While empirically correct for this dataset, it means the model will be biased toward high-value customers who took a purchasing break during the snapshot window — generating preventable False Positives (see FP Case 3).

---

## 7. Ethical Risks

### Risk 1 — Differential retention effort by demographic
The model uses `age_group`, `city_tier`, and `acquisition_channel` as features. If churn rates differ systematically across these groups (e.g., Tier 3 city customers churn more), the model will flag them at higher rates. This is statistically correct but can lead to a retention strategy that under-invests in customers from smaller cities or younger age groups.

**Mitigation:** Review retention campaign eligibility rules — do not exclude a segment purely because the model predicts high churn. High-churn segments may need *more* resource, not less.

### Risk 2 — Discount-driven loyalty distortion
If the model's output is directly connected to an automated discount trigger, high-risk customers will receive discounts at every scoring cycle. This trains a discount-dependency behaviour in customers who might have returned without one. Specifically, the Discount-Sensitive segment (avg 44% discount) should not receive model-triggered further discounts without a separate business rule review.

**Mitigation:** Decouple model output from discount amount. Use churn score to decide *who* to contact, not *what* to offer.

### Risk 3 — False sense of completeness
A retention team that fully trusts this model will not proactively monitor customers scoring below 0.40. FN Cases (particularly CUST02072 at ₹4,340 spend) show that the model's blind spots are disproportionately costly. High-value customers (monetary_180d > ₹2,000) should receive supplemental human review regardless of their model score.

**Mitigation:** Add a "high-value override" rule: any customer with `monetary_180d > ₹2,000` should appear on a human review list irrespective of churn score.

---

## 8. Monitoring Requirements

### What to track after deployment:

| Signal | Frequency | Alert threshold |
|---|---|---|
| Model churn rate (% of scored customers with P > 0.40) | Weekly | >60% or <30% may indicate feature drift |
| Actual churn rate of flagged customers (post-campaign) | Monthly | Comparison vs. 89.9% recall at training |
| Avg `recency_days` across all customers | Weekly | If avg rises >15% month-over-month, retrain |
| Distribution of `sessions_30d` | Monthly | Sudden drop may indicate tracking bug |
| Campaign response rate by segment | Monthly | Validate retention strategy assumptions |
| False Positive rate (manual audit sample) | Quarterly | Sample 20 FP customers to confirm spending resumed |

### Retraining triggers:
- ROC-AUC on a fresh labelled cohort drops below 0.82
- Average `recency_days` shifts by more than 20% from training baseline
- New acquisition channel or campaign type is introduced (adds an unseen category)
- Business changes the churn definition (e.g., extends window from 60 to 90 days)
- >6 months have elapsed since last training run

### When NOT to use this model:
- During a major brand event (flash sale, product recall, viral social moment) that creates an artificial spike or dip in purchasing — the snapshot features will not reflect stable behaviour
- For customers who signed up within the last 14 days (insufficient history for reliable features)
- As the sole input to a discount amount or campaign cost decision

---

*Model trained by: Capstone Project — Part 3 | Dataset snapshot: 2025-09-30 | Evaluation on held-out test set (n=336)*
