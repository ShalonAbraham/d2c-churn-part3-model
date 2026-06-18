# Error Analysis — Churn Prediction Model
## D2C Personal Care Brand | Final Model: Logistic Regression | Threshold: 0.40 | Snapshot: 2025-09-30

---

## Summary of Errors (Test Set, n=336)

| Metric | Value |
|---|---|
| True Positives (TP) | 151 |
| False Positives (FP) | 40 |
| False Negatives (FN) | 17 |
| True Negatives (TN) | 128 |
| Precision | 0.791 |
| Recall | 0.899 |
| F1 | 0.841 |

At threshold 0.40, the model catches **90% of churners** (151 of 168) with 40 false alarms.

---

## False Positives — Predicted Churn, Actually Stayed

**Business impact:** At avg campaign cost ₹25 × 40 FP = ₹1,000 wasted spend per test window cycle.

### FP Case 1 — CUST01246
| Signal | Value |
|---|---|
| Churn probability | 0.992 |
| Actual outcome | **Stayed** |
| Recency (days) | 262 |
| Frequency (180d) | 0 |
| Monetary (180d) | ₹0 |
| Sessions (30d) | 1 |

**Why it went wrong:** Every signal points to dormant churn — 262 days since last order, zero spend in 180 days. The model had no legitimate reason to predict "stay." Yet this customer returned in the 60-day window. The single session in the last 30 days was likely a pre-purchase browse that the model couldn't weight against such an overwhelmingly negative RFM profile.

**Lesson:** For deeply lapsed customers, even one web session can be a re-engagement intent signal. A derived feature — "session after 180-day inactivity gap" — could help the model spot this pattern.

---

### FP Case 2 — CUST01411
| Signal | Value |
|---|---|
| Churn probability | 0.968 |
| Actual outcome | **Stayed** |
| Recency (days) | 183 |
| Frequency (180d) | 0 |
| Monetary (180d) | ₹0 |
| Sessions (30d) | 0 |

**Why it went wrong:** A textbook dormant profile — 183 days since last order, zero sessions, no spend in 180 days. This is a "lucky FP": the customer likely responded to a festival-season trigger or word-of-mouth that leaves no trace in the available features. These FPs are unavoidable; at ₹25 campaign cost they remain economically acceptable.

---

### FP Case 3 — CUST01370
| Signal | Value |
|---|---|
| Churn probability | 0.915 |
| Actual outcome | **Stayed** |
| Recency (days) | 161 |
| Frequency (180d) | 2 |
| Monetary (180d) | ₹1,246 |
| Sessions (30d) | 2 |

**Why it went wrong:** Unlike Cases 1 and 2, this customer had meaningful order history (2 orders, ₹1,246). The model over-penalised the 161-day recency gap while underweighting the monetary signal. A customer who spent ₹1,246 in 180 days and had 2 recent sessions should not be flagged at 91.5%.

**Lesson:** Consider a post-prediction business rule: if `monetary_180d > ₹1,000` AND `frequency_180d ≥ 2`, cap churn probability at 0.70 unless recency exceeds 180 days.

---

### FP Case 4 — CUST00437
| Signal | Value |
|---|---|
| Churn probability | 0.906 |
| Actual outcome | **Stayed** |
| Recency (days) | 151 |
| Frequency (180d) | 1 |
| Monetary (180d) | ₹729 |
| Sessions (30d) | 0 |

151-day recency, 0 sessions — near-dormant profile that returned despite no visible engagement signal. Without email tracking data beyond opens/clicks, this type of FP cannot be consistently identified.

---

### FP Case 5 — CUST01325
| Signal | Value |
|---|---|
| Churn probability | 0.956 |
| Actual outcome | **Stayed** |
| Recency (days) | 186 |
| Frequency (180d) | 0 |
| Monetary (180d) | ₹0 |
| Sessions (30d) | 1 |

Similar to CUST01246. One session in the last 30 days after 186-day dormancy. The session proved to be a purchase precursor the model couldn't anticipate.

---

## False Negatives — Predicted Stay, Actually Churned

**Business impact:** At avg ₹1,500 spend per 6 months for this high-value FN group × 17 customers = **~₹25,500 in missed recoverable revenue.** No campaign was triggered for these customers, so there was zero chance to retain them.

### FN Case 1 — CUST02072 *(most severe)*
| Signal | Value |
|---|---|
| Churn probability | 0.051 |
| Actual outcome | **CHURNED** |
| Recency (days) | 35 |
| Frequency (180d) | 7 |
| Monetary (180d) | ₹4,340 |
| Sessions (30d) | 4 |
| Tickets (90d) | 0 |

**Why it went wrong:** 7 orders, ₹4,340 spend, 35-day recency. A 5.1% churn score is practically guaranteed by any model. Yet this top-decile customer went silent in the next 60 days. No ticket, no return — a silent defection. The most likely cause is a deliberate switch to a competitor after a trial period.

**Business risk:** This is the single most expensive FN in the test set. A ₹4,340 customer lost with no warning signal whatsoever. Post-hoc: the retention team should look at CUST02072's full order history to determine if there was a product category shift before the dropout.

**Feature improvement needed:** `sessions_per_recency_day` — CUST02072 had 4 sessions in 30 days but hadn't purchased in 35 days, a subtle warning of browse-without-buying behaviour.

---

### FN Case 2 — CUST01990
| Signal | Value |
|---|---|
| Churn probability | 0.072 |
| Actual outcome | **CHURNED** |
| Recency (days) | 59 |
| Frequency (180d) | 4 |
| Monetary (180d) | ₹3,878 |
| Sessions (30d) | 11 |
| Tickets (90d) | 0 |

**Why it went wrong:** 11 sessions in 30 days — the highest session count among FN cases. But the last order was 59 days ago. The model correctly sees high engagement but misses the disconnect: a customer who browses 11 times without purchasing is likely price-shopping or evaluating alternatives, not actively engaged with intent to buy.

**Feature improvement needed:** `sessions_30d / (recency_days + 1)` as a browse-without-buying ratio. CUST01990's ratio ≈ 0.18 — high browsing relative to purchase recency — which should elevate churn probability.

---

### FN Case 3 — CUST00184
| Signal | Value |
|---|---|
| Churn probability | 0.100 |
| Actual outcome | **CHURNED** |
| Recency (days) | 14 |
| Frequency (180d) | 3 |
| Monetary (180d) | ₹2,457 |
| Sessions (30d) | 6 |

CUST00184 also appeared in Part 2's Champions-churning manual review. 14-day recency, ₹2,457 spend, 6 sessions — model assigns 10% churn. This customer appears to have made their last brand purchase before switching away, with no complaint or return signal to indicate dissatisfaction.

---

### FN Case 4 — CUST00866
| Signal | Value |
|---|---|
| Churn probability | 0.130 |
| Actual outcome | **CHURNED** |
| Recency (days) | 26 |
| Frequency (180d) | 1 |
| Monetary (180d) | ₹1,281 |
| Sessions (30d) | 5 |

Single purchase, ₹1,281, 26 days old — a first-time buyer who tried the brand and didn't return within 60 days. The model correctly sees a recent purchase but cannot distinguish a first-time trial from an established repeat relationship. A binary `is_first_purchase_only` feature (frequency_180d == 1) would likely increase this customer's churn probability substantially.

---

### FN Case 5 — CUST01655
| Signal | Value |
|---|---|
| Churn probability | 0.139 |
| Actual outcome | **CHURNED** |
| Recency (days) | 13 |
| Frequency (180d) | 2 |
| Monetary (180d) | ₹1,359 |
| Sessions (30d) | 2 |

Very recent purchase (13 days), 2 orders. Low probability (13.9%) is defensible. But 2 sessions after a recent purchase suggests dropping engagement post-purchase — a signal the model doesn't currently exploit.

---

## Error Pattern Summary

| Type | Pattern | Root Cause | Fix |
|---|---|---|---|
| FP-A | Deeply dormant (recency >160d), returned anyway | External trigger not in features | Accept; cost is low (₹25/campaign) |
| FP-B | Moderate spend, temporarily high recency | Recency over-penalised vs. monetary | Business rule: cap P(churn) for M>₹1,000, F≥2 |
| FN-A | High spend + sessions, browse-without-buy | Session-purchase gap not captured | Engineer `sessions/recency_day` ratio |
| FN-B | First-time buyer, single purchase | Model conflates trial and loyal buys | Add `is_first_purchase_only` binary feature |
| FN-C | Champion-tier silent defection | Competitor switch, no signal | Exit surveys; competitive monitoring |

---

*Customer IDs and probabilities from test split of rfm_modeling_snapshot.csv. Threshold: 0.40.*
