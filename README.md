# Marketing-AI
# Credit Card Balance Transfer Campaign — Predictive Targeting & ROI Analysis



An end-to-end machine learning project that answers a real banking question:
**which customers should we contact with a balance-transfer offer, and how much
money does model-driven targeting actually make?**

Built on the real UCI Bank Marketing dataset (~45k customers from a Portuguese
bank's phone campaigns), taken from raw data through risk filtering, leakage-aware
modeling, and a full financial lift analysis — ending in an interactive
Streamlit dashboard where every economic assumption is a slider, not a
hardcoded guess.

---

## Headline results

| Metric | Value |
|---|---|
| XGBoost PR-AUC (test set) | **0.458** (no-skill baseline: ~0.11) |
| Logistic regression PR-AUC (test set) | 0.423 |
| Operating point | **40% precision at 59% recall** (threshold 0.535) |
| Top 20% of ranked customers captures | **[FILL IN]% of all converters** (measured, not assumed) |
| Optimal campaign (at £2/contact, £150/conversion, 100k base) | contact **[FILL IN]** customers → net **£[FILL IN]** |
| Marketing spend vs. contact-everyone | **−£[FILL IN] ([FILL IN]%)** for near-identical revenue |

**In plain English:** contacting only customers the model scores above 0.53,
about 40% of everyone contacted accepts the offer — nearly 4× the random hit
rate — while still capturing 59% of all converters in the base.

![Cumulative gains chart](reports/gains_chart.png)

*The gap between the model curve and the diagonal is the business value,
drawn as a picture. Interactive version in the dashboard.*

---

## Why this project is built the way it is

Three deliberate decisions separate this from the typical notebook on this dataset:

**1. The `duration` column was dropped as data leakage.** Call duration is only
known *after* the call — i.e., after the outcome. Training on it produces
inflated scores that would collapse in deployment. My leakage experiment
quantified the lie: including `duration` inflates PR-AUC from 0.458 to
**[FILL IN]**. Roughly half the public notebooks on this dataset keep it.

**2. No invented ROI numbers.** Every financial figure is derived from the
model's real held-out test-set ranking, with the two economic assumptions
(£2 per contact, £150 per conversion) stated up front and stress-tested in a
sensitivity analysis. Under tighter economics (e.g. £10/contact, £50/conversion),
untargeted marketing turns **loss-making** while model targeting stays
profitable — the model stops being an optimisation and becomes the difference
between running a campaign and not.

**3. Model layer and policy layer are separated.** A pre-model risk filter
excludes known defaulters and low credit scores before any targeting — because
a bank never markets credit to people the model likes but risk policy forbids.
The dataset has no credit score, so a **synthetic score (clearly labelled as
simulated)** demonstrates the policy mechanism; it is not presented as real data.

---

## Key findings

- **Past behaviour dominates.** Previous-campaign success is the strongest
  conversion signal, matching both EDA and feature importance.
- **Balance separates groups, not individuals.** Converters hold ~2× the median
  balance of non-converters (€733 vs €417), but the distributions overlap so
  heavily that no single-feature cutoff works — motivating a multivariate model.
- **XGBoost beats the linear baseline modestly (+3.5 PR-AUC points), and the
  gain is commercially located**: the curves separate most in the mid-recall
  region where real campaigns operate. In money: **£[FILL IN]** per campaign.
  Whether that justifies the added complexity over an explainable logistic
  regression is a legitimate trade-off — discussed in notebook 3.
- **The profit curve peaks, then falls.** Beyond the optimum, each marginal
  contact's expected revenue drops below its fixed cost — targeting depth is a
  marginal-economics question, not a statistics question.

---

## Repository structure

```
├── README.md
├── notebooks/
│   ├── 1_eda_and_finance_filters.ipynb   <- EDA, imbalance, risk-policy filter
│   ├── 2_modeling_xgboost.ipynb          <- leakage fix, baseline, XGBoost, PR evaluation
│   └── 3_financial_lift_analysis.ipynb   <- decile lift, gains, profit curve, sensitivity
├── dashboard/
│   ├── app.py                            <- interactive Streamlit dashboard (Plotly)
│   ├── requirements.txt
│   └── test_set_scores.csv               <- held-out predictions (no personal data)
└── reports/
    └── gains_chart.png
```

The dashboard deliberately consumes *scored output* rather than retraining
live — mirroring how model serving and decision tooling are separated in
production systems.

## Running it

**Notebooks:** open in Google Colab, run top-to-bottom (data downloads
automatically via `ucimlrepo`).

**Dashboard:**
```
cd dashboard
pip install -r requirements.txt
streamlit run app.py
```

## Tech stack

Python · pandas · scikit-learn (pipelines) · XGBoost · Plotly · Streamlit ·
UCI ML Repository

## Honest limitations

- Conversion rate here (~11%, phone campaigns) is higher than typical
  balance-transfer mail campaigns (2–5%); the dashboard's sliders exist
  precisely to explore tighter economics.
- The credit score is synthetic and used only to demonstrate the policy layer.
- Class imbalance is handled via `scale_pos_weight` rather than SMOTE —
  avoiding synthetic minority samples and their validation-leakage risks.
- Single train/test split; cross-validated estimates and probability
  calibration are natural next steps, as is a SHAP explainability layer.
