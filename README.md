# Marketing-AI
# Credit Card Balance Transfer Campaign — Predictive Targeting & ROI Analysis

**Live dashboard:** [FILL IN — your share.streamlit.io URL]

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
| XGBoost PR-AUC (held-out test set) | **0.458** (no-skill baseline: ~0.12) |
| Logistic regression PR-AUC | 0.423 |
| Operating point | **40% precision at 59% recall** (threshold 0.535) |
| Top-decile lift | **4.41×** the average conversion rate |
| Top 20% of ranked customers captures | **62.1% of all converters** (measured, not assumed) |
| At £10/contact, £50/conversion | untargeted marketing **loses £406k**; model targeting the top 14% **earns £178k** |

**In plain English:** contacting only customers the model scores above 0.53,
about 40% of everyone contacted accepts the offer — over 3× the random hit
rate — while still capturing 59% of all converters in the base.

![Cumulative gains chart](reports/gains_chart.png)

*The gap between the model curve and the diagonal is the business value,
drawn as a picture. Interactive version in the dashboard.*

---

## The most interesting finding: targeting value depends on campaign economics

A naive version of this project would pick one cost/profit assumption and
declare a single "£ saved by the model." The sensitivity analysis shows why
that's misleading — the model's value ranges from negligible to existential
depending on the economics:

| Cost/contact | Profit/conversion | Contact everyone | Model targeting | Model advantage |
|---|---|---|---|---|
| £2 | £150 | £1,581k | £1,582k (contact 99%) | **~£1k — negligible** |
| £5 | £50 | £94k | £271k (contact 23%) | **+£177k — 2.9× the profit** |
| £10 | £50 | **−£406k (loss)** | £178k (contact 14%) | **+£584k — campaign viability** |

With cheap contacts and rich conversions (£2/£150), even blanket-marketing an
11.9%-converting base is hugely profitable — there is almost nothing for a
model to optimise. As contacts get expensive and margins thin, ranking quality
becomes the difference between running a profitable campaign and not running
one at all. **The model isn't a fixed asset; its value is a function of the
campaign's cost structure.** The dashboard makes this tangible — drag the cost
slider from £2 to £10 and watch the optimal strategy collapse from "contact
nearly everyone" to "contact only the model's top slice."

---

## Why this project is built the way it is

Three deliberate decisions separate this from the typical notebook on this dataset:

**1. The `duration` column was dropped as data leakage.** Call duration is only
known *after* the call — i.e., after the outcome. Training on it produces
inflated scores that would collapse in deployment (the UCI documentation
itself warns about this; many public notebooks keep it anyway). My honest
ROC-AUC in the mid-0.70s is the realistic pre-contact ceiling; leaky models
on this dataset report 0.90+.

**2. No invented ROI numbers.** Every financial figure is derived from the
model's real held-out test-set ranking. The original project brief assumed
"the top 20% captures 80% of converters" — the measured figure is **62.1%**,
and that's the number reported. The only assumptions are the two economic
inputs, stated up front and stress-tested across a 16-scenario sensitivity grid.

**3. Model layer and policy layer are separated.** A pre-model risk filter
excludes known defaulters and low credit scores before any targeting — because
a bank never markets credit to people the model likes but risk policy forbids.
The dataset has no credit score, so a **synthetic score (clearly labelled as
simulated)** demonstrates the policy mechanism; it is not presented as real data.

---

## Key findings

- **The ranking works.** Decile 1 converts at 4.41× the average rate; decile 10
  at 0.22× — the model reliably identifies both who to contact and who to
  leave alone. The top two deciles alone capture 62% of all converters.
- **Past behaviour dominates.** Previous-campaign success is the strongest
  conversion signal, matching both EDA and feature importance.
- **Balance separates groups, not individuals.** Converters hold ~2× the median
  balance of non-converters (€733 vs €417), but the distributions overlap so
  heavily that no single-feature cutoff works — motivating a multivariate model.
- **XGBoost beats the linear baseline on ranking quality (+3.5 PR-AUC points),
  concentrated in the mid-recall region where campaigns operate — but at
  generous economics the money gap at the optimum is tiny (£790 per campaign),
  because both models say "contact nearly everyone."** If forced to maintain
  one model, an explainable logistic regression is defensible; XGBoost's edge
  matters most under tight economics where campaign depth is selective.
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

- Conversion rate here (11.9%, phone campaigns) is higher than typical
  balance-transfer mail campaigns (2–5%); the dashboard's sliders exist
  precisely to explore tighter economics.
- The credit score is synthetic and used only to demonstrate the policy layer.
- Class imbalance is handled via `scale_pos_weight` rather than SMOTE —
  avoiding synthetic minority samples and their validation-leakage risks.
- Single train/test split; cross-validated estimates and probability
  calibration are natural next steps, as is a SHAP explainability layer.
