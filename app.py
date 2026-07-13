# =============================================================
# Campaign Targeting Dashboard — Streamlit app (Plotly edition)
# Interactive charts: hover for exact values, zoom, pan.
# Charts auto-resize with the browser window (responsive).
#
# Run locally:   py -m streamlit run app.py
# Deploy free:   push repo to GitHub -> share.streamlit.io
# =============================================================

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ---------- Page setup ----------
st.set_page_config(
    page_title="Balance Transfer Campaign — Targeting Dashboard",
    page_icon="🎯",
    layout="wide",
)

st.title("Balance Transfer Campaign — Targeting Dashboard")
st.caption(
    "Predictions come from an XGBoost model evaluated on a held-out test set "
    "(UCI Bank Marketing data). Financial figures update live from the "
    "assumptions in the sidebar — nothing is hardcoded."
)


# ---------- Data loading ----------
@st.cache_data  # cache so the CSV is read once, not on every slider move
def load_scores():
    return pd.read_csv("test_set_scores.csv")


try:
    scores = load_scores()
except FileNotFoundError:
    st.error(
        "test_set_scores.csv not found. Place it in the same folder as app.py "
        "(it is produced by notebook 2)."
    )
    st.stop()

n_test = len(scores)
base_rate = scores["y_true"].mean()

# ---------- Sidebar: the economic assumptions ----------
st.sidebar.header("Campaign assumptions")

model_choice = st.sidebar.radio(
    "Model", ["XGBoost", "Logistic regression"], index=0
)
proba_col = "proba_xgb" if model_choice == "XGBoost" else "proba_logreg"

cost = st.sidebar.slider(
    "Cost per contact (£)", min_value=0.5, max_value=15.0, value=2.0, step=0.5,
    help="Direct mail / SMS / targeted ad cost per customer contacted",
)
profit = st.sidebar.slider(
    "Profit per conversion (£)", min_value=25, max_value=400, value=150, step=25,
    help="Expected first-year profit from one accepted balance transfer",
)
customer_base = st.sidebar.select_slider(
    "Customer base size",
    options=[10_000, 50_000, 100_000, 250_000, 500_000],
    value=100_000,
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    f"**Test set:** {n_test:,} customers  \n"
    f"**Base conversion rate:** {base_rate:.1%}"
)


# ---------- Core maths (same logic as notebook 3) ----------
def profit_curve(y_true, proba, profit, cost, base):
    """Net profit at every possible campaign depth, best-ranked first."""
    order = np.argsort(-proba)
    hits = np.asarray(y_true)[order].cumsum()
    n = len(hits)
    scale = base / n
    contacted = np.arange(1, n + 1) * scale
    net = hits * scale * profit - contacted * cost
    return contacted, net, order


contacted, net, order = profit_curve(
    scores["y_true"].values, scores[proba_col].values, profit, cost, customer_base
)

best_i = int(np.argmax(net))
best_n = contacted[best_i]
best_profit = net[best_i]
contact_all_profit = net[-1]

scale = customer_base / n_test
total_conv = scores["y_true"].sum() * scale
k = best_i + 1  # test-set rows above the optimal cutoff
conv_captured = scores["y_true"].values[order][:k].sum() * scale

# ---------- KPI row ----------
st.subheader("Optimal strategy under these assumptions")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Contact (top-ranked)", f"{best_n:,.0f}",
          f"{best_n / customer_base:.0%} of base")
c2.metric("Net profit (model)", f"£{best_profit:,.0f}")
c3.metric(
    "Net profit (contact everyone)", f"£{contact_all_profit:,.0f}",
    delta=f"model +£{best_profit - contact_all_profit:,.0f}",
)
c4.metric("Converters captured", f"{conv_captured:,.0f}",
          f"{conv_captured / total_conv:.0%} of all")

if contact_all_profit < 0 <= best_profit:
    st.success(
        "Under these assumptions, an untargeted campaign LOSES money — "
        "model targeting is the difference between running a campaign and not."
    )

# ---------- Charts (Plotly: interactive + responsive) ----------
# Thin the profit-curve points for smooth rendering (thousands of points
# aren't needed to draw the shape; every ~20th point is plenty).
step = max(1, len(contacted) // 500)

left, right = st.columns(2)

with left:
    st.markdown("#### Profit curve")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=contacted[::step], y=net[::step],
        mode="lines", name="Net profit",
        line=dict(color="#DD8452", width=2.5),
        hovertemplate="Contact %{x:,.0f} customers<br>Net profit £%{y:,.0f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=[best_n], y=[best_profit],
        mode="markers+text", name="Optimum",
        marker=dict(color="black", size=10),
        text=[f"Optimum £{best_profit:,.0f}"],
        textposition="top center",
        hovertemplate="OPTIMUM<br>Contact %{x:,.0f}<br>Net £%{y:,.0f}<extra></extra>",
    ))
    fig.add_hline(y=0, line_dash="dot", line_color="grey")
    fig.update_layout(
        xaxis_title="Customers contacted (best-ranked first)",
        yaxis_title="Net profit (£)",
        margin=dict(l=10, r=10, t=10, b=10),
        height=420,
        showlegend=False,
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.markdown("#### Cumulative gains")
    hits = scores["y_true"].values[order].cumsum()
    x = np.arange(1, n_test + 1) / n_test
    y = hits / hits[-1]
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=x[::step], y=y[::step],
        mode="lines", name=model_choice,
        line=dict(color="#4C72B0", width=2.5),
        hovertemplate="Contact top %{x:.0%}<br>Capture %{y:.0%} of converters<extra></extra>",
    ))
    fig2.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines", name="Random targeting",
        line=dict(color="grey", dash="dash"),
        hoverinfo="skip",
    ))
    fig2.add_vline(
        x=best_n / customer_base, line_dash="dot", line_color="#DD8452",
        annotation_text="Optimal depth", annotation_position="top",
    )
    fig2.update_layout(
        xaxis_title="Share of customers contacted",
        yaxis_title="Share of converters captured",
        xaxis_tickformat=".0%",
        yaxis_tickformat=".0%",
        margin=dict(l=10, r=10, t=10, b=10),
        height=420,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    st.plotly_chart(fig2, use_container_width=True)

# ---------- Decile table + lift bars ----------
st.markdown("#### Decile lift")
df = scores.sort_values(proba_col, ascending=False).reset_index(drop=True)
df["decile"] = pd.qcut(df.index, 10, labels=range(1, 11))
decile_table = (
    df.groupby("decile", observed=True)
    .agg(customers=("y_true", "size"),
         converters=("y_true", "sum"),
         conv_rate=("y_true", "mean"))
    .assign(
        lift=lambda t: (t["conv_rate"] / base_rate).round(2),
        cum_capture=lambda t: (t["converters"].cumsum() / df["y_true"].sum()).round(3),
    )
)

tbl_col, bar_col = st.columns([1, 1])

with tbl_col:
    show = decile_table.copy()
    show["conv_rate"] = (show["conv_rate"] * 100).round(1)
    show["cum_capture"] = (show["cum_capture"] * 100).round(1)
    show = show.rename(columns={"conv_rate": "conv_rate_%",
                                "cum_capture": "cum_capture_%"})
    st.dataframe(show, use_container_width=True, height=420)

with bar_col:
    fig3 = go.Figure()
    fig3.add_trace(go.Bar(
        x=[str(d) for d in decile_table.index],
        y=decile_table["lift"],
        marker_color="#4C72B0",
        hovertemplate="Decile %{x}<br>Lift %{y:.2f}x<extra></extra>",
    ))
    fig3.add_hline(y=1.0, line_dash="dash", line_color="red",
                   annotation_text="Random targeting")
    fig3.update_layout(
        xaxis_title="Decile (1 = model's top 10%)",
        yaxis_title="Lift vs random",
        margin=dict(l=10, r=10, t=10, b=10),
        height=420,
        showlegend=False,
    )
    st.plotly_chart(fig3, use_container_width=True)

# ---------- Honesty footer ----------
st.markdown("---")
st.caption(
    "Data notes: UCI Bank Marketing dataset (Portuguese bank, phone campaigns). "
    "The `duration` feature was excluded as data leakage. A synthetic credit "
    "score (clearly labelled) was used only for the pre-model risk-policy "
    "filter. Test-set conversion (~11%) is higher than typical mail campaigns; "
    "use the sliders to explore tighter economics."
)
