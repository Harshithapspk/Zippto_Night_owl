"""
ZIPTTO NIGHT OWL ANALYTICS — Interactive Executive Dashboard (Streamlit + Plotly)

Run from project root:
    streamlit run dashboard/app.py
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ask_the_data import answer_question, TEMPLATES

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DASHBOARD_DATA_DIR = PROJECT_ROOT / "data" / "dashboard"
OUTPUTS_DIR = PROJECT_ROOT / "data" / "outputs"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Consistent brand palette
NIGHT_INDIGO = "#4F46E5"
NIGHT_BLUE = "#1E3A8A"
DAY_AMBER = "#F59E0B"
TEAL = "#0D9488"
RED = "#DC2626"
SLATE = "#64748B"
NAVY = "#0F172A"

st.set_page_config(
    page_title="Zippto Night Owl Analytics",
    page_icon="🦉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle executive CSS polish
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #FFFFFF 0%, #F8FAFC 100%);
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 14px 16px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    div[data-testid="stMetricLabel"] { font-size: 0.80rem !important; color: #475569 !important; font-weight: 600 !important; }
    div[data-testid="stMetricValue"] { font-size: 1.45rem !important; color: #0F172A !important; font-weight: 700 !important; }
    .hero-banner {
        background: linear-gradient(90deg, #0F172A 0%, #1E3A8A 55%, #4F46E5 100%);
        color: white;
        padding: 18px 24px;
        border-radius: 14px;
        margin-bottom: 18px;
    }
    .hero-banner h1 { margin: 0; font-size: 1.65rem; font-weight: 800; letter-spacing: -0.02em; }
    .hero-banner p { margin: 4px 0 0 0; font-size: 0.92rem; color: #CBD5E1; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_all_data():
    pq_ue = DASHBOARD_DATA_DIR / "orders_ue.parquet"
    pq_users = DASHBOARD_DATA_DIR / "users.parquet"
    if pq_ue.exists() and pq_users.exists():
        ue = pd.read_parquet(pq_ue)
        users = pd.read_parquet(pq_users)
    else:
        ue = pd.read_csv(PROCESSED_DIR / "orders_unit_economics.csv")
        users = pd.read_csv(PROCESSED_DIR / "user_level_summary.csv")
    ue["order_date_dt"] = pd.to_datetime(ue["order_date_ist"]).dt.date
    dq = pd.read_csv(REPORTS_DIR / "data_quality_report.csv")
    biz = pd.read_csv(REPORTS_DIR / "business_answers.csv")
    exp_metrics = pd.read_csv(OUTPUTS_DIR / "experiment_metrics.csv")
    exp_bal = pd.read_csv(OUTPUTS_DIR / "experiment_balance_checks.csv")
    exp_weekly = pd.read_csv(OUTPUTS_DIR / "experiment_weekly.csv")
    exp_lift = pd.read_csv(OUTPUTS_DIR / "experiment_weekly_lift.csv")
    fc_hist = pd.read_csv(OUTPUTS_DIR / "forecast_historical_weekly.csv")
    fc_next = pd.read_csv(OUTPUTS_DIR / "forecast_next_4_weeks.csv")
    fc_comp = pd.read_csv(OUTPUTS_DIR / "forecast_model_comparison.csv")
    daytime_beh = pd.read_csv(OUTPUTS_DIR / "night_customer_daytime_behavior.csv")
    store_cal = pd.read_csv(OUTPUTS_DIR / "store_night_calendar.csv")
    with open(REPORTS_DIR / "cleaning_audit_summary.json", "r", encoding="utf-8") as fh:
        audit_json = json.load(fh)
    with open(OUTPUTS_DIR / "forecast_summary.json", "r", encoding="utf-8") as fh:
        fc_json = json.load(fh)
    with open(OUTPUTS_DIR / "experiment_summary.json", "r", encoding="utf-8") as fh:
        exp_json = json.load(fh)
    return {
        "ue": ue, "users": users, "dq": dq, "biz": biz,
        "exp_metrics": exp_metrics, "exp_bal": exp_bal, "exp_weekly": exp_weekly, "exp_lift": exp_lift,
        "fc_hist": fc_hist, "fc_next": fc_next, "fc_comp": fc_comp,
        "daytime_beh": daytime_beh, "store_cal": store_cal,
        "audit_json": audit_json, "fc_json": fc_json, "exp_json": exp_json,
    }


def fmt_inr(val: float) -> str:
    if abs(val) >= 1e7:
        return f"₹{val/1e7:,.2f} Cr"
    if abs(val) >= 1e5:
        return f"₹{val/1e5:,.2f} L"
    return f"₹{val:,.2f}"


data = load_all_data()
ue_all = data["ue"]
users_all = data["users"]

# ---------------------------------------------------------------------------
# SIDEBAR NAVIGATION & GLOBAL FILTERS
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🦉 Zippto Night Owl")
    st.caption("Midnight Delivery Profitability Analytics")
    page = st.radio(
        "Navigate",
        [
            "1. Executive Overview",
            "2. Night vs Day Analysis",
            "3. City Performance",
            "4. Unit Economics",
            "5. Customer Behavior",
            "6. Experiment Analysis",
            "7. Forecasting",
            "8. Data Quality",
            "9. 12 Business Questions",
            "10. Ask the Data",
        ],
        index=0,
    )

    st.markdown("---")
    st.markdown("### Global Filters")
    scope = st.radio("Period Scope", ["Since Launch (W9–W16)", "All 16 Weeks (W1–W16)"], index=0)

    cities_avail = sorted(ue_all["city"].unique().tolist())
    sel_cities = st.multiselect("City", cities_avail, default=cities_avail)

    min_d = ue_all["order_date_dt"].min()
    max_d = ue_all["order_date_dt"].max()
    default_start = pd.Timestamp("2026-09-28").date() if scope.startswith("Since") else min_d
    sel_dates = st.date_input("Date Range (IST)", value=(default_start, max_d), min_value=min_d, max_value=max_d)

    weeks_avail = sorted(ue_all["order_week"].unique().tolist())
    sel_weeks = st.multiselect("Week #", weeks_avail, default=weeks_avail)

    bands_avail = [
        "00-03 Night", "04-05 Early Morning", "06-11 Morning",
        "12-17 Afternoon", "18-21 Evening", "22-23 Late Night",
    ]
    sel_bands = st.multiselect("Hour Band", bands_avail, default=bands_avail)
    sel_periods = st.multiselect("Night / Day", ["Night", "Day"], default=["Night", "Day"])
    sel_exp = st.multiselect("Experiment Group", ["free_delivery", "control"], default=["free_delivery", "control"])

# Apply filters safely
mask = pd.Series(True, index=ue_all.index)
if scope.startswith("Since"):
    mask &= ue_all["since_launch"] == True
if sel_cities:
    mask &= ue_all["city"].isin(sel_cities)
if isinstance(sel_dates, (list, tuple)) and len(sel_dates) == 2:
    mask &= (ue_all["order_date_dt"] >= sel_dates[0]) & (ue_all["order_date_dt"] <= sel_dates[1])
if sel_weeks:
    mask &= ue_all["order_week"].isin(sel_weeks)
if sel_bands:
    mask &= ue_all["hour_band"].isin(sel_bands)
if sel_periods:
    mask &= ue_all["period_label"].isin(sel_periods)
if sel_exp:
    mask &= ue_all["experiment_group"].isin(sel_exp)

df = ue_all.loc[mask].copy()

# Hero Banner
st.markdown(
    """
    <div class="hero-banner">
        <h1>ZIPTTO NIGHT OWL ANALYTICS</h1>
        <p>Is Midnight Grocery Delivery (00:00–04:00 IST) Profitable or Burning Cash? • Evidence-Based Decision Intelligence</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if df.empty:
    st.warning("No orders match the current filter selection. Please broaden your sidebar filters.")
    st.stop()

# Shared filtered KPIs
n_orders = len(df)
tot_gmv = df["gmv"].sum()
tot_net_gmv = df["net_gmv"].sum()
aov = df["gmv"].mean()
night_df = df[df["is_night"] == True]
day_df = df[df["is_night"] == False]
night_share = len(night_df) / n_orders * 100
overall_cm = df["contribution_margin"].sum()
night_cm_order = night_df["contribution_margin"].mean() if len(night_df) > 0 else np.nan
ontime_pct = df["is_on_time"].mean() * 100
if len(night_df) > 0:
    nc_counts = night_df.groupby("customer_id").size()
    repeat_rate = (nc_counts >= 2).mean() * 100
else:
    repeat_rate = np.nan

# ---------------------------------------------------------------------------
# PAGE 1: EXECUTIVE OVERVIEW
# ---------------------------------------------------------------------------
if page.startswith("1."):
    st.subheader("Executive Overview")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Delivered Orders", f"{n_orders:,}")
    c2.metric("Total GMV", fmt_inr(tot_gmv))
    c3.metric("Net GMV (after refunds)", fmt_inr(tot_net_gmv))
    c4.metric("Average Order Value", f"₹{aov:,.2f}")
    c5.metric("Night Order Share", f"{night_share:.2f}%")

    c6, c7, c8, c9 = st.columns(4)
    c6.metric("Overall Contribution Margin", fmt_inr(overall_cm), f"₹{df['contribution_margin'].mean():,.2f} / ord")
    c7.metric(
        "Night CM / Order",
        f"₹{night_cm_order:,.2f}" if not np.isnan(night_cm_order) else "N/A",
        delta=fmt_inr(night_df["contribution_margin"].sum()) + " total" if len(night_df) else None,
        delta_color="normal",
    )
    c8.metric("Night Repeat Rate", f"{repeat_rate:.2f}%" if not np.isnan(repeat_rate) else "N/A")
    c9.metric("On-Time Delivery %", f"{ontime_pct:.2f}%")

    st.info(
        "**Executive Verdict — Continue Selectively & Redesign (Do NOT Kill Blindly, Do NOT Subsidize Everywhere):**  \n"
        "Night delivery loses **₹21.52/order (−₹6.32L over 8 weeks)** overall, **but 83.8% of total losses come from just 2 cities — "
        "Hyderabad (−₹52.14/order) and Gurugram (−₹50.65/order).** Bengaluru (−₹1.77/order) and Mumbai (−₹9.41/order) are already near breakeven "
        "with strong **85.7% night repeat rate**! Fix low-density cities, consolidate stores, and stop blanket free delivery."
    )

    col_l, col_r = st.columns(2)
    with col_l:
        wk = df.groupby(["order_week", "period_label"], as_index=False).agg(orders=("order_id", "count"), cm=("contribution_margin", "sum"))
        fig = px.bar(
            wk, x="order_week", y="orders", color="period_label",
            color_discrete_map={"Night": NIGHT_INDIGO, "Day": DAY_AMBER},
            title="Weekly Delivered Orders (Night vs Day)",
            labels={"order_week": "Study Week", "orders": "Orders", "period_label": "Shift"},
            barmode="stack",
        )
        fig.update_layout(height=360, plot_bgcolor="#FFFFFF", legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        cy = df.groupby(["city", "period_label"], as_index=False).agg(cm_per_order=("contribution_margin", "mean"))
        fig2 = px.bar(
            cy, x="city", y="cm_per_order", color="period_label",
            color_discrete_map={"Night": NIGHT_INDIGO, "Day": DAY_AMBER},
            title="Contribution Margin per Order by City & Shift (₹)",
            labels={"cm_per_order": "CM / Order (₹)", "city": "City", "period_label": "Shift"},
            barmode="group",
        )
        fig2.add_hline(y=0, line_color=NAVY, line_width=1)
        fig2.update_layout(height=360, plot_bgcolor="#FFFFFF", legend_title_text="")
        st.plotly_chart(fig2, use_container_width=True)

    st.download_button(
        "Download Filtered Orders CSV",
        df.head(50000).to_csv(index=False).encode("utf-8"),
        file_name="zippto_filtered_orders_sample.csv",
        mime="text/csv",
    )

# ---------------------------------------------------------------------------
# PAGE 2: NIGHT VS DAY ANALYSIS
# ---------------------------------------------------------------------------
elif page.startswith("2."):
    st.subheader("Night vs Day Operational & Financial Comparison")
    comp = df.groupby("period_label", as_index=False).agg(
        Orders=("order_id", "count"),
        Total_GMV=("gmv", "sum"),
        Refunded_GMV=("refund_gmv", "sum"),
        Net_GMV=("net_gmv", "sum"),
        AOV=("gmv", "mean"),
        On_Time_Pct=("is_on_time", lambda s: s.mean() * 100),
        Avg_Promised_Min=("promised_minutes", "mean"),
        Avg_Delivered_Min=("delivered_minutes", "mean"),
        CM_Per_Order=("contribution_margin", "mean"),
        Total_CM=("contribution_margin", "sum"),
    )
    comp["Refund_Rate_Pct"] = comp["Refunded_GMV"] / comp["Total_GMV"] * 100
    st.dataframe(comp.round(2), use_container_width=True, hide_index=True)

    hr = df.groupby(["order_hour_ist", "period_label"], as_index=False).agg(
        orders=("order_id", "count"),
        cm_per_order=("contribution_margin", "mean"),
        gmv=("gmv", "sum"),
    )
    fig_hr = px.bar(
        hr, x="order_hour_ist", y="orders", color="period_label",
        color_discrete_map={"Night": NIGHT_INDIGO, "Day": TEAL},
        title="Orders by Hour of Day (IST)",
        labels={"order_hour_ist": "Hour (IST)", "orders": "Delivered Orders"},
    )
    fig_hr.update_xaxes(dtick=1)
    fig_hr.update_layout(height=360, plot_bgcolor="#FFFFFF", legend_title_text="")
    st.plotly_chart(fig_hr, use_container_width=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        f = px.bar(comp, x="period_label", y="AOV", color="period_label",
                   color_discrete_map={"Night": NIGHT_INDIGO, "Day": DAY_AMBER},
                   title="AOV (GMV, ₹)", text_auto=".2f")
        f.update_layout(showlegend=False, height=300, plot_bgcolor="#FFFFFF")
        st.plotly_chart(f, use_container_width=True)
    with c2:
        f = px.bar(comp, x="period_label", y="On_Time_Pct", color="period_label",
                   color_discrete_map={"Night": NIGHT_INDIGO, "Day": DAY_AMBER},
                   title="On-Time Delivery %", text_auto=".2f")
        f.update_layout(showlegend=False, height=300, plot_bgcolor="#FFFFFF")
        st.plotly_chart(f, use_container_width=True)
    with c3:
        f = px.bar(comp, x="period_label", y="Refund_Rate_Pct", color="period_label",
                   color_discrete_map={"Night": NIGHT_INDIGO, "Day": DAY_AMBER},
                   title="Refund Rate (% of GMV)", text_auto=".2f")
        f.update_layout(showlegend=False, height=300, plot_bgcolor="#FFFFFF")
        st.plotly_chart(f, use_container_width=True)

# ---------------------------------------------------------------------------
# PAGE 3: CITY PERFORMANCE
# ---------------------------------------------------------------------------
elif page.startswith("3."):
    st.subheader("City Performance & Store-Level Night Economics")
    city_all = df.groupby("city", as_index=False).agg(
        orders=("order_id", "count"),
        night_orders=("is_night", "sum"),
        net_gmv=("net_gmv", "sum"),
        aov=("gmv", "mean"),
        on_time_pct=("is_on_time", lambda s: s.mean() * 100),
        cm_per_order=("contribution_margin", "mean"),
        total_cm=("contribution_margin", "sum"),
    ).sort_values("net_gmv", ascending=False)

    city_n = (
        df[df["is_night"] == True]
        .groupby("city", as_index=False)
        .agg(night_cm_per_order=("contribution_margin", "mean"), total_night_cm=("contribution_margin", "sum"))
        .sort_values("night_cm_per_order", ascending=False)
    )
    if not city_n.empty:
        best_c = city_n.iloc[0]
        worst_c = city_n.iloc[-1]
        k1, k2 = st.columns(2)
        k1.metric("Strongest Night City", best_c["city"], f"₹{best_c['night_cm_per_order']:,.2f} / night order")
        k2.metric("Worst Night City", worst_c["city"], f"₹{worst_c['night_cm_per_order']:,.2f} / night order", delta_color="inverse")

    c1, c2 = st.columns(2)
    with c1:
        f = px.bar(city_all, x="city", y="net_gmv", color="city",
                   title="Net GMV by City (₹)", text_auto=".2s",
                   color_discrete_sequence=[NIGHT_BLUE, NIGHT_INDIGO, TEAL, DAY_AMBER])
        f.update_layout(showlegend=False, height=360, plot_bgcolor="#FFFFFF")
        st.plotly_chart(f, use_container_width=True)
    with c2:
        if not city_n.empty:
            city_n["color"] = np.where(city_n["night_cm_per_order"] < 0, RED, TEAL)
            f2 = go.Figure(go.Bar(
                x=city_n["city"], y=city_n["night_cm_per_order"],
                marker_color=city_n["color"],
                text=[f"₹{v:,.2f}" for v in city_n["night_cm_per_order"]],
                textposition="outside",
            ))
            f2.add_hline(y=0, line_color=NAVY)
            f2.update_layout(title="Night Contribution Margin per Order by City (₹)", height=360, plot_bgcolor="#FFFFFF")
            st.plotly_chart(f2, use_container_width=True)

    st.dataframe(city_all.merge(city_n, on="city", how="left").round(2), use_container_width=True, hide_index=True)

    st.markdown("#### Night-Enabled Store Order Density (Orders per Store-Night)")
    sc = data["store_cal"]
    sc_filt = sc[sc["city"].isin(sel_cities)] if sel_cities else sc
    fig_sc = px.box(sc_filt, x="city", y="night_orders", color="city",
                    title="Distribution of Night Orders per Store-Night (Breakeven requires higher density)",
                    color_discrete_sequence=[NIGHT_BLUE, NIGHT_INDIGO, TEAL, DAY_AMBER])
    fig_sc.update_layout(showlegend=False, height=330, plot_bgcolor="#FFFFFF")
    st.plotly_chart(fig_sc, use_container_width=True)

# ---------------------------------------------------------------------------
# PAGE 4: UNIT ECONOMICS
# ---------------------------------------------------------------------------
elif page.startswith("4."):
    st.subheader("Unit Economics Breakdown (Per Order & Total)")
    ue_cols = st.columns(5)
    ue_cols[0].metric("Avg Net Revenue", f"₹{df['net_revenue'].mean():,.2f}")
    ue_cols[1].metric("Avg Discount", f"₹{df['discount'].mean():,.2f}")
    ue_cols[2].metric("Avg Rider Cost", f"₹{df['rider_cost_per_order'].mean():,.2f}")
    ue_cols[3].metric("Avg Packaging Cost", f"₹{df['packaging_cost_per_order'].mean():,.2f}")
    ue_cols[4].metric("Avg Night Store Cost", f"₹{df['allocated_night_store_cost'].mean():,.2f}")

    # Waterfall chart for current filtered selection
    wf_labels = ["Goods Margin (22%)", "Delivery Fee", "Rider Cost", "Packaging Cost", "Night Store Fixed", "Contribution Margin"]
    wf_vals = [
        df["goods_margin"].mean(),
        df["delivery_fee"].mean(),
        -df["rider_cost_per_order"].mean(),
        -df["packaging_cost_per_order"].mean(),
        -df["allocated_night_store_cost"].mean(),
        df["contribution_margin"].mean(),
    ]
    fig_wf = go.Figure(go.Waterfall(
        orientation="v",
        measure=["relative", "relative", "relative", "relative", "relative", "total"],
        x=wf_labels,
        y=wf_vals,
        text=[f"₹{v:+,.2f}" for v in wf_vals],
        textposition="outside",
        increasing={"marker": {"color": TEAL}},
        decreasing={"marker": {"color": RED}},
        totals={"marker": {"color": NIGHT_BLUE}},
    ))
    fig_wf.update_layout(title="Average Per-Order Contribution Margin Waterfall (Filtered Selection)", height=400, plot_bgcolor="#FFFFFF")
    st.plotly_chart(fig_wf, use_container_width=True)

    hr_cm = df.groupby("order_hour_ist", as_index=False).agg(
        orders=("order_id", "count"),
        net_revenue=("net_revenue", "mean"),
        total_cost=("total_cost", "mean"),
        cm_per_order=("contribution_margin", "mean"),
    )
    fig_hcm = go.Figure()
    fig_hcm.add_trace(go.Bar(
        x=hr_cm["order_hour_ist"], y=hr_cm["cm_per_order"],
        marker_color=np.where(hr_cm["cm_per_order"] < 0, RED, TEAL),
        name="CM / Order (₹)",
    ))
    fig_hcm.add_hline(y=0, line_color=NAVY)
    fig_hcm.update_xaxes(dtick=1, title="Order Hour (IST)")
    fig_hcm.update_layout(title="Hourly Contribution Margin per Order (₹)", height=340, plot_bgcolor="#FFFFFF")
    st.plotly_chart(fig_hcm, use_container_width=True)

    ue_report = pd.read_csv(REPORTS_DIR / "unit_economics.csv")
    st.download_button(
        "Download Unit Economics Report CSV",
        ue_report.to_csv(index=False).encode("utf-8"),
        file_name="unit_economics.csv",
        mime="text/csv",
    )

# ---------------------------------------------------------------------------
# PAGE 5: CUSTOMER BEHAVIOR
# ---------------------------------------------------------------------------
elif page.startswith("5."):
    st.subheader("Customer Retention & Daytime Behavior")
    if len(night_df) > 0:
        nc = night_df.groupby("customer_id").size()
        k1, k2, k3 = st.columns(3)
        k1.metric("Unique Night Customers", f"{len(nc):,}")
        k2.metric("Repeat Night Customers (2+)", f"{int((nc >= 2).sum()):,}")
        k3.metric("Night Repeat Rate", f"{(nc >= 2).mean()*100:.2f}%")

        dist_df = nc.value_counts().sort_index().reset_index()
        dist_df.columns = ["night_orders", "customers"]
        dist_df = dist_df[dist_df["night_orders"] <= 15]
        fig_d = px.bar(dist_df, x="night_orders", y="customers",
                       title="Distribution of Night Orders per Night Customer (Filtered)",
                       color_discrete_sequence=[NIGHT_INDIGO])
        fig_d.update_layout(height=340, plot_bgcolor="#FFFFFF")
        st.plotly_chart(fig_d, use_container_width=True)
    else:
        st.info("No night orders in the current filter selection.")

    st.markdown("#### Daytime Behavior: Night Customers vs Day-Only Customers (Observational)")
    beh = data["daytime_beh"]
    st.caption("⚠️ Observational comparison: heavy buyers self-select into night ordering, so higher daytime spend is correlation, not proven causality.")
    st.dataframe(beh.round(2), use_container_width=True, hide_index=True)

    sub_b = beh[beh["scope"] == "Active Post-Launch Buyers Only"].melt(
        id_vars=["customer_segment"],
        value_vars=["avg_pre_day_orders", "avg_post_day_orders", "avg_total_post_orders"],
        var_name="metric", value_name="avg_orders",
    )
    sub_b["metric"] = sub_b["metric"].map({
        "avg_pre_day_orders": "Pre-Launch Day Orders (W1–W8)",
        "avg_post_day_orders": "Post-Launch Day Orders (W9–W16)",
        "avg_total_post_orders": "Total Post-Launch Orders",
    })
    fig_b = px.bar(sub_b, x="metric", y="avg_orders", color="customer_segment", barmode="group",
                   color_discrete_sequence=[DAY_AMBER, NIGHT_INDIGO],
                   title="Average Order Frequency: Active Night vs Day-Only Buyers")
    fig_b.update_layout(height=360, plot_bgcolor="#FFFFFF", legend_title_text="")
    st.plotly_chart(fig_b, use_container_width=True)

# ---------------------------------------------------------------------------
# PAGE 6: EXPERIMENT ANALYSIS
# ---------------------------------------------------------------------------
elif page.startswith("6."):
    st.subheader("A/B Experiment Analysis: Free Delivery vs Control")
    st.caption("All primary metrics use the **42,000 assigned users** as the denominator (`free_delivery`: 21,098 | `control`: 20,902).")

    exp_m = data["exp_metrics"]
    exp_bal = data["exp_bal"]
    exp_wk = data["exp_weekly"]
    exp_lift = data["exp_lift"]
    trend = data["exp_json"]["weekly_trend_summary"]

    row_q12 = exp_m[exp_m["metric"] == "Night Orders per Assigned User"].iloc[0]
    row_cm = exp_m[exp_m["metric"] == "Night CM per Assigned User"].iloc[0]
    row_conv = exp_m[exp_m["metric"] == "Night Buyer Conversion Rate"].iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Orders / User Lift", f"{row_q12['rel_lift_pct']:+.2f}%", f"p = {row_q12['p_value']:.2e}")
    k2.metric("Conversion Rate Lift", f"{row_conv['rel_lift_pct']:+.2f}%", f"{row_conv['treatment']:.2f}% vs {row_conv['control']:.2f}%")
    k3.metric("Night CM / Assigned User", f"₹{row_cm['treatment']:.2f} vs ₹{row_cm['control']:.2f}", f"Δ ₹{row_cm['abs_diff']:+.2f} / user")
    k4.metric("Novelty Trend (Slope)", f"{trend['lift_slope_pct_pts_per_week']:+.2f} pp/wk", f"p = {trend['lift_trend_p_value']:.4f}")

    st.markdown("##### 1. Randomization & Pre-Experiment Balance Checks")
    st.dataframe(exp_bal, use_container_width=True, hide_index=True)

    st.markdown("##### 2. Treatment vs Control Results (with 95% CIs & P-Values)")
    st.dataframe(exp_m, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        f1 = px.line(exp_wk, x="order_week", y="orders_per_user", color="experiment_group", markers=True,
                     color_discrete_map={"free_delivery": NIGHT_INDIGO, "control": SLATE},
                     title="Weekly Night Orders per Assigned User")
        f1.update_xaxes(dtick=1, title="Week")
        f1.update_layout(height=350, plot_bgcolor="#FFFFFF", legend_title_text="")
        st.plotly_chart(f1, use_container_width=True)
    with c2:
        f2 = px.bar(exp_lift, x="order_week", y="lift_pct", title="Weekly Relative % Lift (Treatment vs Control)",
                    color_discrete_sequence=[TEAL], text_auto=".1f")
        f2.add_hline(y=0, line_color=NAVY)
        f2.update_xaxes(dtick=1, title="Week")
        f2.update_layout(height=350, plot_bgcolor="#FFFFFF")
        st.plotly_chart(f2, use_container_width=True)

    st.download_button(
        "Download Experiment Metrics CSV",
        exp_m.to_csv(index=False).encode("utf-8"),
        file_name="experiment_metrics.csv",
        mime="text/csv",
    )

# ---------------------------------------------------------------------------
# PAGE 7: FORECASTING
# ---------------------------------------------------------------------------
elif page.startswith("7."):
    st.subheader("Four-Week Night Demand Forecast (Weeks 17–20)")
    fc_hist = data["fc_hist"]
    fc_next = data["fc_next"]
    fc_comp = data["fc_comp"]
    fc_json = data["fc_json"]

    st.success(f"**Selected Model:** {fc_json['selected_model']} • **Validation Split:** {fc_json['validation_split']}")

    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(
        x=fc_hist["week_start_date"], y=fc_hist["night_orders"],
        mode="lines+markers", name="Actual Night Orders", line=dict(color=NIGHT_BLUE, width=3),
    ))
    conn_d = [fc_hist["week_start_date"].iloc[-1]] + fc_next["week_start_date"].tolist()
    conn_y = [fc_hist["night_orders"].iloc[-1]] + fc_next["forecast_best"].tolist()
    fig_fc.add_trace(go.Scatter(
        x=conn_d, y=conn_y, mode="lines+markers", name="Forecast (Best Model)",
        line=dict(color=TEAL, width=3, dash="dash"),
    ))
    fig_fc.add_trace(go.Scatter(
        x=fc_next["week_start_date"].tolist() + fc_next["week_start_date"].tolist()[::-1],
        y=fc_next["upper_95"].tolist() + fc_next["lower_95"].tolist()[::-1],
        fill="toself", fillcolor="rgba(13,148,136,0.18)", line=dict(color="rgba(0,0,0,0)"),
        name="95% Prediction Interval",
    ))
    fig_fc.update_layout(title="Weekly Night Orders: Actuals (W9–W16) & 4-Week Forecast (W17–W20)", height=400, plot_bgcolor="#FFFFFF")
    st.plotly_chart(fig_fc, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Model Accuracy (Time-Based Holdout W15–W16)")
        st.dataframe(fc_comp, use_container_width=True, hide_index=True)
    with c2:
        st.markdown("##### Next 4 Weeks Forecast Table")
        st.dataframe(fc_next[["order_week", "week_start_date", "forecast_best", "lower_95", "upper_95"]], use_container_width=True, hide_index=True)

    st.markdown("##### Limitations")
    for lim in fc_json["limitations"]:
        st.markdown(f"- {lim}")

# ---------------------------------------------------------------------------
# PAGE 8: DATA QUALITY
# ---------------------------------------------------------------------------
elif page.startswith("8."):
    st.subheader("Data Quality & Cleaning Audit Trail")
    aj = data["audit_json"]
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Raw Order Rows", f"{aj['raw_order_rows']:,}")
    k2.metric("Duplicates Removed", f"{aj['duplicate_order_id_rows_removed']:,}")
    k3.metric("Raw UTC Rows", f"{aj['raw_utc_rows']:,}")
    k4.metric("Test Orders Removed", f"{aj['test_orders_removed']:,}")
    k5.metric("Clean Delivered Orders", f"{aj['cleaned_delivered_orders']:,}")

    st.dataframe(data["dq"], use_container_width=True, hide_index=True)

    st.info(
        "**Two Subtle Real-World Bugs Caught & Fixed:**  \n"
        "1. **Cross-System Duplicates:** Exact full-row deduplication catches only **1,133** duplicates — "
        "**2,569** more share the same `order_id` across `app` (IST) and `legacy_pos` (UTC) with different formatting/city spelling (**3,702 total**).  \n"
        "2. **+6-Hour Delayed Refund Timestamps:** All **10,005** refunds are stamped exactly 360 minutes after their parent order, "
        "causing **4,303** refunds to cross the night/day boundary. Joining refunds strictly on `order_id` prevented massive misclassification."
    )

    st.download_button(
        "Download Data Quality Report CSV",
        data["dq"].to_csv(index=False).encode("utf-8"),
        file_name="data_quality_report.csv",
        mime="text/csv",
    )

# ---------------------------------------------------------------------------
# PAGE 9: 12 BUSINESS QUESTIONS
# ---------------------------------------------------------------------------
elif page.startswith("9."):
    st.subheader("All 12 Business Questions (SQL ↔ Python Verified)")
    biz = data["biz"]
    for _, row in biz.iterrows():
        with st.expander(f"**{row['question_no']}** — {row['business_question']}  |  ✅ `{row['final_answer']}`"):
            st.write(f"**Business Interpretation:** {row['business_interpretation']}")
            st.code(row["sql_query"], language="sql")
            st.caption(f"SQL vs Python cross-check: **{row['sql_vs_python_check']}**")

    st.download_button(
        "Download All 12 Answers CSV",
        biz.to_csv(index=False).encode("utf-8"),
        file_name="business_answers.csv",
        mime="text/csv",
    )

# ---------------------------------------------------------------------------
# PAGE 10: ASK THE DATA (SAFE TEMPLATES)
# ---------------------------------------------------------------------------
elif page.startswith("10."):
    st.subheader("Ask the Data (Safe Validated SQL Templates)")
    st.caption("Queries execute strictly through predefined, audited DuckDB SQL templates — never unrestricted LLM-generated SQL.")

    st.markdown("**Try one of these questions:**")
    pills = [
        "Which city has the worst night margin?",
        "Compare night vs day",
        "Rank net GMV by city",
        "What is the free delivery experiment lift?",
        "What is the night repeat rate?",
        "Show hourly volume and margin",
        "Show data quality summary",
        "Show promo code usage",
    ]
    user_q = st.text_input("Ask a business question:", value=pills[0])
    if st.button("Run Safe Query", type="primary") or user_q:
        res = answer_question(user_q)
        if res["matched"]:
            st.success(f"**Matched Template:** {res['title']} — {res['description']}")
            st.dataframe(res["data"], use_container_width=True, hide_index=True)
            with st.expander("View Audited DuckDB SQL"):
                st.code(res["sql"], language="sql")
        else:
            st.warning(res["message"])
            st.write("Available templates:", ", ".join(res["suggestions"]))
