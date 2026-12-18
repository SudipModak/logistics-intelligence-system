import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src.explainability.decision_engine import RTO_HIGH_TH, SLA_HIGH_TH
from src.ui.charts import (
    PALETTE,
    chart_carrier_delays,
    chart_cost_per_order,
    chart_hub_service,
    chart_monthly_sla_rto,
    chart_simple_gauge,
    chart_single_drivers,
    chart_top_drivers,
)
from src.ui.data_service import (
    load_historical_analytics,
    load_live_queue,
    load_test_diagnostics,
    score_single_shipment,
)
from src.ui.styles import inject_theme, render_header, render_metric

st.set_page_config(
    page_title="Logistics Control Tower",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme()


@st.fragment(run_every="5m")
def _auto_refresh_watcher():
    """Silently trigger queue refresh every 5 minutes when auto-refresh is enabled."""
    if st.session_state.get("auto_refresh", False):
        if st.session_state.get("_watcher_armed", False):
            load_live_queue.clear()
            st.rerun()
        st.session_state["_watcher_armed"] = True
    else:
        st.session_state["_watcher_armed"] = False


queue_df, data_source = load_live_queue()
hist = load_historical_analytics()

with st.sidebar:
    st.markdown("### Logistics Intelligence")
    st.caption("Pre-dispatch delay & return risk")
    page = st.radio(
        "Navigation",
        ["Overview", "Action Queue", "Risk Simulator", "Drivers & Costs"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption(f"Data Source: **{data_source}**")
    st.caption(f"Last Synced: {datetime.now().strftime('%H:%M:%S')}")
    if st.button("Refresh Queue", width="stretch"):
        load_live_queue.clear()
        st.rerun()
    st.toggle("Auto-refresh every 5 min", key="auto_refresh", value=False)
    _auto_refresh_watcher()
    st.divider()
    st.caption(
        f"Historical rates come from Jan 2025 – Nov 2026 closed orders. "
        f"Live predictions cover {len(queue_df):,} open shipments."
    )


def clean_display_text(text):
    """Fix minor raw-column spelling artifacts for clean UI display."""
    return str(text).replace("processecing", "processing").replace("Processecing", "Processing")


def priority_pill(priority):
    colors = {
        "Critical": ("rgba(244, 63, 94, 0.18)", "#FDA4AF"),
        "High": ("rgba(245, 158, 11, 0.18)", "#FCD34D"),
        "Medium": ("rgba(99, 102, 241, 0.18)", "#C7D2FE"),
        "Low": ("rgba(16, 185, 129, 0.18)", "#6EE7B7"),
    }
    bg, fg = colors.get(priority, ("#1E293B", "#CBD5E1"))
    return f'<span class="pill" style="background:{bg}; color:{fg};">{priority}</span>'


if page == "Overview":
    render_header(
        "Logistics Control Tower",
        "Spot orders likely to be delayed or returned before they leave the warehouse.",
        f"Active Queue: {len(queue_df):,} Open Orders",
    )

    urgent = queue_df[queue_df["priority"].isin(["Critical", "High"])]
    total_exp = queue_df["total_expected_loss_inr"].sum()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric("Open Orders Checked", f"{len(queue_df):,}", "Awaiting or in transit", 1)
    with c2:
        render_metric(
            "Urgent Action Needed",
            f"{len(urgent):,}",
            f"Critical: {(queue_df['priority']=='Critical').sum()} | High: {(queue_df['priority']=='High').sum()}",
            2,
        )
    with c3:
        render_metric("Avg Late Delivery Rate", f"{hist['sla_base_pct']:.1f}%", f"Across {hist['sla_count']:,} past deliveries", 3)
    with c4:
        render_metric("Estimated Open Risk", f"₹{total_exp:,.0f}", f"Avg historical return rate: {hist['rto_base_pct']:.1f}%", 4)

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            chart_monthly_sla_rto(hist["monthly"]),
            width="stretch",
            theme=None,
            key="ov_monthly",
            alt="Monthly late delivery and return trend rates",
        )
    with col2:
        st.plotly_chart(
            chart_carrier_delays(hist["carrier_summary"]),
            width="stretch",
            theme=None,
            key="ov_carrier",
            alt="Late delivery rates across courier partners",
        )

    st.markdown("#### Top 5 Orders Needing Action Today")
    border_colors = {
        "Critical": "#F43F5E",
        "High": "#F59E0B",
        "Medium": "#6366F1",
        "Low": "#10B981",
    }
    for _, row in queue_df.head(5).iterrows():
        border = border_colors.get(row["priority"], "#6366F1")
        st.markdown(
            f"""
            <div class="queue-card fade-in" style="border-left-color:{border};">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <strong class="mono">{row['shipment_id']}</strong>
                        {priority_pill(row['priority'])}
                        <span style="color:#94A3B8; font-size:0.85rem; margin-left:10px;">
                            {row['carrier_id']} | {row['hub_city']} | {row['payment_mode']}
                        </span>
                    </div>
                    <div class="mono" style="font-size:0.85rem; color:#C7D2FE;">
                        Delay {row['p_sla']*100:.0f}% | Return {row['p_rto']*100:.1f}% | Risk ₹{row['total_expected_loss_inr']:.0f}
                    </div>
                </div>
                <div style="margin-top:0.4rem; font-size:0.9rem; color:#F8FAFC;">
                    <strong>Next Step ({row['owner']}):</strong> {clean_display_text(row['recommended_action'])}
                </div>
                <div style="margin-top:0.2rem; font-size:0.82rem; color:#94A3B8;">
                    <strong>Delay:</strong> {clean_display_text(row['sla_reasons'])} &nbsp;|&nbsp;
                    <strong>Return:</strong> {clean_display_text(row['rto_reasons'])}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


elif page == "Action Queue":
    render_header(
        "Prioritised Action Queue",
        "Filter open shipments by risk level, courier, or payment method and see the exact next step.",
        f"{len(queue_df):,} Total Open Orders",
    )

    f1, f2, f3 = st.columns([1.4, 1, 1])
    with f1:
        sel_prio = st.pills(
            "Priority Level",
            ["Critical", "High", "Medium", "Low"],
            selection_mode="multi",
            default=["Critical", "High"],
        )
    sel_car = f2.multiselect("Courier Partner", sorted(queue_df["carrier_id"].unique()))
    sel_pay = f3.multiselect("Payment Method", sorted(queue_df["payment_mode"].unique()))

    view = queue_df[queue_df["priority"].isin(sel_prio)] if sel_prio else queue_df.iloc[0:0]
    if sel_car:
        view = view[view["carrier_id"].isin(sel_car)]
    if sel_pay:
        view = view[view["payment_mode"].isin(sel_pay)]

    display = view[[
        "shipment_id", "priority", "owner", "carrier_id", "hub_city", "payment_mode",
        "p_sla", "p_rto", "total_expected_loss_inr", "recommended_action",
    ]].copy()
    display["p_sla"] = (display["p_sla"] * 100).round(1)
    display["p_rto"] = (display["p_rto"] * 100).round(1)
    display["recommended_action"] = display["recommended_action"].map(clean_display_text)
    display = display.rename(columns={
        "shipment_id": "Shipment ID",
        "priority": "Priority",
        "owner": "Team",
        "carrier_id": "Courier",
        "hub_city": "Hub",
        "payment_mode": "Payment",
        "p_sla": "Delay %",
        "p_rto": "Return %",
        "total_expected_loss_inr": "Est. Risk",
        "recommended_action": "Recommended Action",
    })

    st.dataframe(
        display,
        width="stretch",
        hide_index=True,
        height=370,
        column_config={
            "Shipment ID": st.column_config.TextColumn(width="small"),
            "Priority": st.column_config.TextColumn(width="small"),
            "Team": st.column_config.TextColumn(width="small"),
            "Courier": st.column_config.TextColumn(width="small"),
            "Hub": st.column_config.TextColumn(width="small"),
            "Payment": st.column_config.TextColumn(width="small"),
            "Delay %": st.column_config.NumberColumn(format="%.1f%%", width="small"),
            "Return %": st.column_config.NumberColumn(format="%.1f%%", width="small"),
            "Est. Risk": st.column_config.NumberColumn(format="₹%.2f", width="small"),
            "Recommended Action": st.column_config.TextColumn(width="large"),
        },
    )

    st.download_button(
        "Download Queue as CSV",
        display.to_csv(index=False).encode("utf-8"),
        "action_queue.csv",
        "text/csv",
    )

    if len(view) > 0:
        st.markdown("#### Quick Order Check")
        pick = st.selectbox("Choose a Shipment ID to inspect", view["shipment_id"].head(40).tolist())
        item = view[view["shipment_id"] == pick].iloc[0]
        a, b, c = st.columns([1, 1, 1.5])
        with a:
            render_metric("Late Delivery Chance", f"{item['p_sla']*100:.1f}%", "Predicted SLA breach probability", 1)
        with b:
            render_metric("Return (RTO) Chance", f"{item['p_rto']*100:.1f}%", "Predicted return-to-origin risk", 2)
        with c:
            render_metric("Assigned Team", item["owner"], f"Priority level: {item['priority']}", 3)
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        st.info(
            f"**Action:** {clean_display_text(item['recommended_action'])}  \n"
            f"**Delay Drivers:** {clean_display_text(item['sla_reasons'])}  \n"
            f"**Return Drivers:** {clean_display_text(item['rto_reasons'])}"
        )
    else:
        st.info("No shipments match your current filters. Select at least one priority level or clear courier/payment filters.")


elif page == "Risk Simulator":
    render_header(
        "Live Order Risk Simulator",
        "Change order details below to instantly see how delivery delay and return risk respond.",
        "Interactive What-If Tool",
    )

    carriers = sorted(queue_df["carrier_id"].unique())
    hubs = sorted(queue_df["origin_hub_id"].unique())

    with st.form("sim_form"):
        c1, c2, c3, c4 = st.columns(4)
        carrier = c1.selectbox("Courier Partner", carriers, index=min(7, len(carriers) - 1))
        hub = c2.selectbox("Origin Hub", hubs, index=min(10, len(hubs) - 1))
        service = c3.selectbox("Delivery Speed", ["Express", "Standard"])
        payment = c4.selectbox("Payment Method", ["COD", "Prepaid", "UPI", "Card"])

        c5, c6, c7, c8 = st.columns(4)
        promised_sla = c5.slider("Promised Delivery Window (hrs)", 24, 156, 24, 12)
        order_to_ship = c6.slider("Warehouse Dispatch Delay (hrs)", 2, 48, 22, 1)
        distance = c7.slider("Distance (km)", 15, 2500, 180, 15)
        prior_rto = c8.number_input("Customer Previous Returns", 0, 5, 1)

        st.form_submit_button("Check Order Risk", width="stretch")

    hub_info = hist["hub_lookup"].get(
        hub, {"hubtype": "Regional", "region_hub": "South", "daily_processecing_capacity": 45.0}
    )
    carrier_sla_rate = hist["carrier_sla_map"].get(carrier, 0.34)

    order_dt = "2026-12-10 08:00"
    ship_dt = (pd.Timestamp(order_dt) + pd.Timedelta(hours=int(order_to_ship))).strftime("%Y-%m-%d %H:%M")
    payload = {
        "shipment_id": "SIM_ORDER_01",
        "order_datetime": order_dt,
        "shipment_datetime": ship_dt,
        "carrier_id": carrier,
        "origin_hub_id": hub,
        "shipping_service": service,
        "payment_mode": payment,
        "order_channel": "Mobile App",
        "product_category": "Electronics",
        "order_priority": "High",
        "customer_type": "Individual",
        "city_tier": "Tier 1",
        "hubtype": hub_info["hubtype"],
        "region_hub": hub_info["region_hub"],
        "package_weight_kg": 2.5,
        "distance_km": float(distance),
        "promised_sla_hours": float(promised_sla),
        "order_value": 2400.0,
        "item_count": 2,
        "daily_processecing_capacity": float(hub_info["daily_processecing_capacity"]),
        "carrier_past_deliv_count": 1200,
        "carrier_past_sla_rate": float(carrier_sla_rate),
        "cust_prior_orders": int(prior_rto) + 1,
        "cust_prior_rto_count": int(prior_rto),
        "cust_has_prior_rto": int(prior_rto > 0),
        "hub_prior_shipments_today": 15,
    }

    res, sla_shap, rto_shap = score_single_shipment(payload)

    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(
            chart_simple_gauge(res["p_sla"], "Late Delivery Risk", SLA_HIGH_TH, 100),
            width="stretch",
            theme=None,
            key="sim_gauge_sla",
            alt="Gauge showing predicted late delivery risk",
        )
    with g2:
        st.plotly_chart(
            chart_simple_gauge(res["p_rto"], "Return (RTO) Risk", RTO_HIGH_TH, 15),
            width="stretch",
            theme=None,
            key="sim_gauge_rto",
            alt="Gauge showing predicted return risk",
        )

    st.markdown(
        f"""
        <div class="metric-box fade-in" style="margin-top:0.4rem; margin-bottom:0.8rem;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                <div>
                    <div class="metric-label">Recommended Decision</div>
                    <div class="metric-num" style="font-size:1.25rem;">{res['priority']} Priority — {res['owner']}</div>
                </div>
                <div class="mono" style="font-size:0.9rem; color:#C7D2FE;">
                    Estimated Risk Cost: <strong>₹{res['total_expected_loss_inr']:.2f}</strong>
                    (Delay ₹{res['expected_sla_loss_inr']:.2f} + Return ₹{res['expected_rto_loss_inr']:.2f})
                </div>
            </div>
            <div style="margin-top:0.55rem; font-size:0.95rem; color:#F8FAFC;">{clean_display_text(res['recommended_action'])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    d1, d2 = st.columns(2)
    with d1:
        st.plotly_chart(
            chart_single_drivers(sla_shap, "What Drove Late Delivery Risk"),
            width="stretch",
            theme=None,
            key="sim_drv_sla",
            alt="Top features increasing or lowering late delivery risk for this order",
        )
    with d2:
        st.plotly_chart(
            chart_single_drivers(rto_shap, "What Drove Return Risk"),
            width="stretch",
            theme=None,
            key="sim_drv_rto",
            alt="Top features increasing or lowering return risk for this order",
        )


else:
    render_header(
        "Key Risk Drivers & Cost Impact",
        "Understand why delays happen across hubs and how much each failed outcome costs the business.",
        "Historical Analysis & Financials",
    )

    diag = load_test_diagnostics()

    k1, k2, k3 = st.columns(3)
    with k1:
        render_metric("Delivered On-Time Cost", "₹251.94", "Gross cost (-₹210.64 net after ₹41.30 rev)", 1)
    with k2:
        render_metric("Late Delivery Extra Loss", "+₹42.06", "Net margin drop vs On-Time (₹44.66 avg penalty)", 2)
    with k3:
        render_metric("Return (RTO) Extra Loss", "+₹226.29", "₹436.93 net burn (~5.4x late delivery loss)", 3)

    st.caption(
        "Cost reconciliation note: ₹251.94 is gross fulfillment cost; after ₹41.30 avg shipping revenue, On-Time net margin is -₹210.64. "
        "RTO earns ₹0.00 shipping revenue and burns ₹436.93, creating an incremental net loss of ₹436.93 − ₹210.64 = +₹226.29."
    )

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            chart_cost_per_order(hist["fin_summary"]),
            width="stretch",
            theme=None,
            key="drv_cost",
            alt="Average logistics cost breakdown across delivery outcomes",
        )
    with c2:
        st.plotly_chart(
            chart_hub_service(hist["hub_heatmap"]),
            width="stretch",
            theme=None,
            key="drv_hub",
            alt="Delay rate heatmap by hub city and service level",
        )

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(
            chart_top_drivers(diag["sla_imp"], "Top Factors Driving Late Deliveries", PALETTE["indigo"]),
            width="stretch",
            theme=None,
            key="drv_top_sla",
            alt="Top global features driving late delivery predictions",
        )
    with c4:
        st.plotly_chart(
            chart_top_drivers(diag["rto_imp"], "Top Factors Driving Returns (RTO)", PALETTE["pink"]),
            width="stretch",
            theme=None,
            key="drv_top_rto",
            alt="Top global features driving return predictions",
        )
