import re

import plotly.express as px
import plotly.graph_objects as go

PALETTE = {
    "indigo": "#6366F1",
    "pink": "#EC4899",
    "violet": "#A855F7",
    "amber": "#F59E0B",
    "red": "#F43F5E",
    "green": "#10B981",
    "grid": "rgba(148, 163, 184, 0.14)",
}


def _clean_feature_name(raw_name):
    """Turn model/pipeline column names into clean human-readable labels."""
    text = str(raw_name).replace("num__", "").replace("cat__", "").strip()

    prefix_map = [
        ("city_tier_", "City Tier"),
        ("customer_type_", "Customer Type"),
        ("payment_mode_", "Payment Mode"),
        ("shipping_service_", "Service"),
        ("carrier_id_", "Carrier"),
        ("origin_hub_id_", "Origin Hub"),
        ("hubtype_", "Hub Type"),
        ("region_hub_", "Hub Region"),
        ("order_channel_", "Channel"),
        ("order_priority_", "Priority"),
        ("product_category_", "Category"),
    ]
    for prefix, label in prefix_map:
        if text.startswith(prefix):
            val = text[len(prefix) :].strip()
            if prefix == "city_tier_" and val.lower().startswith("tier "):
                return f"City Tier {val[5:].strip()}"
            return f"{label}: {val}"

    text = text.replace("_", " ").title()
    word_replacements = {
        r"\bProcessecing\b": "Processing",
        r"\bSla\b": "SLA",
        r"\bRto\b": "RTO",
        r"\bCod\b": "COD",
        r"\bUpi\b": "UPI",
        r"\bId\b": "ID",
        r"\bHrs\b": "Hours",
        r"\bDeliv\b": "Deliveries",
        r"\bCust\b": "Customer",
        r"\bHubtype\b": "Hub Type",
    }
    for pattern, repl in word_replacements.items():
        text = re.sub(pattern, repl, text)
    return text


def _clean_layout(fig, title, height=350, left_margin=32, right_margin=28, top_margin=54, bottom_margin=42):
    """Apply crisp DagsHub-style dark Plotly theme with generous auto-margins."""
    fig.update_layout(
        autosize=True,
        title=dict(text=title, font=dict(size=14, color="#F8FAFC", family="Plus Jakarta Sans"), x=0.02, y=0.95),
        paper_bgcolor="#121420",
        plot_bgcolor="#121420",
        font=dict(color="#E2E8F0", family="Inter", size=12),
        height=height,
        margin=dict(l=left_margin, r=right_margin, t=top_margin, b=bottom_margin),
        transition=dict(duration=500, easing="cubic-in-out"),
        hovermode="x unified",
    )
    fig.update_xaxes(
        automargin=True,
        gridcolor=PALETTE["grid"],
        linecolor="#23273A",
        tickfont=dict(color="#CBD5E1"),
        zeroline=False,
    )
    fig.update_yaxes(
        automargin=True,
        gridcolor=PALETTE["grid"],
        linecolor="#23273A",
        tickfont=dict(color="#CBD5E1"),
        zeroline=False,
    )
    return fig


def chart_monthly_sla_rto(monthly_df):
    """Clean trend chart showing late delivery % and return % with bottom legend."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=monthly_df["order_month"],
            y=monthly_df["sla_breach_pct"],
            mode="lines+markers",
            name="Late Delivery Rate (%)",
            line=dict(color=PALETTE["indigo"], width=2.8, shape="spline"),
            marker=dict(size=6, color="#E0E7FF"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=monthly_df["order_month"],
            y=monthly_df["rto_rate_pct"],
            mode="lines+markers",
            name="Return (RTO) Rate (%)",
            line=dict(color=PALETTE["pink"], width=2.8, shape="spline"),
            marker=dict(size=6, color="#FCE7F3"),
        )
    )
    fig.update_layout(
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.18,
            xanchor="center",
            x=0.5,
            font=dict(color="#E2E8F0", size=11),
        )
    )
    return _clean_layout(
        fig,
        "Monthly Late Delivery & Return Trends (%)",
        height=355,
        left_margin=46,
        top_margin=52,
        bottom_margin=64,
    )


def chart_carrier_delays(carrier_df):
    """Horizontal bar chart of late delivery % by courier with clean right margin."""
    df_sorted = carrier_df.sort_values("sla_breach_pct", ascending=True)
    max_val = float(df_sorted["sla_breach_pct"].max()) * 1.18
    fig = px.bar(
        df_sorted,
        x="sla_breach_pct",
        y="carrier_id",
        orientation="h",
        text="sla_breach_pct",
        color="sla_breach_pct",
        color_continuous_scale=["#4F46E5", "#A855F7", "#EC4899"],
        hover_data=["shipments", "rto_rate_pct"],
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside", textfont=dict(color="#F8FAFC"))
    fig.update_layout(
        coloraxis_showscale=False,
        xaxis_title="Late Delivery Rate (%)",
        yaxis_title="",
        xaxis=dict(range=[0, max_val]),
    )
    return _clean_layout(fig, "Late Delivery Rate by Courier Partner", height=355, left_margin=76, right_margin=48)


def chart_hub_service(hub_matrix):
    """Heatmap comparing Express vs Standard delays across hub cities."""
    fig = px.imshow(
        hub_matrix,
        text_auto=".1f",
        aspect="auto",
        color_continuous_scale=["#1E1B4B", "#6366F1", "#EC4899"],
    )
    fig.update_layout(
        coloraxis_colorbar=dict(title="Late %", tickfont=dict(color="#E2E8F0")),
        xaxis_title="",
        yaxis_title="",
    )
    return _clean_layout(fig, "Delay Rate (%) by Hub City & Service", height=380, left_margin=96, right_margin=36)


def chart_cost_per_order(fin_df):
    """Stacked cost breakdown showing why RTO costs ~5.4x more than a late delivery."""
    short_labels = {
        "Delivered (On-Time)": "On-Time",
        "Delivered (SLA Breach)": "Late (SLA)",
        "Returned (RTO)": "Returned (RTO)",
        "Cancelled": "Cancelled",
    }
    plot_df = fin_df.copy()
    plot_df.index = [short_labels.get(idx, idx) for idx in plot_df.index]

    fig = go.Figure()
    cols = {
        "forward_shipping_cost": ("Forward Shipping", "#6366F1"),
        "reverse_shipping_cost": ("Reverse Return", "#F43F5E"),
        "sla_penalty_amount": ("SLA Penalty", "#F59E0B"),
        "packaging_cost": ("Packaging", "#A855F7"),
        "cod_collection_fees": ("COD Fee", "#38BDF8"),
        "other_operational_cost": ("Other Ops", "#64748B"),
    }
    for col, (label, color) in cols.items():
        if col in plot_df.columns:
            fig.add_trace(go.Bar(name=label, x=plot_df.index, y=plot_df[col], marker_color=color))
    fig.update_layout(
        barmode="stack",
        yaxis_title="Avg Cost (INR)",
        xaxis=dict(tickangle=0),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.22,
            xanchor="center",
            x=0.5,
            font=dict(color="#E2E8F0", size=11),
        ),
    )
    return _clean_layout(
        fig,
        "Avg Logistics Cost Breakdown (INR)",
        height=380,
        left_margin=64,
        right_margin=24,
        bottom_margin=92,
    )


def chart_top_drivers(series, title, color):
    """Horizontal bar chart of top factors driving risk without label clipping."""
    s = series.sort_values(ascending=True)
    clean_names = [_clean_feature_name(n) for n in s.index]
    fig = px.bar(x=s.values, y=clean_names, orientation="h", color_discrete_sequence=[color])
    fig.update_layout(xaxis_title="Relative Impact", yaxis_title="")
    return _clean_layout(fig, title, height=360, left_margin=175, right_margin=28)


def chart_simple_gauge(prob, title, high_th, max_scale=100):
    """Dark indicator gauge for simulated shipment risk."""
    val = round(prob * 100, 1)
    effective_max = max(max_scale, int(((val * 1.25) // 5 + 1) * 5))
    color = PALETTE["red"] if prob >= high_th else PALETTE["indigo"]
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=val,
            number={"suffix": "%", "font": {"size": 28, "color": "#F8FAFC"}},
            title={"text": title, "font": {"size": 14, "color": "#E2E8F0"}},
            gauge={
                "axis": {"range": [0, effective_max], "tickcolor": "#94A3B8", "tickfont": {"color": "#CBD5E1", "size": 11}},
                "bar": {"color": color},
                "bgcolor": "#1E2235",
                "borderwidth": 0,
                "threshold": {"line": {"color": PALETTE["amber"], "width": 2.5}, "value": high_th * 100},
            },
        )
    )
    fig.update_layout(
        autosize=True,
        paper_bgcolor="#121420",
        height=245,
        margin=dict(l=40, r=40, t=52, b=16),
    )
    return fig


def chart_single_drivers(contrib_series, title):
    """Red/green bar chart showing what raised or lowered this order's risk."""
    s = contrib_series.sort_values(ascending=True)
    clean_names = [_clean_feature_name(n) for n in s.index]
    colors = [PALETTE["red"] if v > 0 else PALETTE["green"] for v in s.values]
    fig = go.Figure(go.Bar(x=s.values, y=clean_names, orientation="h", marker_color=colors))
    fig.update_layout(xaxis_title="Red = Increases Risk | Green = Lowers Risk", yaxis_title="")
    return _clean_layout(fig, title, height=340, left_margin=175, right_margin=28)
