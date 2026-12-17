import streamlit as st

DAGSHUB_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@500;600;700;800&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@500&display=swap');

:root {
    --bg-page: #090A10;
    --bg-card: #121420;
    --bg-card-hover: #171A2A;
    --border: #23273A;
    --text-primary: #F8FAFC;
    --text-secondary: #CBD5E1;
    --text-muted: #94A3B8;
    --indigo: #6366F1;
    --pink: #EC4899;
    --violet: #A855F7;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    color: var(--text-primary);
}

.stApp {
    background:
        radial-gradient(circle at 8% 8%, rgba(245, 158, 11, 0.10), transparent 32%),
        radial-gradient(circle at 88% 12%, rgba(168, 85, 247, 0.11), transparent 34%),
        var(--bg-page);
}

section[data-testid="stSidebar"] {
    background-color: #0D0F18 !important;
    border-right: 1px solid var(--border);
}

section[data-testid="stSidebar"] * {
    color: #E2E8F0 !important;
}

h1, h2, h3, h4, .page-title {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    color: var(--text-primary) !important;
    letter-spacing: -0.02em;
}

@keyframes smoothFadeIn {
    from { opacity: 0; transform: translateY(12px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes subtlePulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.45; }
}

.fade-in { animation: smoothFadeIn 0.45s cubic-bezier(0.16, 1, 0.3, 1) both; }
.d1 { animation-delay: 0.04s; }
.d2 { animation-delay: 0.09s; }
.d3 { animation-delay: 0.14s; }
.d4 { animation-delay: 0.19s; }

.top-header {
    background: linear-gradient(135deg, rgba(18, 20, 32, 0.96), rgba(23, 26, 42, 0.88));
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.4rem 1.7rem;
    margin-bottom: 1.25rem;
}

.grad-accent {
    background: linear-gradient(90deg, #C084FC 0%, #F472B6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.status-chip {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: 0.74rem;
    font-weight: 600;
    color: #C7D2FE;
    background: rgba(99, 102, 241, 0.15);
    border: 1px solid rgba(99, 102, 241, 0.35);
    border-radius: 999px;
    padding: 3px 11px;
    margin-bottom: 0.6rem;
}

.status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #818CF8;
    animation: subtlePulse 2.2s ease-in-out infinite;
}

.metric-box {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.05rem 1.2rem;
    transition: transform 0.2s ease, border-color 0.2s ease, background-color 0.2s ease;
    height: 100%;
}

.metric-box:hover {
    transform: translateY(-3px);
    background: var(--bg-card-hover);
    border-color: rgba(99, 102, 241, 0.55);
}

.metric-label {
    font-size: 0.78rem;
    font-weight: 500;
    color: var(--text-muted);
    margin-bottom: 0.35rem;
}

.metric-num {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.8rem;
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1.15;
}

.metric-note {
    font-size: 0.78rem;
    color: var(--text-secondary);
    margin-top: 0.4rem;
}

.queue-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-left: 3px solid var(--indigo);
    border-radius: 10px;
    padding: 0.9rem 1.15rem;
    margin-bottom: 0.65rem;
    color: var(--text-primary);
    transition: transform 0.18s ease, border-color 0.18s ease;
}

.queue-card:hover {
    transform: translateX(3px);
    border-color: rgba(99, 102, 241, 0.5);
}

.pill {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    margin-left: 8px;
}

.mono {
    font-family: 'JetBrains Mono', monospace;
    color: #F8FAFC;
}

[data-testid="stPlotlyChart"],
[data-testid="stPlotlyChart"] > div {
    width: 100% !important;
}
</style>
"""


def inject_theme():
    """Apply DagsHub-inspired dark minimalist theme and smooth animations."""
    st.markdown(DAGSHUB_CSS, unsafe_allow_html=True)


def render_header(title, subtitle, status_text):
    """Render clean DagsHub-style header with subtle gradient highlight on last 2 words."""
    words = title.split(" ")
    if len(words) > 2:
        lead = " ".join(words[:-2])
        tail = " ".join(words[-2:])
        title_html = f'{lead} <span class="grad-accent">{tail}</span>'
    else:
        title_html = f'<span class="grad-accent">{title}</span>'

    st.markdown(
        f"""
        <div class="top-header fade-in">
            <div class="status-chip"><span class="status-dot"></span>{status_text}</div>
            <div class="page-title" style="font-size:1.7rem; font-weight:700;">{title_html}</div>
            <div style="color:#CBD5E1; font-size:0.92rem; margin-top:0.25rem;">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric(label, value, note, delay=1):
    """Render a crisp dark KPI card."""
    st.markdown(
        f"""
        <div class="metric-box fade-in d{delay}">
            <div class="metric-label">{label}</div>
            <div class="metric-num">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
