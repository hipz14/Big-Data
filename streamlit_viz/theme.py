import streamlit as st

THEME_CSS = """
<style>
:root {
    --viz-ink: #0f172a;
    --viz-muted: #64748b;
    --viz-line: #e2e8f0;
    --viz-soft: #f8fafc;
    --viz-blue: #2563eb;
    --viz-green: #059669;
    --viz-red: #dc2626;
}
[data-testid="stSidebar"] {
    min-width: 230px;
}
.block-container {
    padding-top: 1.25rem;
    max-width: 1380px;
}
div[data-testid="stMetric"] {
    background: var(--viz-soft);
    border: 1px solid var(--viz-line);
    border-radius: 8px;
    padding: 0.7rem 0.85rem;
}
div[data-testid="stMetricLabel"] {
    color: var(--viz-muted);
}
.empty-state {
    padding: 1.5rem 0;
}
.empty-state-title {
    font-size: 1.05rem;
    font-weight: 650;
    color: var(--viz-ink);
    margin-bottom: 0.35rem;
}
.empty-state-body {
    color: var(--viz-muted);
    font-size: 0.92rem;
}
.rule-card {
    border: 1px solid var(--viz-line);
    border-radius: 8px;
    padding: 0.85rem 0.95rem;
    background: #ffffff;
    min-height: 116px;
}
.rule-title {
    font-weight: 650;
    color: var(--viz-ink);
    margin-bottom: 0.3rem;
}
.rule-body {
    color: var(--viz-muted);
    font-size: 0.92rem;
    line-height: 1.45;
}
.rule-positive {
    border-left: 4px solid var(--viz-green);
}
.rule-watch {
    border-left: 4px solid #d97706;
}
.rule-negative {
    border-left: 4px solid var(--viz-red);
}
</style>
"""


def inject_theme() -> None:
    st.markdown(THEME_CSS, unsafe_allow_html=True)


def render_empty_state(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="empty-state">
            <div class="empty-state-title">{title}</div>
            <div class="empty-state-body">{body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
