import plotly.graph_objects as go
import streamlit as st

from real_estate_inference import label_encoders, mappings
from streamlit_viz.charts import apply_chart_style, configure_vnd_axis
from streamlit_viz.copy import CHART_DISTRICT_MEDIAN
from streamlit_viz.formatters import format_vnd_compact
from streamlit_viz.ui_options import display_label


@st.cache_data(show_spinner=False)
def _district_median_table() -> list[dict]:
    le = label_encoders["district_raw"]
    rows = []
    for district in le.classes_:
        encoded = str(int(le.transform([district])[0]))
        median = mappings["dist_median"].get(encoded)
        if median is None:
            continue
        rows.append({"district": str(district), "median_price": float(median)})
    return sorted(rows, key=lambda row: row["median_price"], reverse=True)


def build_district_median_bar_figure(current_district: str | None = None) -> go.Figure:
    rows = _district_median_table()
    districts = [row["district"] for row in rows]
    labels = [display_label(d) for d in districts]
    medians = [row["median_price"] for row in rows]

    fig = go.Figure(
        go.Bar(
            x=medians,
            y=labels,
            orientation="h",
            marker=dict(
                color=medians,
                colorscale=[[0, "#dbeafe"], [0.55, "#2563eb"], [1, "#0f172a"]],
                showscale=True,
                colorbar=dict(title="Giá TB"),
                line=dict(
                    color=["#dc2626" if d == current_district else "#64748b" for d in districts],
                    width=[3 if d == current_district else 0 for d in districts],
                ),
            ),
            text=[format_vnd_compact(v) for v in medians],
            textposition="outside",
            hovertemplate="%{y}<br>Giá TB train: %{customdata}<extra></extra>",
            customdata=[format_vnd_compact(v) for v in medians],
        )
    )
    apply_chart_style(fig, CHART_DISTRICT_MEDIAN, max(360, len(districts) * 28))
    configure_vnd_axis(fig, medians, axis="x", title="Giá trung vị quận (VND)")
    return fig
