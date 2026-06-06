import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from streamlit_viz.copy import (
    CHART_AREA_CURVE,
    CHART_DISTRICT_COMPARE,
    CHART_MAPE,
    CHART_MAPE_FOOTNOTE,
    CHART_PREDICTION,
    CHART_R2,
    CHART_R2_FOOTNOTE,
    CHART_SCENARIO_COMPARE,
    LABEL_ENSEMBLE,
    LABEL_PROXY,
)
from streamlit_viz.formatters import format_vnd_compact, format_vnd_per_m2
from streamlit_viz.ui_options import display_label

MODEL_COLORS = {
    "LightGBM": "#059669",
    "XGBoost": "#2563eb",
    "CatBoost": "#d97706",
}

MODEL_KEYS = ["lightgbm", "xgboost", "catboost"]
MODEL_NAMES = ["LightGBM", "XGBoost", "CatBoost"]

CHART_LAYOUT = dict(
    template="plotly_white",
    font=dict(family="Segoe UI, sans-serif", size=13, color="#0f172a"),
    margin=dict(l=44, r=36, t=54, b=44),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    paper_bgcolor="#ffffff",
    plot_bgcolor="#ffffff",
)


def _padded_range(values: list[float], min_span_ratio: float = 0.25) -> tuple[float, float]:
    vmin, vmax = min(values), max(values)
    if abs(vmax - vmin) < max(abs(vmin) * 0.01, 1_000_000):
        half = max(abs(vmin) * min_span_ratio, 5_000_000_000)
        return vmin - half, vmax + half
    pad = (vmax - vmin) * 0.12
    return vmin - pad, vmax + pad


def configure_vnd_axis(
    fig: go.Figure,
    values: list[float],
    *,
    axis: str = "y",
    title: str = "Giá (VND)",
    n_ticks: int = 5,
) -> None:
    lo, hi = _padded_range(values)
    ticks = np.linspace(lo, hi, n_ticks)
    kwargs = dict(
        title_text=title,
        range=[lo, hi],
        tickmode="array",
        tickvals=ticks.tolist(),
        ticktext=[format_vnd_compact(float(t)) for t in ticks],
    )
    if axis == "y":
        fig.update_yaxes(**kwargs)
    else:
        fig.update_xaxes(**kwargs)


def apply_chart_style(fig: go.Figure, title: str, height: int, footnote: str = "") -> go.Figure:
    annotations = []
    if footnote:
        annotations.append(
            dict(
                text=footnote,
                xref="paper",
                yref="paper",
                x=0,
                y=-0.22,
                showarrow=False,
                font=dict(size=11, color="#64748b"),
            )
        )
    fig.update_layout(**CHART_LAYOUT, title=title, height=height, annotations=annotations)
    fig.update_xaxes(showgrid=True, gridcolor="#e2e8f0", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#e2e8f0", zeroline=False)
    return fig


def build_prediction_figure(prediction: dict, market_context: dict, area_m2: float) -> go.Figure:
    prices = [prediction["model_predictions"][k] for k in MODEL_KEYS]
    prices_m2 = [p / area_m2 for p in prices]
    weights = [prediction["weights"][k] for k in MODEL_KEYS]
    ensemble = prediction["predicted_price_vnd"]
    ensemble_m2 = ensemble / area_m2
    low_m2 = prediction["price_range"]["low"] / area_m2
    high_m2 = prediction["price_range"]["high"] / area_m2
    median_m2 = market_context["district_median_price"] / area_m2
    type_median_m2 = market_context["district_type_median_price"] / area_m2

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=MODEL_NAMES,
            y=prices_m2,
            name="Giá/m²",
            marker_color=[MODEL_COLORS[m] for m in MODEL_NAMES],
            text=[format_vnd_per_m2(p, area_m2) for p in prices],
            textposition="outside",
            hovertemplate="%{x}<br>%{customdata[0]}<br>Tổng: %{customdata[1]}<extra></extra>",
            customdata=list(zip([format_vnd_per_m2(p, area_m2) for p in prices], [format_vnd_compact(p) for p in prices])),
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=MODEL_NAMES,
            y=weights,
            name="Trọng số",
            mode="lines+markers",
            line=dict(color="#7c3aed", width=2),
            marker=dict(size=9, color="#7c3aed"),
            hovertemplate="%{x}<br>Trọng số: %{y:.1%}<extra></extra>",
        ),
        secondary_y=True,
    )
    fig.add_hline(
        y=ensemble_m2,
        line_dash="dash",
        line_color="#dc2626",
        line_width=2,
        annotation_text=f"Ensemble: {format_vnd_per_m2(ensemble, area_m2)}",
        annotation_position="top left",
        secondary_y=False,
    )
    ref_m2 = type_median_m2 if abs(type_median_m2 - median_m2) / max(median_m2, 1) > 0.05 else median_m2
    ref_label = "Quận + loại" if ref_m2 == type_median_m2 else "Quận"
    fig.add_hline(
        y=ref_m2,
        line_dash="dot",
        line_color="#64748b",
        line_width=1.5,
        annotation_text=f"TB {ref_label}: {ref_m2 / 1_000_000:.1f} triệu/m²",
        annotation_position="bottom left",
        secondary_y=False,
    )
    fig.add_annotation(
        text=f"Phân kỳ model: {low_m2 / 1_000_000:.1f}–{high_m2 / 1_000_000:.1f} triệu/m²",
        xref="paper",
        yref="paper",
        x=0.5,
        y=1.12,
        showarrow=False,
        font=dict(size=12, color="#64748b"),
    )
    fig.update_yaxes(title_text="Giá/m² (VND)", secondary_y=False, tickformat="~s")
    fig.update_yaxes(title_text="Trọng số", secondary_y=True, range=[0, 1], tickformat=".0%")
    fig.update_layout(**CHART_LAYOUT, title=CHART_PREDICTION, height=420, barmode="group")
    return fig


def build_r2_figure(results: dict) -> go.Figure:
    model_defs = [("lgb", "LightGBM"), ("xgb", "XGBoost"), ("cat", "CatBoost")]
    if "ensemble" in results:
        model_defs.append(("ensemble", LABEL_ENSEMBLE))
    if "proxy_weighted" in results:
        model_defs.append(("proxy_weighted", LABEL_PROXY))
    names = [m[1] for m in model_defs]
    r2_values = [results[m[0]]["test_r2"] for m in model_defs]
    colors = ["#2563eb" if name in {LABEL_ENSEMBLE, LABEL_PROXY} else "#64748b" for name in names]
    fig = go.Figure(go.Bar(x=r2_values, y=names, orientation="h", marker_color=colors, text=[f"{v:.3f}" for v in r2_values], textposition="outside"))
    fig.add_vline(x=0.8, line_dash="dash", line_color="#64748b", annotation_text="Ngưỡng 0.80")
    apply_chart_style(fig, CHART_R2, 280, CHART_R2_FOOTNOTE if len(model_defs) > 3 else "")
    fig.update_xaxes(title="R²", range=[0, 1])
    return fig


def build_mape_figure(results: dict) -> go.Figure:
    model_defs = [("lgb", "LightGBM"), ("xgb", "XGBoost"), ("cat", "CatBoost")]
    if "ensemble" in results:
        model_defs.append(("ensemble", LABEL_ENSEMBLE))
    if "proxy_weighted" in results:
        model_defs.append(("proxy_weighted", LABEL_PROXY))
    names = [m[1] for m in model_defs]
    mape_values = [results[m[0]]["test_mape"] for m in model_defs]
    colors = ["#2563eb" if name in {LABEL_ENSEMBLE, LABEL_PROXY} else "#64748b" for name in names]
    fig = go.Figure(go.Bar(x=mape_values, y=names, orientation="h", marker_color=colors, text=[f"{v:.1f}%" for v in mape_values], textposition="outside"))
    apply_chart_style(fig, CHART_MAPE, 280, CHART_MAPE_FOOTNOTE)
    fig.update_xaxes(title="MAPE (%)")
    return fig


def build_area_curve_figure(
    areas: list[float],
    prices: list[float],
    current_area: float,
    current_price: float,
    median_price: float,
) -> go.Figure:
    prices_m2 = [price / area for price, area in zip(prices, areas)]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=areas,
            y=prices_m2,
            mode="lines+markers",
            name="Giá/m² dự đoán",
            line=dict(color="#2563eb", width=2),
            marker=dict(size=6),
            hovertemplate="%{x} m²<br>%{customdata[0]}<br>Tổng: %{customdata[1]}<extra></extra>",
            customdata=list(zip([format_vnd_per_m2(p, a) for p, a in zip(prices, areas)], [format_vnd_compact(p) for p in prices])),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[current_area],
            y=[current_price / current_area],
            mode="markers",
            name="Tài sản hiện tại",
            marker=dict(size=14, color="#dc2626", symbol="diamond"),
            hovertemplate="%{x} m²<br>%{customdata}<extra></extra>",
            customdata=[format_vnd_per_m2(current_price, current_area)],
        )
    )
    fig.add_hline(y=median_price / current_area, line_dash="dot", line_color="#64748b", annotation_text="Tham chiếu quận")
    apply_chart_style(fig, CHART_AREA_CURVE, 400)
    fig.update_xaxes(title_text="Diện tích (m²)")
    fig.update_yaxes(title_text="Giá/m² (VND)", tickformat="~s")
    return fig


def build_district_compare_figure(districts: list[str], prices: list[float], area_m2: float, current_district: str | None = None) -> go.Figure:
    prices_m2 = [p / area_m2 for p in prices]
    pairs = sorted(zip(districts, prices, prices_m2), key=lambda item: item[2], reverse=True)
    sorted_districts = [display_label(d) for d, _, _ in pairs]
    sorted_prices = [p for _, p, _ in pairs]
    sorted_prices_m2 = [p2 for _, _, p2 in pairs]
    colors = ["#dc2626" if d == current_district else "#64748b" for d, _, _ in pairs]
    fig = go.Figure(
        go.Bar(
            x=sorted_districts,
            y=sorted_prices_m2,
            marker_color=colors,
            text=[format_vnd_per_m2(p, area_m2) for p in sorted_prices],
            textposition="outside",
            hovertemplate="%{x}<br>%{customdata[0]}<br>Tổng: %{customdata[1]}<extra></extra>",
            customdata=list(zip([format_vnd_per_m2(p, area_m2) for p in sorted_prices], [format_vnd_compact(p) for p in sorted_prices])),
        )
    )
    apply_chart_style(fig, CHART_DISTRICT_COMPARE, 400)
    fig.update_xaxes(title_text="Quận")
    fig.update_yaxes(title_text="Giá/m² dự đoán (VND)", tickformat="~s")
    return fig


def build_scenario_compare_figure(rows: list[dict]) -> go.Figure:
    sorted_rows = sorted(rows, key=lambda row: row["price_per_m2"], reverse=True)
    colors = ["#2563eb" if row.get("is_base") else "#64748b" for row in sorted_rows]
    fig = go.Figure(
        go.Bar(
            x=[row["name"] for row in sorted_rows],
            y=[row["price_per_m2"] for row in sorted_rows],
            marker_color=colors,
            text=[f"{row['price_per_m2'] / 1_000_000:.1f} triệu/m²" for row in sorted_rows],
            textposition="outside",
            hovertemplate="%{x}<br>%{text}<br>Tổng: %{customdata}<extra></extra>",
            customdata=[format_vnd_compact(row["price"]) for row in sorted_rows],
        )
    )
    apply_chart_style(fig, CHART_SCENARIO_COMPARE, 430)
    fig.update_xaxes(title_text="Kịch bản")
    fig.update_yaxes(title_text="Giá/m² (VND)", tickformat="~s")
    return fig
