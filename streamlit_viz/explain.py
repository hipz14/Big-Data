import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from real_estate_inference import features_list, get_ensemble_weights, models, prepare_row
from streamlit_viz.charts import apply_chart_style
from streamlit_viz.copy import CHART_IMPORTANCE, CHART_SHAP_BAR, CHART_SHAP_WATERFALL, EXPLAIN_SHAP_NOTICE
from streamlit_viz.formatters import format_vnd_compact, format_vnd_delta

FEATURE_LABELS = {
    "area_m2": "Diện tích",
    "bedroom_count": "Số phòng ngủ",
    "bathroom_count": "Số phòng tắm",
    "floor_count": "Số tầng",
    "frontage_width": "Mặt tiền",
    "property_type_group": "Loại BĐS",
    "district_raw": "Quận",
    "seller_type": "Loại người bán",
    "furniture_level": "Nội thất",
    "direction": "Hướng",
    "car_access_type": "Lối vào ô tô",
    "district_tier": "Phân khúc quận",
    "has_red_pink_book": "Sổ đỏ/sổ hồng",
    "has_security_flag": "An ninh",
    "has_educated_community_flag": "Khu dân trí",
    "has_residential_area_flag": "Khu dân cư",
    "has_subdivision_flag": "Phân lô",
    "district_median_price": "Giá TB quận",
    "district_type_median_price": "Giá TB quận + loại",
    "district_price_rank": "Thứ hạng giá quận",
    "price_per_segment_median": "Tỷ lệ giá phân khúc",
    "area_x_floor": "Diện tích × tầng",
    "area_x_frontage": "Diện tích × mặt tiền",
    "bedroom_per_floor": "Phòng ngủ / tầng",
}

WATERFALL_TOP_N = 8
MODEL_NAMES = {"lgb": "LightGBM", "xgb": "XGBoost", "cat": "CatBoost"}


def render_shap_notice() -> None:
    with st.expander("Cách đọc biểu đồ SHAP", expanded=False):
        st.markdown(EXPLAIN_SHAP_NOTICE)


def _readable_label(feature: str) -> str:
    return FEATURE_LABELS.get(feature, feature)


def _flatten_shap(shap_values) -> np.ndarray:
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    if getattr(shap_values, "ndim", 1) > 1:
        shap_values = shap_values[0]
    return np.asarray(shap_values, dtype=float)


def _explainer_expected_value(explainer) -> float:
    expected = explainer.expected_value
    if isinstance(expected, (list, np.ndarray)):
        return float(expected[0])
    return float(expected)


def approximate_vnd_delta(log_pred: float, shap_val: float) -> float:
    return float(np.expm1(log_pred + shap_val) - np.expm1(log_pred))


def get_global_importance() -> pd.DataFrame:
    weights = get_ensemble_weights()
    combined = np.zeros(len(features_list))
    for name in MODEL_NAMES:
        combined += weights[name] * models[name].feature_importances_

    df = pd.DataFrame({"feature": features_list, "importance": combined})
    df["label"] = df["feature"].map(_readable_label)
    return df.sort_values("importance", ascending=False).head(10)


def build_importance_figure(df: pd.DataFrame) -> go.Figure:
    plot_df = df.sort_values("importance", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=plot_df["importance"],
            y=plot_df["label"],
            orientation="h",
            marker_color="#2563eb",
            hovertemplate="%{y}<br>Độ quan trọng: %{x:.4f}<extra></extra>",
        )
    )
    apply_chart_style(fig, CHART_IMPORTANCE, 400)
    fig.update_xaxes(title_text="Độ quan trọng trung bình có trọng số")
    return fig


@st.cache_resource
def get_shap_explainers() -> dict:
    import shap

    return {name: shap.TreeExplainer(models[name]) for name in MODEL_NAMES}


def _compute_local_shap(input_dict: dict) -> dict:
    X = prepare_row(input_dict)
    explainers = get_shap_explainers()
    weights = get_ensemble_weights()

    combined_shap = np.zeros(len(features_list))
    base_log = 0.0
    log_pred = 0.0
    for name in MODEL_NAMES:
        shap_values = _flatten_shap(explainers[name].shap_values(X))
        combined_shap += weights[name] * shap_values
        base_log += weights[name] * _explainer_expected_value(explainers[name])
        log_pred += weights[name] * float(models[name].predict(X)[0])

    feature_values = X.flatten()
    full_df = pd.DataFrame(
        {
            "feature": features_list,
            "label": [_readable_label(f) for f in features_list],
            "shap": combined_shap,
            "value": feature_values,
        }
    )
    full_df["vnd_delta"] = full_df["shap"].apply(lambda s: approximate_vnd_delta(log_pred, s))
    full_df["abs_shap"] = full_df["shap"].abs()
    full_df = full_df.sort_values("abs_shap", ascending=False)

    top_df = full_df.head(WATERFALL_TOP_N).copy()
    weight_text = ", ".join(f"{MODEL_NAMES[name]} {weights[name]:.0%}" for name in MODEL_NAMES)

    return {
        "full_df": full_df,
        "top_df": top_df,
        "base_log": base_log,
        "log_pred": log_pred,
        "base_price_vnd": float(np.expm1(base_log)),
        "predicted_price_vnd": float(np.expm1(log_pred)),
        "weight_text": weight_text,
    }


@st.cache_data(show_spinner="Đang tính SHAP...")
def cached_local_shap(payload_json: str) -> dict:
    explanation = _compute_local_shap(json.loads(payload_json))
    explanation["top_df"] = explanation["top_df"].copy()
    explanation["full_df"] = explanation["full_df"].copy()
    return explanation


def natural_language_summary(explanation: dict) -> str:
    df = explanation["top_df"]
    positive = df[df["shap"] > 0].head(3)
    negative = df[df["shap"] < 0].head(3)

    parts = []
    if not positive.empty:
        pos_text = ", ".join(
            f"{row['label']} ({format_vnd_delta(row['vnd_delta'])})" for _, row in positive.iterrows()
        )
        parts.append(f"Các yếu tố kéo giá lên mạnh nhất là {pos_text}.")
    if not negative.empty:
        neg_text = ", ".join(
            f"{row['label']} ({format_vnd_delta(row['vnd_delta'])})" for _, row in negative.iterrows()
        )
        parts.append(f"Các yếu tố kéo giá xuống đáng chú ý là {neg_text}.")
    parts.append(
        "Nên đọc các con số này theo chiều tác động và thứ tự ưu tiên; quy đổi VND từ SHAP log chỉ là xấp xỉ."
    )
    return " ".join(parts)


def build_shap_figure(explanation: dict) -> go.Figure:
    plot_df = explanation["top_df"].sort_values("shap", ascending=True)
    colors = ["#059669" if s > 0 else "#dc2626" for s in plot_df["shap"]]

    fig = go.Figure(
        go.Bar(
            x=plot_df["shap"],
            y=plot_df["label"],
            orientation="h",
            marker_color=colors,
            text=[format_vnd_delta(v) for v in plot_df["vnd_delta"]],
            textposition="outside",
            hovertemplate=(
                "%{y}<br>SHAP log: %{x:.4f}<br>Δ giá xấp xỉ: %{customdata[0]}"
                "<br>Giá trị mã hóa: %{customdata[1]}<extra></extra>"
            ),
            customdata=list(zip([format_vnd_delta(v) for v in plot_df["vnd_delta"]], [f"{v:.4g}" for v in plot_df["value"]])),
        )
    )
    title = f"{CHART_SHAP_BAR} ({explanation['weight_text']})"
    apply_chart_style(fig, title, 420)
    fig.update_xaxes(title_text="Đóng góp SHAP trên log(giá)")
    return fig


def _waterfall_steps(explanation: dict) -> tuple[list[str], list[float], list[str], list[str]]:
    base_log = explanation["base_log"]
    log_pred = explanation["log_pred"]
    top_df = explanation["top_df"]

    labels = ["Giá tham chiếu"]
    values = [explanation["base_price_vnd"]]
    measures = ["absolute"]
    text_labels = [format_vnd_compact(explanation["base_price_vnd"])]

    cumulative_log = base_log
    for _, row in top_df.iterrows():
        price_before = np.expm1(cumulative_log)
        cumulative_log += row["shap"]
        vnd_step = float(np.expm1(cumulative_log) - price_before)
        labels.append(row["label"])
        values.append(vnd_step)
        measures.append("relative")
        text_labels.append(format_vnd_delta(vnd_step))

    remaining_shap = log_pred - cumulative_log
    if abs(remaining_shap) > 1e-8:
        price_before = np.expm1(cumulative_log)
        cumulative_log += remaining_shap
        vnd_step = float(np.expm1(cumulative_log) - price_before)
        labels.append("Các yếu tố khác")
        values.append(vnd_step)
        measures.append("relative")
        text_labels.append(format_vnd_delta(vnd_step))

    final_price = float(np.expm1(log_pred))
    labels.append("Giá dự đoán")
    values.append(final_price)
    measures.append("total")
    text_labels.append(format_vnd_compact(final_price))
    return labels, values, measures, text_labels


def build_shap_waterfall_figure(explanation: dict) -> go.Figure:
    labels, values, measures, text_labels = _waterfall_steps(explanation)
    fig = go.Figure(
        go.Waterfall(
            name="SHAP",
            orientation="v",
            measure=measures,
            x=labels,
            y=values,
            text=text_labels,
            textposition="outside",
            connector={"line": {"color": "#cbd5e1", "width": 1}},
            increasing={"marker": {"color": "#059669"}},
            decreasing={"marker": {"color": "#dc2626"}},
            totals={"marker": {"color": "#2563eb"}},
            hovertemplate="%{x}<br>%{text}<extra></extra>",
        )
    )
    apply_chart_style(fig, CHART_SHAP_WATERFALL, 480)
    fig.update_layout(showlegend=False)
    fig.update_yaxes(title_text="Giá (VND)", tickformat="~s")
    return fig
