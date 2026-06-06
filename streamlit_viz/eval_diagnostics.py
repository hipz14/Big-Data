import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from real_estate_inference import MODEL_DIR, features_list, get_ensemble_weights, label_encoders, models
from streamlit_viz.charts import apply_chart_style
from streamlit_viz.ui_options import display_label

SUBSET_PATH = os.path.join(MODEL_DIR, "test_eval_subset.npz")


@st.cache_data(show_spinner=False)
def load_test_eval_frame() -> pd.DataFrame | None:
    if not os.path.exists(SUBSET_PATH):
        return None

    data = np.load(SUBSET_PATH)
    X = data["X"]
    y_true = np.expm1(data["y_log"])
    weights = get_ensemble_weights()

    ensemble_pred = np.zeros(len(y_true))
    for name in ["lgb", "xgb", "cat"]:
        pred = np.expm1(models[name].predict(X))
        ensemble_pred += pred * weights[name]

    residual = y_true - ensemble_pred
    pct_error = np.abs(residual / y_true) * 100

    if "district_raw" in data and "property_type_group" in data:
        districts = data["district_raw"].astype(str)
        property_types = data["property_type_group"].astype(str)
    else:
        district_idx = features_list.index("district_raw")
        type_idx = features_list.index("property_type_group")
        district_codes = X[:, district_idx].astype(int)
        type_codes = X[:, type_idx].astype(int)
        districts = label_encoders["district_raw"].inverse_transform(district_codes)
        property_types = label_encoders["property_type_group"].inverse_transform(type_codes)

    return pd.DataFrame(
        {
            "actual": y_true,
            "predicted": ensemble_pred,
            "residual": residual,
            "pct_error": pct_error,
            "district": [display_label(str(d)) for d in districts],
            "property_type": [display_label(str(p)) for p in property_types],
        }
    )


def build_pred_vs_actual_figure(df: pd.DataFrame) -> go.Figure:
    max_val = float(max(df["actual"].max(), df["predicted"].max()))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["actual"],
            y=df["predicted"],
            mode="markers",
            marker=dict(size=6, color="#2563eb", opacity=0.55),
            name="Mẫu test",
            hovertemplate="Thực tế: %{x:,.0f}<br>Dự đoán: %{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, max_val],
            y=[0, max_val],
            mode="lines",
            line=dict(color="#94a3b8", dash="dash"),
            name="Đường lý tưởng",
        )
    )
    apply_chart_style(fig, "Dự đoán vs thực tế trên tập test", 400)
    fig.update_xaxes(title_text="Giá thực tế (VND)", tickformat="~s")
    fig.update_yaxes(title_text="Giá dự đoán (VND)", tickformat="~s")
    return fig


def build_residual_hist_figure(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure(
        go.Histogram(
            x=df["pct_error"],
            nbinsx=30,
            marker_color="#2563eb",
            hovertemplate="MAPE: %{x:.1f}%<br>Số mẫu: %{y}<extra></extra>",
        )
    )
    apply_chart_style(fig, "Phân phối sai số phần trăm", 360)
    fig.update_xaxes(title_text="Sai số %")
    fig.update_yaxes(title_text="Số mẫu")
    return fig


def build_group_mape_figure(df: pd.DataFrame, group_col: str, title: str) -> go.Figure:
    grouped = df.groupby(group_col)["pct_error"].mean().sort_values(ascending=True).reset_index()
    fig = go.Figure(
        go.Bar(
            x=grouped["pct_error"],
            y=grouped[group_col],
            orientation="h",
            marker_color="#64748b",
            text=[f"{v:.1f}%" for v in grouped["pct_error"]],
            textposition="outside",
            hovertemplate="%{y}<br>MAPE TB: %{x:.2f}%<extra></extra>",
        )
    )
    apply_chart_style(fig, title, max(320, len(grouped) * 24))
    fig.update_xaxes(title_text="MAPE trung bình (%)")
    return fig
