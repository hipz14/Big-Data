import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import mean_absolute_error, r2_score

from real_estate_inference import (
    MODEL_DIR,
    PROJECT_DIR,
    features_list,
    get_ensemble_weights,
    get_test_eval_subset_path,
    label_encoders,
    load_test_eval_subset,
    models,
)
from streamlit_viz.charts import apply_chart_style
from streamlit_viz.metrics import get_quality_summary
from streamlit_viz.ui_options import display_label


DIAGNOSTIC_MISMATCH_MESSAGE = (
    "Artifact `test_eval_subset.npz` hiện không khớp kết quả ensemble trong `BD (3).ipynb`. "
    "Nếu vẽ tiếp sẽ tạo biểu đồ sai lệch so với notebook."
)

DIAGNOSTIC_CSV_CANDIDATES = [
    f"{PROJECT_DIR}/model_diagnostics.csv",
    f"{MODEL_DIR}/model_diagnostics.csv",
]


@st.cache_data(show_spinner=False)
def load_test_eval_frame() -> pd.DataFrame | None:
    csv_df = _load_notebook_diagnostics_csv()
    if csv_df is not None:
        return csv_df

    subset_path = get_test_eval_subset_path()
    if not subset_path:
        return None

    subset = load_test_eval_subset()
    if subset is None:
        return None

    X, y_log = subset
    y_true = np.expm1(y_log)
    weights = get_ensemble_weights()

    ensemble_pred = np.zeros(len(y_true))
    for name in ["lgb", "xgb", "cat"]:
        pred = np.expm1(models[name].predict(X))
        ensemble_pred += pred * weights[name]

    residual = y_true - ensemble_pred
    pct_error = np.abs(residual / y_true) * 100

    expected = get_quality_summary()
    actual_r2 = float(r2_score(y_true, ensemble_pred))
    actual_mape = float(np.mean(pct_error))
    actual_mae = float(mean_absolute_error(y_true, ensemble_pred))
    if expected["has_true_ensemble"] and (
        abs(actual_r2 - expected["ensemble_r2"]) > 0.02
        or abs(actual_mape - expected["ensemble_mape"]) > 2.0
        or abs(actual_mae - expected["ensemble_mae"]) / max(expected["ensemble_mae"], 1) > 0.25
    ):
        return None

    data = np.load(subset_path, allow_pickle=True)
    if "district_raw" in data and "property_type_group" in data:
        districts = data["district_raw"].astype(str)
        property_types = data["property_type_group"].astype(str)
    else:
        district_idx = features_list.index("district_raw")
        type_idx = features_list.index("property_type_group")
        district_codes = X[:, district_idx].astype(int)
        type_codes = X[:, type_idx].astype(int)
        districts = _safe_inverse_transform("district_raw", district_codes, "district")
        property_types = _safe_inverse_transform("property_type_group", type_codes, "type")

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


def _load_notebook_diagnostics_csv() -> pd.DataFrame | None:
    for path in DIAGNOSTIC_CSV_CANDIDATES:
        try:
            df = pd.read_csv(path)
        except FileNotFoundError:
            continue

        required = {"actual", "predicted", "residual", "pct_error", "district", "property_type"}
        if not required.issubset(df.columns):
            continue

        out = df[list(required)].copy()
        for col in ["actual", "predicted", "residual", "pct_error"]:
            out[col] = pd.to_numeric(out[col], errors="coerce")
        out = out.dropna(subset=["actual", "predicted", "residual", "pct_error"])
        out["district"] = out["district"].astype(str).map(display_label)
        out["property_type"] = out["property_type"].astype(str).map(display_label)
        return out

    return None


def _safe_inverse_transform(col: str, codes: np.ndarray, prefix: str) -> np.ndarray:
    encoder = label_encoders[col]
    valid_codes = set(range(len(encoder.classes_)))
    if set(codes.tolist()).issubset(valid_codes):
        return encoder.inverse_transform(codes)
    return np.array([f"{prefix} {code}" for code in codes], dtype=str)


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
