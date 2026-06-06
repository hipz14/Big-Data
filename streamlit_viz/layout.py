import json
import os

import streamlit as st

from real_estate_inference import MODEL_DIR, get_test_eval_subset_path, label_encoders
from streamlit_viz.copy import (
    ARTIFACT_MISSING,
    ARTIFACT_OK,
    ARTIFACT_SIDEBAR_TITLE,
    QUALITY_MISSING_ENSEMBLE,
    QUALITY_PROXY_WARNING,
)
from streamlit_viz.metrics import get_ensemble_status, is_proxy_ensemble_block, load_results_summary
from streamlit_viz.theme import inject_theme, render_empty_state
from streamlit_viz.ui_options import display_label, get_model_districts

SKLEARN_TRAIN_VERSION = "1.6.1"


def setup_app() -> None:
    inject_theme()


def page_header(title: str, subtitle: str = "") -> None:
    st.title(title)
    if subtitle:
        st.caption(subtitle)


def get_districts() -> list[str]:
    return get_model_districts()


def get_base_input() -> dict | None:
    return st.session_state.get("base_input")


def set_base_input(payload: dict) -> None:
    st.session_state["base_input"] = payload


def check_viz_artifacts() -> dict[str, bool]:
    model_files = [
        os.path.join(MODEL_DIR, "model_global_lgb.pkl"),
        os.path.join(MODEL_DIR, "model_global_xgb.json"),
        os.path.join(MODEL_DIR, "model_global_cat.pkl"),
    ]
    status = get_ensemble_status()
    results_path = os.path.join(MODEL_DIR, "results_summary.json")
    has_json_ensemble = False
    has_json_proxy = False
    if os.path.exists(results_path):
        data = load_results_summary()
        if "ensemble" in data:
            has_json_ensemble = not is_proxy_ensemble_block(data["ensemble"])
            has_json_proxy = is_proxy_ensemble_block(data["ensemble"])

    return {
        "models": all(os.path.exists(p) for p in model_files),
        "true_ensemble_metrics": status["is_true_ensemble"],
        "proxy_ensemble_metrics": status["is_proxy"],
        "json_ensemble": has_json_ensemble,
        "json_proxy": has_json_proxy,
        "test_subset": get_test_eval_subset_path() is not None,
        "label_encoders": bool(label_encoders),
    }


def render_artifact_sidebar() -> None:
    status = check_viz_artifacts()
    labels = {
        "models": "Model đã train",
        "label_encoders": "Bộ mã hóa nhãn",
        "true_ensemble_metrics": "Ensemble test thật",
        "proxy_ensemble_metrics": "Ensemble proxy",
        "test_subset": "Tập test phụ",
    }
    with st.sidebar:
        st.markdown(f"**{ARTIFACT_SIDEBAR_TITLE}**")
        for key, label in labels.items():
            if key == "proxy_ensemble_metrics" and status["true_ensemble_metrics"]:
                icon = ARTIFACT_OK
            elif key == "proxy_ensemble_metrics" and status[key]:
                icon = "Proxy"
            else:
                icon = ARTIFACT_OK if status[key] else ARTIFACT_MISSING
            st.caption(f"{label}: {icon}")


def render_missing_ensemble_banner() -> None:
    status = check_viz_artifacts()
    if not status["true_ensemble_metrics"] and not status["test_subset"]:
        st.warning(QUALITY_MISSING_ENSEMBLE)


def render_proxy_ensemble_notice() -> None:
    status = get_ensemble_status()
    if status["is_proxy"] and not status["is_true_ensemble"]:
        st.info(QUALITY_PROXY_WARNING)


def render_ood_warnings(warnings: list[str]) -> None:
    for message in warnings:
        st.warning(message)


def render_page_empty_state(title: str, body: str) -> None:
    render_empty_state(title, body)


def prediction_insight(predicted: float, median: float, area_m2: float | None = None) -> str:
    if not median:
        return ""
    delta_pct = ((predicted - median) / median) * 100
    subject = "giá dự đoán"
    if area_m2:
        subject = f"giá/m² dự đoán ({predicted / area_m2 / 1_000_000:.1f} triệu/m²)"
    if abs(delta_pct) < 1:
        return f"{subject.capitalize()} gần với trung vị quận."
    direction = "cao hơn" if delta_pct > 0 else "thấp hơn"
    return f"{subject.capitalize()} {direction} trung vị quận khoảng {abs(delta_pct):.1f}%."


def render_rule_cards(rules: list[dict]) -> None:
    if not rules:
        return
    cols = st.columns(min(3, len(rules)))
    for idx, rule in enumerate(rules):
        tone = rule.get("tone", "watch")
        with cols[idx % len(cols)]:
            st.markdown(
                f"""
                <div class="rule-card rule-{tone}">
                    <div class="rule-title">{rule["title"]}</div>
                    <div class="rule-body">{rule["body"]}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def clean_payload_for_display(payload: dict) -> dict:
    return {key: display_label(value) if isinstance(value, str) else value for key, value in payload.items()}
