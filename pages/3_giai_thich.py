import json

import streamlit as st

from streamlit_viz.copy import (
    EXPLAIN_EMPTY_BODY,
    EXPLAIN_EMPTY_TITLE,
    EXPLAIN_IMPORTANCE_CAPTION,
    EXPLAIN_IMPORTANCE_HEADER,
    EXPLAIN_PRICE_MISMATCH,
    EXPLAIN_SHAP_ERROR,
    EXPLAIN_SHAP_EXPANDER,
    EXPLAIN_SHAP_HEADER,
    EXPLAIN_SHAP_SPINNER,
    EXPLAIN_SHAP_TABLE,
    EXPLAIN_SUBTITLE,
    EXPLAIN_TITLE,
)
from streamlit_viz.explain import (
    build_importance_figure,
    build_shap_figure,
    build_shap_waterfall_figure,
    cached_local_shap,
    get_global_importance,
    natural_language_summary,
    render_shap_notice,
)
from streamlit_viz.formatters import format_vnd_compact, format_vnd_delta
from streamlit_viz.layout import get_base_input, page_header, render_page_empty_state

page_header(EXPLAIN_TITLE, EXPLAIN_SUBTITLE)

base_input = get_base_input()
if not base_input:
    render_page_empty_state(EXPLAIN_EMPTY_TITLE, EXPLAIN_EMPTY_BODY)
    st.stop()

st.subheader(EXPLAIN_IMPORTANCE_HEADER)
st.caption(EXPLAIN_IMPORTANCE_CAPTION)
importance_df = get_global_importance()
st.plotly_chart(build_importance_figure(importance_df), use_container_width=True)

st.subheader(EXPLAIN_SHAP_HEADER)
render_shap_notice()

try:
    payload_json = json.dumps(base_input, sort_keys=True)
    with st.spinner(EXPLAIN_SHAP_SPINNER):
        explanation = cached_local_shap(payload_json)

    last_prediction = st.session_state.get("last_prediction")
    if last_prediction:
        predict_price = last_prediction["predicted_price_vnd"]
        shap_price = round(explanation["predicted_price_vnd"])
        if abs(predict_price - shap_price) > 1_000_000:
            st.caption(
                EXPLAIN_PRICE_MISMATCH.format(
                    predict=format_vnd_compact(predict_price),
                    shap=format_vnd_compact(shap_price),
                )
            )

    st.info(natural_language_summary(explanation))
    st.plotly_chart(build_shap_waterfall_figure(explanation), use_container_width=True)

    with st.expander(EXPLAIN_SHAP_EXPANDER):
        st.plotly_chart(build_shap_figure(explanation), use_container_width=True)

    with st.expander(EXPLAIN_SHAP_TABLE):
        display_df = explanation["top_df"][["label", "shap", "vnd_delta", "value"]].copy()
        display_df["shap"] = display_df["shap"].map(lambda v: f"{v:+.4f}")
        display_df["vnd_delta"] = display_df["vnd_delta"].map(format_vnd_delta)
        display_df["value"] = display_df["value"].map(lambda v: f"{v:.4g}")
        display_df.columns = ["Đặc trưng", "SHAP log", "Δ giá xấp xỉ", "Giá trị mã hóa"]
        st.dataframe(display_df, use_container_width=True, hide_index=True)
        st.caption(f"Trọng số ensemble: {explanation['weight_text']}")
except Exception as exc:
    st.warning(EXPLAIN_SHAP_ERROR.format(error=exc))
