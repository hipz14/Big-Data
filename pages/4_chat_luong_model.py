import streamlit as st

from streamlit_viz.copy import (
    QUALITY_DIAGNOSTICS_HEADER,
    QUALITY_DIAGNOSTICS_MISSING,
    QUALITY_SUBTITLE,
    QUALITY_SUMMARY_ENSEMBLE,
    QUALITY_SUMMARY_PROXY,
    QUALITY_TABLE_HEADER,
    QUALITY_TITLE,
)
from streamlit_viz.eval_diagnostics import build_pred_vs_actual_figure, load_test_eval_frame
from streamlit_viz.layout import page_header, render_missing_ensemble_banner, render_proxy_ensemble_notice
from streamlit_viz.metrics import get_model_comparison_table, get_quality_summary

page_header(QUALITY_TITLE, QUALITY_SUBTITLE)

render_missing_ensemble_banner()
render_proxy_ensemble_notice()

summary = get_quality_summary()
metric_col1, metric_col2, metric_col3 = st.columns(3)
if summary["has_true_ensemble"]:
    metric_col1.metric("R² ensemble", f"{summary['ensemble_r2']:.3f}")
    metric_col2.metric("MAPE ensemble", f"{summary['ensemble_mape']:.1f}%")
    metric_col3.metric("Model đơn tốt nhất", summary["best_model_name"], f"MAPE {summary['best_model_mape']:.1f}%")
    st.caption(
        QUALITY_SUMMARY_ENSEMBLE.format(
            r2=summary["ensemble_r2"],
            mape=summary["ensemble_mape"],
            best=summary["best_model_name"],
            best_mape=summary["best_model_mape"],
        )
    )
else:
    metric_col1.metric("R² proxy", f"{summary['r2_proxy']:.3f}")
    metric_col2.metric("MAPE proxy", f"{summary['mape_proxy']:.1f}%")
    metric_col3.metric("Model đơn tốt nhất", summary["best_model_name"], f"MAPE {summary['best_model_mape']:.1f}%")
    st.caption(
        QUALITY_SUMMARY_PROXY.format(
            r2=summary["r2_proxy"],
            mape=summary["mape_proxy"],
            best=summary["best_model_name"],
            best_mape=summary["best_model_mape"],
        )
    )

st.subheader(QUALITY_TABLE_HEADER)
st.dataframe(get_model_comparison_table(), use_container_width=True, hide_index=True)

eval_df = load_test_eval_frame()
with st.expander(QUALITY_DIAGNOSTICS_HEADER, expanded=False):
    if eval_df is None:
        st.info(QUALITY_DIAGNOSTICS_MISSING)
    else:
        st.plotly_chart(build_pred_vs_actual_figure(eval_df), use_container_width=True)
