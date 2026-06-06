import streamlit as st

from streamlit_viz.charts import build_mape_figure, build_r2_figure
from streamlit_viz.copy import (
    QUALITY_DIAGNOSTICS_HEADER,
    QUALITY_DIAGNOSTICS_MISSING,
    QUALITY_SUBTITLE,
    QUALITY_SUMMARY_ENSEMBLE,
    QUALITY_SUMMARY_PROXY,
    QUALITY_TABLE_HEADER,
    QUALITY_TITLE,
)
from streamlit_viz.eval_diagnostics import (
    build_group_mape_figure,
    build_pred_vs_actual_figure,
    build_residual_hist_figure,
    load_test_eval_frame,
)
from streamlit_viz.layout import page_header, render_missing_ensemble_banner, render_proxy_ensemble_notice
from streamlit_viz.metrics import get_model_comparison_table, get_quality_summary, get_results_for_charts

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

chart_col1, chart_col2 = st.columns(2)
quality_chart_results = get_results_for_charts()
with chart_col1:
    st.plotly_chart(build_r2_figure(quality_chart_results), use_container_width=True)
with chart_col2:
    st.plotly_chart(build_mape_figure(quality_chart_results), use_container_width=True)

st.subheader(QUALITY_TABLE_HEADER)
st.dataframe(get_model_comparison_table(), use_container_width=True, hide_index=True)

eval_df = load_test_eval_frame()
if eval_df is not None:
    with st.expander(QUALITY_DIAGNOSTICS_HEADER, expanded=False):
        tab_scatter, tab_error, tab_district, tab_type = st.tabs(
            ["Dự đoán vs thực tế", "Phân phối sai số", "MAPE theo quận", "MAPE theo loại"]
        )
        with tab_scatter:
            st.plotly_chart(build_pred_vs_actual_figure(eval_df), use_container_width=True)
        with tab_error:
            st.plotly_chart(build_residual_hist_figure(eval_df), use_container_width=True)
        with tab_district:
            st.plotly_chart(
                build_group_mape_figure(eval_df, "district", "MAPE trung bình theo quận"),
                use_container_width=True,
            )
        with tab_type:
            st.plotly_chart(
                build_group_mape_figure(eval_df, "property_type", "MAPE trung bình theo loại BĐS"),
                use_container_width=True,
            )
elif not summary["has_true_ensemble"]:
    with st.expander(QUALITY_DIAGNOSTICS_HEADER, expanded=False):
        st.info(QUALITY_DIAGNOSTICS_MISSING)
