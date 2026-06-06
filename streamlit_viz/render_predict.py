import pandas as pd
import streamlit as st

from streamlit_viz.business import build_business_rules
from streamlit_viz.charts import build_prediction_figure
from streamlit_viz.copy import PREDICT_DETAIL_EXPANDER, PREDICT_RANGE_HELP, PREDICT_RANGE_LABEL, PREDICT_RANGE_NOTE
from streamlit_viz.formatters import format_vnd_compact, format_vnd_per_m2
from streamlit_viz.layout import prediction_insight, render_rule_cards


def render_prediction_results(prediction: dict, market: dict, input_payload: dict) -> None:
    predicted = prediction["predicted_price_vnd"]
    area = float(input_payload["area_m2"])
    median = market["district_median_price"]
    type_median = market["district_type_median_price"]
    predicted_m2 = predicted / area
    median_m2 = median / area if area else 0
    delta_pct = ((predicted_m2 - median_m2) / median_m2) * 100 if median_m2 else 0

    insight = prediction_insight(predicted, median, area)
    if insight:
        st.info(insight)

    metric_col_1, metric_col_2, metric_col_3, metric_col_4 = st.columns(4)
    metric_col_1.metric(
        "Giá/m² dự đoán",
        format_vnd_per_m2(predicted, area),
        delta=f"{delta_pct:+.1f}% so với TB quận",
        help=f"Tổng giá dự đoán: {format_vnd_compact(predicted)}",
    )
    metric_col_2.metric(
        "Tổng giá dự đoán",
        format_vnd_compact(predicted),
        help="Giá cuối cùng từ weighted ensemble.",
    )
    metric_col_3.metric(
        "TB quận + loại",
        format_vnd_per_m2(type_median, area),
        help=f"Tổng giá tham chiếu: {format_vnd_compact(type_median)}",
    )
    metric_col_4.metric(
        PREDICT_RANGE_LABEL,
        f"{format_vnd_per_m2(prediction['price_range']['low'], area)} - {format_vnd_per_m2(prediction['price_range']['high'], area)}",
        help=PREDICT_RANGE_HELP,
    )
    st.caption(PREDICT_RANGE_NOTE)

    st.plotly_chart(build_prediction_figure(prediction, market, area), use_container_width=True)

    st.subheader("Quy tắc nghiệp vụ")
    render_rule_cards(build_business_rules(input_payload, prediction, market))

    with st.expander(PREDICT_DETAIL_EXPANDER):
        pred_df = pd.DataFrame(
            {
                "Model": ["LightGBM", "XGBoost", "CatBoost"],
                "Giá/m²": [
                    format_vnd_per_m2(prediction["model_predictions"]["lightgbm"], area),
                    format_vnd_per_m2(prediction["model_predictions"]["xgboost"], area),
                    format_vnd_per_m2(prediction["model_predictions"]["catboost"], area),
                ],
                "Tổng giá": [
                    format_vnd_compact(prediction["model_predictions"]["lightgbm"]),
                    format_vnd_compact(prediction["model_predictions"]["xgboost"]),
                    format_vnd_compact(prediction["model_predictions"]["catboost"]),
                ],
                "Trọng số ensemble": [
                    f"{prediction['weights']['lightgbm']:.1%}",
                    f"{prediction['weights']['xgboost']:.1%}",
                    f"{prediction['weights']['catboost']:.1%}",
                ],
            }
        )
        st.dataframe(pred_df, use_container_width=True, hide_index=True)
