import json

import streamlit as st

from real_estate_inference import get_market_context
from streamlit_viz.copy import (
    PREDICT_BTN,
    PREDICT_EMPTY_BODY,
    PREDICT_EMPTY_TITLE,
    PREDICT_ERROR,
    PREDICT_SECTION_FLAGS,
    PREDICT_SECTION_LOCATION,
    PREDICT_SECTION_UNIT,
    PREDICT_STALE,
    PREDICT_SUBTITLE,
    PREDICT_TITLE,
)
from streamlit_viz.layout import (
    get_districts,
    page_header,
    render_ood_warnings,
    render_page_empty_state,
    set_base_input,
)
from streamlit_viz.ood import check_input_ood
from streamlit_viz.predict import cached_predict
from streamlit_viz.render_predict import render_prediction_results
from streamlit_viz.ui_options import (
    CAR_ACCESS_OPTIONS,
    DIRECTION_OPTIONS,
    FURNITURE_OPTIONS,
    PROPERTY_TYPE_OPTIONS,
    SELLER_TYPE_OPTIONS,
    display_label,
    label_for_option,
    option_values,
)

page_header(PREDICT_TITLE, PREDICT_SUBTITLE)

districts = get_districts()

with st.container(border=True):
    st.subheader(PREDICT_SECTION_UNIT)
    col_u1, col_u2, col_u3 = st.columns(3)
    with col_u1:
        area_m2 = st.number_input("Diện tích sử dụng (m²)", min_value=1.0, value=85.0, step=0.5)
        bedroom_count = st.number_input("Số phòng ngủ", min_value=0, value=2, step=1)
    with col_u2:
        bathroom_count = st.number_input("Số phòng tắm", min_value=0, value=2, step=1)
        floor_count = st.number_input("Số tầng", min_value=0, value=5, step=1)
    with col_u3:
        frontage_width = st.number_input("Mặt tiền (m)", min_value=0.0, value=4.5, step=0.1)

    st.subheader(PREDICT_SECTION_LOCATION)
    col_l1, col_l2, col_l3 = st.columns(3)
    with col_l1:
        property_type_group = st.selectbox(
            "Loại bất động sản",
            option_values(PROPERTY_TYPE_OPTIONS),
            format_func=lambda value: label_for_option(value, PROPERTY_TYPE_OPTIONS),
        )
        district_raw = st.selectbox(
            "Quận",
            districts,
            index=districts.index("Cầu Giấy") if "Cầu Giấy" in districts else 0,
            format_func=display_label,
        )
    with col_l2:
        seller_type = st.selectbox(
            "Loại người bán",
            option_values(SELLER_TYPE_OPTIONS),
            format_func=lambda value: label_for_option(value, SELLER_TYPE_OPTIONS),
        )
        furniture_level = st.selectbox(
            "Nội thất",
            option_values(FURNITURE_OPTIONS),
            format_func=lambda value: label_for_option(value, FURNITURE_OPTIONS),
        )
    with col_l3:
        direction = st.selectbox(
            "Hướng",
            option_values(DIRECTION_OPTIONS),
            index=option_values(DIRECTION_OPTIONS).index("dong_nam"),
            format_func=lambda value: label_for_option(value, DIRECTION_OPTIONS),
        )
        car_access_type = st.selectbox(
            "Tiếp cận ô tô",
            option_values(CAR_ACCESS_OPTIONS),
            format_func=lambda value: label_for_option(value, CAR_ACCESS_OPTIONS),
        )

    st.subheader(PREDICT_SECTION_FLAGS)
    flag_col1, flag_col2, flag_col3 = st.columns(3)
    with flag_col1:
        has_red_pink_book = st.checkbox("Có sổ đỏ/sổ hồng", value=True)
        has_security_flag = st.checkbox("Khu vực an ninh", value=True)
    with flag_col2:
        has_educated_community_flag = st.checkbox("Khu dân trí cao", value=False)
        has_residential_area_flag = st.checkbox("Khu dân cư ổn định", value=True)
    with flag_col3:
        has_subdivision_flag = st.checkbox("Phân lô / quy hoạch rõ", value=False)

input_payload = {
    "area_m2": float(area_m2),
    "bedroom_count": int(bedroom_count),
    "bathroom_count": int(bathroom_count),
    "floor_count": int(floor_count),
    "frontage_width": float(frontage_width),
    "property_type_group": property_type_group,
    "district_raw": district_raw,
    "seller_type": seller_type,
    "furniture_level": furniture_level,
    "direction": direction,
    "car_access_type": car_access_type,
    "has_red_pink_book": bool(has_red_pink_book),
    "has_security_flag": bool(has_security_flag),
    "has_educated_community_flag": bool(has_educated_community_flag),
    "has_residential_area_flag": bool(has_residential_area_flag),
    "has_subdivision_flag": bool(has_subdivision_flag),
}
set_base_input(input_payload)

ood_warnings = check_input_ood(input_payload)
if ood_warnings:
    render_ood_warnings(ood_warnings)

if st.button(PREDICT_BTN, type="primary"):
    try:
        payload_json = json.dumps(input_payload, sort_keys=True)
        st.session_state["last_prediction"] = cached_predict(payload_json)
        st.session_state["last_market"] = get_market_context(input_payload)
        st.session_state["last_predicted_input"] = input_payload
    except Exception as exc:
        st.error(PREDICT_ERROR.format(error=exc))

last_prediction = st.session_state.get("last_prediction")
last_market = st.session_state.get("last_market")
if last_prediction and last_market:
    last_input = st.session_state.get("last_predicted_input", {})
    if last_input != input_payload:
        st.warning(PREDICT_STALE)
    render_prediction_results(last_prediction, last_market, input_payload)
else:
    render_page_empty_state(PREDICT_EMPTY_TITLE, PREDICT_EMPTY_BODY)
