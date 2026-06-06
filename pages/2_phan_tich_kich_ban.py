import json

import pandas as pd
import streamlit as st

from real_estate_inference import get_market_context
from streamlit_viz.business import scenario_name
from streamlit_viz.charts import (
    build_area_curve_figure,
    build_district_compare_figure,
    build_scenario_compare_figure,
)
from streamlit_viz.copy import (
    SCENARIO_APPLY_BTN,
    SCENARIO_EMPTY_BODY,
    SCENARIO_EMPTY_TITLE,
    SCENARIO_NOT_APPLIED,
    SCENARIO_SPINNER_AREA,
    SCENARIO_SPINNER_DISTRICT,
    SCENARIO_SPINNER_MULTI,
    SCENARIO_SUBTITLE,
    SCENARIO_TAB_AREA,
    SCENARIO_TAB_DISTRICT,
    SCENARIO_TAB_MULTI,
    SCENARIO_TITLE,
)
from streamlit_viz.formatters import format_vnd_compact, format_vnd_per_m2
from streamlit_viz.layout import (
    get_base_input,
    get_districts,
    page_header,
    render_ood_warnings,
    render_page_empty_state,
)
from streamlit_viz.ood import check_input_ood, check_scenario_ood
from streamlit_viz.predict import cached_batch_prices, cached_predict
from streamlit_viz.spatial import build_district_median_bar_figure
from streamlit_viz.ui_options import (
    CAR_ACCESS_OPTIONS,
    FURNITURE_OPTIONS,
    PROPERTY_TYPE_OPTIONS,
    display_label,
    label_for_option,
    option_values,
)


def _default_area_range(area_center: int) -> tuple[int, int]:
    area_min = max(30, area_center - 30)
    area_max = min(250, area_center + 30)
    return max(area_min, area_center - 15), min(area_max, area_center + 15)


def _scenario_payload(base: dict, idx: int) -> tuple[str, dict]:
    cols = st.columns([1.2, 1, 1, 1, 1])
    with cols[0]:
        district = st.selectbox(
            f"Quận S{idx}",
            get_districts(),
            index=get_districts().index(base["district_raw"]) if base["district_raw"] in get_districts() else 0,
            format_func=display_label,
            key=f"sc_district_{idx}",
        )
        prop_type = st.selectbox(
            f"Loại BĐS S{idx}",
            option_values(PROPERTY_TYPE_OPTIONS),
            index=option_values(PROPERTY_TYPE_OPTIONS).index(base["property_type_group"])
            if base["property_type_group"] in option_values(PROPERTY_TYPE_OPTIONS)
            else 0,
            format_func=lambda value: label_for_option(value, PROPERTY_TYPE_OPTIONS),
            key=f"sc_type_{idx}",
        )
    with cols[1]:
        area = st.number_input(
            f"Diện tích S{idx}",
            min_value=10.0,
            max_value=500.0,
            value=float(base["area_m2"]),
            step=5.0,
            key=f"sc_area_{idx}",
        )
        floors = st.number_input(
            f"Số tầng S{idx}",
            min_value=0,
            max_value=20,
            value=int(base["floor_count"]),
            step=1,
            key=f"sc_floor_{idx}",
        )
    with cols[2]:
        frontage = st.number_input(
            f"Mặt tiền S{idx}",
            min_value=0.0,
            max_value=30.0,
            value=float(base["frontage_width"]),
            step=0.5,
            key=f"sc_frontage_{idx}",
        )
        bedrooms = st.number_input(
            f"PN S{idx}",
            min_value=0,
            max_value=20,
            value=int(base["bedroom_count"]),
            step=1,
            key=f"sc_bed_{idx}",
        )
    with cols[3]:
        furniture = st.selectbox(
            f"Nội thất S{idx}",
            option_values(FURNITURE_OPTIONS),
            index=option_values(FURNITURE_OPTIONS).index(base["furniture_level"])
            if base["furniture_level"] in option_values(FURNITURE_OPTIONS)
            else 0,
            format_func=lambda value: label_for_option(value, FURNITURE_OPTIONS),
            key=f"sc_furniture_{idx}",
        )
        car_access = st.selectbox(
            f"Ô tô S{idx}",
            option_values(CAR_ACCESS_OPTIONS),
            index=option_values(CAR_ACCESS_OPTIONS).index(base["car_access_type"])
            if base["car_access_type"] in option_values(CAR_ACCESS_OPTIONS)
            else 0,
            format_func=lambda value: label_for_option(value, CAR_ACCESS_OPTIONS),
            key=f"sc_car_{idx}",
        )
    with cols[4]:
        red_book = st.checkbox("Sổ đỏ", value=bool(base["has_red_pink_book"]), key=f"sc_book_{idx}")
        subdivision = st.checkbox("Phân lô", value=bool(base["has_subdivision_flag"]), key=f"sc_subdivision_{idx}")

    override = {
        "district_raw": district,
        "property_type_group": prop_type,
        "area_m2": float(area),
        "floor_count": int(floors),
        "frontage_width": float(frontage),
        "bedroom_count": int(bedrooms),
        "furniture_level": furniture,
        "car_access_type": car_access,
        "has_red_pink_book": bool(red_book),
        "has_subdivision_flag": bool(subdivision),
    }
    return scenario_name(base, override, f"Kịch bản {idx}"), override


page_header(SCENARIO_TITLE, SCENARIO_SUBTITLE)

base_input = get_base_input()
if not base_input:
    render_page_empty_state(SCENARIO_EMPTY_TITLE, SCENARIO_EMPTY_BODY)
    st.stop()

area_center = int(base_input["area_m2"])
area_min = max(30, area_center - 30)
area_max = min(250, area_center + 30)
default_range = _default_area_range(area_center)

if st.session_state.get("whatif_base_area") != area_center:
    st.session_state.whatif_base_area = area_center
    st.session_state.whatif_area_applied = default_range
    st.session_state.whatif_districts_applied = None
    st.session_state.whatif_scenarios_applied = None
    st.session_state.whatif_computed = False

default_districts = []
for d in [base_input["district_raw"], "Ba Đình", "Cầu Giấy", "Hà Đông", "Hoàn Kiếm"]:
    if d in get_districts() and d not in default_districts:
        default_districts.append(d)
    if len(default_districts) >= 4:
        break
applied_districts = st.session_state.get("whatif_districts_applied") or default_districts

with st.form("whatif_form"):
    pending_range = st.slider(
        "Khoảng diện tích (m²)",
        min_value=area_min,
        max_value=area_max,
        value=st.session_state.get("whatif_area_applied", default_range),
        step=5,
    )
    pending_districts = st.multiselect(
        "Chọn quận so sánh",
        get_districts(),
        default=applied_districts,
        format_func=display_label,
    )
    scenario_count = st.slider("Số kịch bản song song", min_value=2, max_value=4, value=3, step=1)
    st.caption("Mỗi kịch bản kế thừa hồ sơ gốc, sau đó thay đổi các biến nghiệp vụ bên dưới.")
    pending_scenarios = []
    for idx in range(1, scenario_count + 1):
        st.markdown(f"**Kịch bản {idx}**")
        pending_scenarios.append(_scenario_payload(base_input, idx))
    submitted = st.form_submit_button(SCENARIO_APPLY_BTN, type="primary")

if submitted:
    st.session_state.whatif_area_applied = pending_range
    st.session_state.whatif_districts_applied = pending_districts
    st.session_state.whatif_scenarios_applied = pending_scenarios
    st.session_state.whatif_computed = True

if not st.session_state.get("whatif_computed"):
    st.info(SCENARIO_NOT_APPLIED)
    st.stop()

area_range = st.session_state.get("whatif_area_applied", default_range)
compare_districts = st.session_state.get("whatif_districts_applied") or default_districts
scenario_defs = st.session_state.get("whatif_scenarios_applied") or []

scenario_warnings = check_scenario_ood(base_input, area_range, compare_districts)
if scenario_warnings:
    render_ood_warnings(scenario_warnings)
else:
    base_warnings = check_input_ood(base_input)
    if base_warnings:
        render_ood_warnings(base_warnings)

base_json = json.dumps(base_input, sort_keys=True)
tab_area, tab_multi, tab_district = st.tabs([SCENARIO_TAB_AREA, SCENARIO_TAB_MULTI, SCENARIO_TAB_DISTRICT])

with tab_area:
    areas = list(range(area_range[0], area_range[1] + 1, 5))
    if len(areas) > 40:
        step = max(5, (area_range[1] - area_range[0]) // 40)
        areas = list(range(area_range[0], area_range[1] + 1, step))

    area_overrides = json.dumps([{"area_m2": float(a)} for a in areas])
    with st.spinner(SCENARIO_SPINNER_AREA.format(n=len(areas))):
        area_prices = cached_batch_prices(base_json, area_overrides)
        current_pred = cached_predict(base_json)
        market = get_market_context(base_input)

    st.plotly_chart(
        build_area_curve_figure(
            areas=areas,
            prices=area_prices,
            current_area=base_input["area_m2"],
            current_price=current_pred["predicted_price_vnd"],
            median_price=market["district_median_price"],
        ),
        use_container_width=True,
    )

with tab_multi:
    rows = []
    base_pred = cached_predict(base_json)
    rows.append(
        {
            "name": "Hồ sơ gốc",
            "price": base_pred["predicted_price_vnd"],
            "area_m2": base_input["area_m2"],
            "price_per_m2": base_pred["predicted_price_vnd"] / base_input["area_m2"],
            "is_base": True,
        }
    )
    if scenario_defs:
        names = [name for name, _ in scenario_defs]
        overrides = [override for _, override in scenario_defs]
        with st.spinner(SCENARIO_SPINNER_MULTI.format(n=len(overrides))):
            prices = cached_batch_prices(base_json, json.dumps(overrides, sort_keys=True))
        for name, override, price in zip(names, overrides, prices):
            payload = {**base_input, **override}
            rows.append(
                {
                    "name": name,
                    "price": price,
                    "area_m2": payload["area_m2"],
                    "price_per_m2": price / payload["area_m2"],
                    "is_base": False,
                }
            )

    st.plotly_chart(build_scenario_compare_figure(rows), use_container_width=True)
    table = pd.DataFrame(
        {
            "Kịch bản": [row["name"] for row in rows],
            "Giá/m²": [format_vnd_per_m2(row["price"], row["area_m2"]) for row in rows],
            "Tổng giá": [format_vnd_compact(row["price"]) for row in rows],
            "Diện tích": [f"{row['area_m2']:.0f} m²" for row in rows],
        }
    )
    st.dataframe(table, use_container_width=True, hide_index=True)

with tab_district:
    st.plotly_chart(build_district_median_bar_figure(current_district=base_input["district_raw"]), use_container_width=True)

    if compare_districts:
        district_overrides = json.dumps([{"district_raw": d} for d in compare_districts])
        with st.spinner(SCENARIO_SPINNER_DISTRICT.format(n=len(compare_districts))):
            district_prices = cached_batch_prices(base_json, district_overrides)

        st.plotly_chart(
            build_district_compare_figure(
                compare_districts,
                district_prices,
                area_m2=base_input["area_m2"],
                current_district=base_input["district_raw"],
            ),
            use_container_width=True,
        )
