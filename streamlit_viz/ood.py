"""Kiểm tra input có thể nằm ngoài phân phối train."""

from real_estate_inference import VALUE_NORMALIZERS, label_encoders, mappings, normalize_input
from streamlit_viz.ui_options import display_label

AREA_TRAIN_P5 = 25.0
AREA_TRAIN_P95 = 220.0
BEDROOM_TRAIN_MAX = 8
FLOOR_TRAIN_MAX = 12


def _encoded_key(col: str, value: str) -> str | None:
    le = label_encoders[col]
    if value not in le.classes_:
        return None
    return str(int(le.transform([value])[0]))


def check_input_ood(input_dict: dict) -> list[str]:
    row = normalize_input(input_dict)
    warnings: list[str] = []

    area = float(row["area_m2"])
    if area < AREA_TRAIN_P5 or area > AREA_TRAIN_P95:
        warnings.append(
            f"Diện tích {area:.0f} m² nằm ngoài vùng train phổ biến "
            f"({AREA_TRAIN_P5:.0f}-{AREA_TRAIN_P95:.0f} m²). Dự đoán có thể kém tin cậy."
        )

    if int(row["bedroom_count"]) > BEDROOM_TRAIN_MAX:
        warnings.append(
            f"Số phòng ngủ ({row['bedroom_count']}) vượt ngưỡng train phổ biến (≤ {BEDROOM_TRAIN_MAX})."
        )

    if int(row["floor_count"]) > FLOOR_TRAIN_MAX:
        warnings.append(
            f"Số tầng ({row['floor_count']}) vượt ngưỡng train phổ biến (≤ {FLOOR_TRAIN_MAX})."
        )

    district = str(row["district_raw"])
    if district not in label_encoders["district_raw"].classes_:
        warnings.append(f"Quận '{display_label(district)}' không có trong dữ liệu train.")
    else:
        district_key = _encoded_key("district_raw", district)
        property_type = str(row["property_type_group"])
        property_key = _encoded_key("property_type_group", property_type)
        if property_key is None:
            warnings.append(f"Loại BĐS '{display_label(property_type)}' không có trong dữ liệu train.")
        elif district_key is not None:
            combo_key = f"{district_key}_{property_key}"
            if combo_key not in mappings["dist_type_median"]:
                warnings.append(
                    f"Ít hoặc không có mẫu train cho {display_label(district)} + {display_label(property_type)}."
                )

    for col in ["seller_type", "furniture_level", "direction", "car_access_type"]:
        raw_value = input_dict.get(col)
        normalized = VALUE_NORMALIZERS[col].get(raw_value, raw_value)
        le = label_encoders[col]
        if str(normalized) not in le.classes_ and "unknown" not in le.classes_:
            warnings.append(f"Giá trị '{display_label(str(raw_value))}' cho {col} chưa thấy trong train.")

    return warnings


def check_scenario_ood(base_input: dict, area_range: tuple[int, int], districts: list[str]) -> list[str]:
    warnings = check_input_ood(base_input)
    lo, hi = area_range
    if lo < AREA_TRAIN_P5 or hi > AREA_TRAIN_P95:
        warnings.append(
            f"Khoảng diện tích what-if ({lo}-{hi} m²) vượt vùng train phổ biến "
            f"({AREA_TRAIN_P5:.0f}-{AREA_TRAIN_P95:.0f} m²)."
        )
    for district in districts:
        if district not in label_encoders["district_raw"].classes_:
            warnings.append(f"Quận '{display_label(district)}' trong so sánh không có trong train.")
    return list(dict.fromkeys(warnings))
