from __future__ import annotations

from streamlit_viz.formatters import format_vnd_per_m2
from streamlit_viz.ui_options import (
    CAR_ACCESS_OPTIONS,
    FURNITURE_OPTIONS,
    PROPERTY_TYPE_OPTIONS,
    display_label,
    label_for_option,
)


def price_per_m2(price: float, area_m2: float) -> float:
    if not price or not area_m2:
        return 0.0
    return float(price) / float(area_m2)


def price_per_m2_million(price: float, area_m2: float) -> float:
    return price_per_m2(price, area_m2) / 1_000_000


def build_business_rules(input_payload: dict, prediction: dict, market: dict) -> list[dict]:
    predicted = prediction["predicted_price_vnd"]
    area = float(input_payload["area_m2"])
    ppm2 = price_per_m2_million(predicted, area)
    district_ppm2 = price_per_m2_million(market["district_median_price"], area)
    spread = prediction["price_range"]["high"] - prediction["price_range"]["low"]
    spread_pct = spread / max(predicted, 1) * 100

    rules: list[dict] = []
    delta_text = "cao hơn" if ppm2 >= district_ppm2 else "thấp hơn"
    tone = "positive" if ppm2 <= district_ppm2 * 1.05 else "watch"
    rules.append(
        {
            "title": "Vị thế giá/m²",
            "tone": tone,
            "body": (
                f"Giá/m² là {format_vnd_per_m2(predicted, area)}, {delta_text} tham chiếu quận "
                f"({format_vnd_per_m2(market['district_median_price'], area)})."
            ),
        }
    )

    if input_payload.get("has_red_pink_book"):
        rules.append(
            {
                "title": "Pháp lý",
                "tone": "positive",
                "body": "Có sổ đỏ/sổ hồng; tín hiệu này thường hỗ trợ thanh khoản và giảm rủi ro giao dịch.",
            }
        )
    else:
        rules.append(
            {
                "title": "Pháp lý",
                "tone": "negative",
                "body": "Chưa có tín hiệu sổ đỏ/sổ hồng; nên xem đây là điểm cần kiểm chứng trước khi so sánh giá.",
            }
        )

    frontage = float(input_payload.get("frontage_width", 0))
    car_access = input_payload.get("car_access_type")
    if frontage >= 4.0 and car_access in {"car_can_park", "car_can_enter", "car_can_pass"}:
        body = "Mặt tiền và khả năng tiếp cận ô tô tốt; phù hợp nhóm nhà phố/kinh doanh hơn mức trung bình."
        tone = "positive"
    elif frontage < 3.0 or car_access == "none":
        body = "Mặt tiền hẹp hoặc không thuận ô tô; đây là ràng buộc thanh khoản quan trọng trong định giá nhà đất."
        tone = "watch"
    else:
        body = "Mặt tiền và lối vào ở mức trung tính; nên so sánh thêm với các căn cùng hẻm/phố."
        tone = "watch"
    rules.append({"title": "Thanh khoản lối vào", "tone": tone, "body": body})

    property_type = input_payload.get("property_type_group")
    floor_count = int(input_payload.get("floor_count", 0))
    if property_type in {"house", "villa_townhouse"} and floor_count >= 4:
        rules.append(
            {
                "title": "Hiệu quả khai thác",
                "tone": "positive",
                "body": "Số tầng cao tạo thêm diện tích sử dụng; cần kiểm tra chất lượng xây dựng và khả năng cho thuê.",
            }
        )
    elif property_type == "apartment":
        rules.append(
            {
                "title": "Phân khúc căn hộ",
                "tone": "watch",
                "body": "Với căn hộ, diện tích, nội thất và pháp lý thường quan trọng hơn số tầng nhập vào mô hình.",
            }
        )

    if spread_pct > 30:
        rules.append(
            {
                "title": "Độ bất định model",
                "tone": "negative",
                "body": f"Ba model phân kỳ {spread_pct:.1f}%; nên diễn giải kết quả như vùng tham khảo, không phải giá chốt.",
            }
        )
    else:
        rules.append(
            {
                "title": "Độ nhất quán model",
                "tone": "positive",
                "body": f"Ba model phân kỳ {spread_pct:.1f}%; mức bất đồng tương đối kiểm soát được cho mục tiêu demo.",
            }
        )

    return rules[:6]


def scenario_name(base: dict, override: dict, fallback: str) -> str:
    labels = []
    option_groups = {
        "property_type_group": PROPERTY_TYPE_OPTIONS,
        "furniture_level": FURNITURE_OPTIONS,
        "car_access_type": CAR_ACCESS_OPTIONS,
    }
    for key in ["district_raw", "property_type_group", "furniture_level", "car_access_type"]:
        if key in override and override[key] != base.get(key):
            if key in option_groups:
                labels.append(label_for_option(str(override[key]), option_groups[key]))
            else:
                labels.append(display_label(str(override[key])))
    for key, suffix in [("area_m2", "m²"), ("floor_count", " tầng"), ("frontage_width", "m MT")]:
        if key in override and override[key] != base.get(key):
            labels.append(f"{override[key]}{suffix}")
    return " · ".join(labels[:3]) or fallback
