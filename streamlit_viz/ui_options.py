from __future__ import annotations

from real_estate_inference import label_encoders


PROPERTY_TYPE_OPTIONS = [
    ("apartment", "Chung cư"),
    ("house", "Nhà phố / nhà riêng"),
    ("land", "Đất"),
    ("villa_townhouse", "Biệt thự / liền kề"),
]

SELLER_TYPE_OPTIONS = [
    ("owner", "Chính chủ / cá nhân"),
    ("broker", "Môi giới / chủ đầu tư"),
    ("None", "Không rõ"),
]

FURNITURE_OPTIONS = [
    ("full", "Đầy đủ"),
    ("basic", "Cơ bản"),
    ("none", "Trống"),
    ("unknown", "Không rõ"),
]

DIRECTION_OPTIONS = [
    ("dong", "Đông"),
    ("tay", "Tây"),
    ("nam", "Nam"),
    ("bac", "Bắc"),
    ("dong_nam", "Đông Nam"),
    ("tay_nam", "Tây Nam"),
    ("dong_bac", "Đông Bắc"),
    ("tay_bac", "Tây Bắc"),
    ("unknown", "Không rõ"),
]

CAR_ACCESS_OPTIONS = [
    ("none", "Hẻm / không ô tô"),
    ("car_can_pass", "Hẻm ô tô đi qua"),
    ("car_can_park", "Mặt phố / ô tô đỗ"),
    ("car_can_enter", "Ô tô vào nhà"),
    ("unknown", "Không rõ"),
]

DISTRICT_ALIASES = {
    "Cau Giay": "Cầu Giấy",
    "Ha Dong": "Hà Đông",
    "Hai Ba Trung": "Hai Bà Trưng",
    "Thanh Xuan": "Thanh Xuân",
}

DISPLAY_LOOKUP = dict(
    PROPERTY_TYPE_OPTIONS
    + SELLER_TYPE_OPTIONS
    + FURNITURE_OPTIONS
    + DIRECTION_OPTIONS
    + CAR_ACCESS_OPTIONS
)


def display_label(value: str) -> str:
    return DISPLAY_LOOKUP.get(str(value), DISTRICT_ALIASES.get(str(value), str(value)))


def get_model_districts() -> list[str]:
    districts = [str(d) for d in label_encoders["district_raw"].classes_]
    return sorted(districts, key=lambda d: display_label(d))


def option_values(options: list[tuple[str, str]]) -> list[str]:
    return [value for value, _ in options]


def label_for_option(value: str, options: list[tuple[str, str]]) -> str:
    return dict(options).get(value, display_label(value))
