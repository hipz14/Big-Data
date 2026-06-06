def format_vnd(value: float) -> str:
    return f"{int(round(value)):,} ₫".replace(",", ".")


def format_vnd_compact(value: float) -> str:
    if value is None:
        return "—"
    if value >= 1_000_000_000:
        return f"{value / 1_000_000_000:.2f} tỷ"
    if value >= 1_000_000:
        return f"{value / 1_000_000:.0f} triệu"
    return format_vnd(value)


def format_vnd_per_m2(total_price: float, area_m2: float) -> str:
    if not total_price or not area_m2:
        return "—"
    return f"{total_price / area_m2 / 1_000_000:.1f} triệu/m²"


def format_vnd_delta(value: float) -> str:
    if value is None or value == 0:
        return "0"
    sign = "+" if value > 0 else "−"
    return f"{sign}{format_vnd_compact(abs(value))}"
