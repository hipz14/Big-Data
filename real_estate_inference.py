import json
import os

import joblib
import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
PROJECT_DIR = os.path.dirname(__file__)
TEST_EVAL_SUBSET_CANDIDATES = [
    os.path.join(PROJECT_DIR, "test_eval_subset.npz"),
    os.path.join(MODEL_DIR, "test_eval_subset.npz"),
]

DISTRICT_TIER_MAP = {
    "Hoàn Kiếm": "inner",
    "Ba Đình": "inner",
    "Đống Đa": "inner",
    "Hai Bà Trưng": "inner",
    "Cầu Giấy": "middle",
    "Cau Giay": "middle",
    "Tây Hồ": "middle",
    "Thanh Xuân": "middle",
    "Thanh Xuan": "middle",
    "Hoàng Mai": "middle",
    "Từ Liêm": "middle",
    "Long Biên": "middle",
    "Hà Đông": "outer",
    "Ha Dong": "outer",
}

DISTRICT_MAPPING = {
    "Quận Cầu Giấy": "Cầu Giấy",
    "Quận Ba Đình": "Ba Đình",
    "Ba Dinh": "Ba Đình",
    "Quận Đống Đa": "Đống Đa",
    "Dong Da": "Đống Đa",
    "Quận Hoàn Kiếm": "Hoàn Kiếm",
    "Hoan Kiem": "Hoàn Kiếm",
    "Quận Tây Hồ": "Tây Hồ",
    "Quận Thanh Xuân": "Thanh Xuân",
    "Quận Hai Bà Trưng": "Hai Bà Trưng",
    "Quận Hà Đông": "Hà Đông",
    "Quận Hoàng Mai": "Hoàng Mai",
    "Quận Bắc Từ Liêm": "Từ Liêm",
    "Quận Nam Từ Liêm": "Từ Liêm",
    "Nam Từ Liêm": "Từ Liêm",
    "Quận Long Biên": "Long Biên",
    "Long Bien": "Long Biên",
}

CAT_COLS = [
    "property_type_group",
    "district_raw",
    "seller_type",
    "furniture_level",
    "direction",
    "car_access_type",
    "district_tier",
]

VALUE_NORMALIZERS = {
    "property_type_group": {
        "Chung cư": "apartment",
        "Căn hộ chung cư": "apartment",
        "apartment": "apartment",
        "Nhà mặt phố": "house",
        "Nhà riêng": "house",
        "Nhà phố / nhà riêng": "house",
        "house": "house",
        "Đất": "land",
        "land": "land",
        "Biệt thự/Liền kề": "villa_townhouse",
        "Biệt thự / Nhà liền kề": "villa_townhouse",
        "Biệt thự / liền kề": "villa_townhouse",
        "villa": "villa_townhouse",
        "villa_townhouse": "villa_townhouse",
    },
    "seller_type": {
        "Chính chủ": "owner",
        "Cá nhân": "owner",
        "Chính chủ / cá nhân": "owner",
        "individual": "owner",
        "owner": "owner",
        "Môi giới": "broker",
        "Môi giới / Công ty": "broker",
        "Môi giới / chủ đầu tư": "broker",
        "Chủ đầu tư": "broker",
        "agency": "broker",
        "broker": "broker",
        "None": "None",
        "unknown": "None",
        "Không rõ": "None",
    },
    "furniture_level": {
        "Đầy đủ": "full",
        "full": "full",
        "Cơ bản": "basic",
        "basic": "basic",
        "Trống": "none",
        "Không có": "none",
        "none": "none",
        "Không rõ": "unknown",
        "unknown": "unknown",
        "mentioned": "mentioned",
        "raw": "raw",
    },
    "direction": {
        "Đông": "dong",
        "dong": "dong",
        "Tây": "tay",
        "tay": "tay",
        "Nam": "nam",
        "nam": "nam",
        "Bắc": "bac",
        "bac": "bac",
        "Đông Nam": "dong_nam",
        "dong_nam": "dong_nam",
        "Tây Nam": "tay_nam",
        "tay_nam": "tay_nam",
        "Đông Bắc": "dong_bac",
        "dong_bac": "dong_bac",
        "Tây Bắc": "tay_bac",
        "tay_bac": "tay_bac",
        "unknown": "unknown",
        "Không rõ": "unknown",
    },
    "car_access_type": {
        "Hẻm": "none",
        "Hẻm / không ô tô": "none",
        "alley": "none",
        "Không có": "none",
        "none": "none",
        "Hẻm ô tô": "car_can_pass",
        "Hẻm ô tô đi qua": "car_can_pass",
        "car_alley": "car_can_pass",
        "car_can_pass": "car_can_pass",
        "Mặt phố": "car_can_park",
        "Mặt phố / ô tô đỗ": "car_can_park",
        "frontage": "car_can_park",
        "car_can_park": "car_can_park",
        "Ô tô vào nhà": "car_can_enter",
        "car_can_enter": "car_can_enter",
        "unknown": "unknown",
        "Không rõ": "unknown",
    },
}


def _load_json(filename: str):
    with open(os.path.join(MODEL_DIR, filename), "r", encoding="utf-8") as f:
        return json.load(f)


def load_artifacts():
    import xgboost as xgb

    loaded_models = {}
    for name in ["lgb", "xgb", "cat"]:
        if name == "xgb":
            model = xgb.XGBRegressor()
            model.load_model(os.path.join(MODEL_DIR, "model_global_xgb.json"))
            loaded_models[name] = model
        else:
            loaded_models[name] = joblib.load(os.path.join(MODEL_DIR, f"model_global_{name}.pkl"))

    return {
        "models": loaded_models,
        "label_encoders": joblib.load(os.path.join(MODEL_DIR, "label_encoders.pkl")),
        "features_list": _load_json("features_list.json"),
        "mappings": _load_json("inference_mappings.json"),
        "results": _load_json("results_summary.json"),
    }


_ARTIFACTS = load_artifacts()
models = _ARTIFACTS["models"]
label_encoders = _ARTIFACTS["label_encoders"]
features_list = _ARTIFACTS["features_list"]
mappings = _ARTIFACTS["mappings"]
results = _ARTIFACTS["results"]


def normalize_input(row_dict: dict) -> dict:
    row = row_dict.copy()
    if "district_raw" in row:
        row["district_raw"] = DISTRICT_MAPPING.get(row["district_raw"], row["district_raw"])

    for col, normalizer in VALUE_NORMALIZERS.items():
        if col in row:
            row[col] = normalizer.get(row[col], row[col])

    return row


def _encoded_key(col: str, value) -> str | None:
    le = label_encoders[col]
    val_str = str(value)
    if val_str not in le.classes_:
        return None
    return str(int(le.transform([val_str])[0]))


def _encode_category(col: str, value) -> int:
    le = label_encoders[col]
    val_str = str(value)
    if val_str in le.classes_:
        return int(le.transform([val_str])[0])
    if "unknown" in le.classes_:
        return int(le.transform(["unknown"])[0])
    valid = ", ".join(map(str, le.classes_))
    raise ValueError(f"Unsupported value for {col}: {value!r}. Valid values: {valid}")


def prepare_row(row_dict: dict):
    row = normalize_input(row_dict)

    row["district_tier"] = DISTRICT_TIER_MAP.get(row["district_raw"], "outer")

    district_key = _encoded_key("district_raw", row["district_raw"])
    property_type_key = _encoded_key("property_type_group", row["property_type_group"])

    row["district_price_rank"] = mappings["district_rank_map"].get(district_key, 1.0)
    row["district_median_price"] = mappings["dist_median"].get(district_key, mappings["global_median"])

    type_key = f"{district_key}_{property_type_key}" if district_key is not None and property_type_key is not None else None
    row["district_type_median_price"] = mappings["dist_type_median"].get(type_key, mappings["global_median"])
    row["price_per_segment_median"] = row["district_median_price"] / mappings["global_median"]

    row["area_x_floor"] = row["area_m2"] * row["floor_count"]
    row["area_x_frontage"] = row["area_m2"] * row["frontage_width"]
    row["bedroom_per_floor"] = row["bedroom_count"] / (row["floor_count"] + 1)

    for col in CAT_COLS:
        if col in row:
            row[col] = _encode_category(col, row[col])

    return np.array([row[f] for f in features_list]).reshape(1, -1)


def predict_price(input_dict: dict, include_weights: bool = False) -> dict:
    X = prepare_row(input_dict)

    preds = {}
    weights = {}
    for name in ["lgb", "xgb", "cat"]:
        pred_log = models[name].predict(X)[0]
        preds[name] = float(np.expm1(pred_log))
        weights[name] = max(results[name]["test_r2"], 0)

    total_w = sum(weights.values())
    if total_w == 0:
        total_w = 1
        weights = {k: 1 / 3 for k in preds}

    ensemble = sum(preds[k] * weights[k] / total_w for k in preds)
    response = {
        "predicted_price_vnd": round(ensemble),
        "price_range": {
            "low": round(min(preds.values())),
            "high": round(max(preds.values())),
        },
        "model_predictions": {
            "lightgbm": round(preds["lgb"]),
            "xgboost": round(preds["xgb"]),
            "catboost": round(preds["cat"]),
        },
    }

    if include_weights:
        response["weights"] = {
            "lightgbm": round(weights["lgb"] / total_w, 3),
            "xgboost": round(weights["xgb"] / total_w, 3),
            "catboost": round(weights["cat"] / total_w, 3),
        }

    return response


def predict_batch_prices(input_dicts: list[dict]) -> list[int]:
    if not input_dicts:
        return []

    X = np.vstack([prepare_row(row_dict) for row_dict in input_dicts])

    preds = {}
    weights = {}
    for name in ["lgb", "xgb", "cat"]:
        preds[name] = models[name].predict(X)
        weights[name] = max(results[name]["test_r2"], 0)

    total_w = sum(weights.values())
    if total_w == 0:
        total_w = 1
        weights = {k: 1 / 3 for k in preds}

    ensembles = []
    for i in range(len(input_dicts)):
        pred_vals = {name: float(np.expm1(preds[name][i])) for name in preds}
        ensemble = sum(pred_vals[k] * weights[k] / total_w for k in pred_vals)
        ensembles.append(round(ensemble))
    return ensembles


def get_ensemble_weights() -> dict[str, float]:
    raw = {name: max(results[name]["test_r2"], 0) for name in ["lgb", "xgb", "cat"]}
    total_w = sum(raw.values())
    if total_w == 0:
        return {name: 1 / 3 for name in raw}
    return {name: raw[name] / total_w for name in raw}


def get_test_eval_subset_path() -> str | None:
    for path in TEST_EVAL_SUBSET_CANDIDATES:
        if os.path.exists(path):
            return path
    return None


def load_test_eval_subset() -> tuple[np.ndarray, np.ndarray] | None:
    subset_path = get_test_eval_subset_path()
    if not subset_path:
        return None

    data = np.load(subset_path, allow_pickle=True)
    X = np.asarray(data["X"], dtype=float)
    if "y_log" in data:
        y_log = np.asarray(data["y_log"], dtype=float)
    elif "y" in data:
        y = np.asarray(data["y"], dtype=float)
        y_log = np.log1p(y) if float(np.nanmedian(y)) > 1000 else y
    else:
        raise KeyError("test_eval_subset.npz must contain either 'y_log' or 'y'.")

    if X.shape[1] != len(features_list):
        raise ValueError(
            f"test_eval_subset.npz has {X.shape[1]} features, expected {len(features_list)}."
        )
    return X, y_log


def compute_ensemble_test_metrics() -> dict | None:
    """Evaluate weighted ensemble on saved test subset if artifact exists."""
    subset = load_test_eval_subset()
    if subset is None:
        return None

    from sklearn.metrics import mean_absolute_error, r2_score

    X, y_log = subset
    weights = get_ensemble_weights()

    ensemble_pred = np.zeros(len(y_log))
    for name in ["lgb", "xgb", "cat"]:
        pred = np.expm1(models[name].predict(X))
        ensemble_pred += pred * weights[name]

    y_true = np.expm1(y_log)
    mape = float(np.mean(np.abs((y_true - ensemble_pred) / y_true)) * 100)
    return {
        "test_r2": round(float(r2_score(y_true, ensemble_pred)), 4),
        "test_mae": round(float(mean_absolute_error(y_true, ensemble_pred))),
        "test_mape": round(mape, 2),
    }


def get_market_context(input_dict: dict) -> dict:
    X = prepare_row(input_dict)
    feature_map = dict(zip(features_list, X.flatten()))
    return {
        "district_median_price": float(feature_map["district_median_price"]),
        "district_type_median_price": float(feature_map["district_type_median_price"]),
        "global_median": float(mappings["global_median"]),
    }
