import json
import os

import pandas as pd

from real_estate_inference import MODEL_DIR, compute_ensemble_test_metrics, get_ensemble_weights
from streamlit_viz.formatters import format_vnd_compact

MODEL_DISPLAY = {
    "lgb": "LightGBM",
    "xgb": "XGBoost",
    "cat": "CatBoost",
}

PROXY_NOTE_PREFIX = "proxy_"


def load_results_summary() -> dict:
    path = os.path.join(MODEL_DIR, "results_summary.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def is_proxy_ensemble_block(block: dict | None) -> bool:
    if not block:
        return False
    note = block.get("note", "")
    return isinstance(note, str) and note.startswith(PROXY_NOTE_PREFIX)


def _weighted_proxy_metrics(results: dict) -> dict:
    weights = get_ensemble_weights()
    model_keys = list(weights.keys())
    return {
        "test_r2": round(sum(weights[k] * results[k]["test_r2"] for k in model_keys), 4),
        "test_mae": round(sum(weights[k] * results[k]["test_mae"] for k in model_keys)),
        "test_mape": round(sum(weights[k] * results[k]["test_mape"] for k in model_keys), 2),
    }


def get_ensemble_status() -> dict:
    """Phân biệt ensemble test thật và ước lượng proxy."""
    results = load_results_summary()
    json_ensemble = results.get("ensemble")
    if json_ensemble and not is_proxy_ensemble_block(json_ensemble):
        return {"source": "json", "metrics": json_ensemble, "is_true_ensemble": True, "is_proxy": False}

    computed = compute_ensemble_test_metrics()
    if computed:
        return {"source": "test_subset", "metrics": computed, "is_true_ensemble": True, "is_proxy": False}

    if json_ensemble and is_proxy_ensemble_block(json_ensemble):
        return {"source": "json_proxy", "metrics": json_ensemble, "is_true_ensemble": False, "is_proxy": True}

    return {
        "source": "computed_proxy",
        "metrics": _weighted_proxy_metrics(results),
        "is_true_ensemble": False,
        "is_proxy": True,
    }


def get_quality_summary() -> dict:
    results = load_results_summary()
    status = get_ensemble_status()
    weights = get_ensemble_weights()
    model_keys = list(weights.keys())

    proxy_metrics = _weighted_proxy_metrics(results)
    best_key = min(model_keys, key=lambda k: results[k]["test_mape"])

    summary = {
        "r2_proxy": proxy_metrics["test_r2"],
        "mape_proxy": proxy_metrics["test_mape"],
        "mae_proxy": proxy_metrics["test_mae"],
        "has_true_ensemble": status["is_true_ensemble"],
        "has_proxy_ensemble": status["is_proxy"],
        "ensemble_source": status["source"],
        "best_model_key": best_key,
        "best_model_name": MODEL_DISPLAY[best_key],
        "best_model_r2": results[best_key]["test_r2"],
        "best_model_mape": results[best_key]["test_mape"],
        "weights": weights,
    }

    metrics = status["metrics"]
    summary["ensemble_r2"] = metrics["test_r2"]
    summary["ensemble_mape"] = metrics["test_mape"]
    summary["ensemble_mae"] = metrics.get("test_mae", proxy_metrics["test_mae"])
    return summary


def get_results_for_charts() -> dict:
    summary = get_quality_summary()
    merged = dict(load_results_summary())

    if "ensemble" in merged and is_proxy_ensemble_block(merged["ensemble"]):
        del merged["ensemble"]

    if summary["has_true_ensemble"]:
        merged["ensemble"] = {
            "test_r2": summary["ensemble_r2"],
            "test_mape": summary["ensemble_mape"],
        }

    if not summary["has_true_ensemble"]:
        merged["proxy_weighted"] = {
            "test_r2": round(summary["r2_proxy"], 4),
            "test_mape": round(summary["mape_proxy"], 2),
        }
    return merged


def get_model_comparison_table() -> pd.DataFrame:
    results = load_results_summary()
    summary = get_quality_summary()
    rows = []
    for key, name in MODEL_DISPLAY.items():
        m = results[key]
        rows.append(
            {
                "Model": name,
                "R² (test)": f"{m['test_r2']:.3f}",
                "MAPE (test)": f"{m['test_mape']:.1f}%",
                "MAE (test)": format_vnd_compact(m["test_mae"]),
            }
        )

    label = "Ensemble (test)" if summary["has_true_ensemble"] else "Ước lượng có trọng số"
    rows.append(
        {
            "Model": label,
            "R² (test)": f"{summary['ensemble_r2']:.3f}",
            "MAPE (test)": f"{summary['ensemble_mape']:.1f}%",
            "MAE (test)": format_vnd_compact(summary["ensemble_mae"]),
        }
    )
    return pd.DataFrame(rows)
