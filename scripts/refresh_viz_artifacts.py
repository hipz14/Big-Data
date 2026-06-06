"""Cap nhat metric tong hop THAT trong results_summary.json tu test_eval_subset.npz.

Khong can GCS neu model va test_eval_subset.npz da co san.
De tao test_eval_subset.npz: python real_estate_pipeline.py
"""

import json
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from real_estate_inference import MODEL_DIR, compute_ensemble_test_metrics

RESULTS_PATH = os.path.join(MODEL_DIR, "results_summary.json")


def load_results() -> dict:
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    ensemble = compute_ensemble_test_metrics()
    if ensemble is None:
        print(
            "Missing test_eval_subset.npz or models not loaded.\n"
            "Run: python real_estate_pipeline.py"
        )
        sys.exit(1)

    updated = load_results()
    updated["ensemble"] = {
        "test_r2": ensemble["test_r2"],
        "test_mae": ensemble["test_mae"],
        "test_mape": ensemble["test_mape"],
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(updated, f, indent=2, ensure_ascii=False)

    print(f"Updated TRUE ensemble metrics in {RESULTS_PATH}")
    print(
        f"  R2={ensemble['test_r2']:.4f}  MAPE={ensemble['test_mape']:.2f}%  "
        f"MAE={ensemble['test_mae']:,}"
    )


if __name__ == "__main__":
    main()
