"""Collects the numbers shown on the results page from artifacts/ into site/data.json.

python site/build_data.py           writes the file
python site/build_data.py --check   fails if the file or the README is out of date
"""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
OUTPUT = ROOT / "site" / "data.json"


def rows(name):
    with open(ARTIFACTS / f"{name}.csv", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def number(text):
    return round(float(text), 4)


def collect():
    run = json.loads((ARTIFACTS / "run_info.json").read_text(encoding="utf-8"))
    confusion = [[int(value) for value in list(row.values())[1:]] for row in rows("confusion_matrix_raw")]
    return {
        "records": {key: run[f"n_{key}"] for key in ("original", "retained", "train", "test")},
        "finalModel": run["final_model"],
        "confusion": confusion,
        "metrics": {
            row["metric"]: [number(row["value"]), number(row["ci95_low"]), number(row["ci95_high"])]
            for row in rows("test_metrics")
        },
        "perClass": [
            {
                "name": row["derived_class"],
                "precision": number(row["precision"]),
                "recall": number(row["recall"]),
                "recallInterval": [number(row["recall_ci95_exact_low"]), number(row["recall_ci95_exact_high"])],
                "support": int(row["support"]),
            }
            for row in rows("test_per_class")
        ],
        "models": [
            {"name": row["model"], "macroF1": number(row["macro_f1_mean"]), "sd": number(row["macro_f1_std"])}
            for row in rows("cv_model_comparison")
        ],
        "importance": [
            {"name": row["feature"], "drop": number(row["importance_mean"]), "sd": number(row["importance_std"])}
            for row in rows("permutation_importance")
        ],
    }


def check(data):
    problems = []
    if json.loads(OUTPUT.read_text(encoding="utf-8")) != data:
        problems.append("site/data.json does not match artifacts/. Run: python site/build_data.py")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for name, values in data["metrics"].items():
        line = f"| {name} | " + " | ".join(f"{value:.4f}" for value in values) + " |"
        if line not in readme:
            problems.append(f"README.md does not contain: {line}")
    if sum(map(sum, data["confusion"])) != data["records"]["test"]:
        problems.append("The confusion matrix does not add up to the number of test records")
    return problems


if __name__ == "__main__":
    collected = collect()
    if "--check" in sys.argv:
        found = check(collected)
        sys.exit("\n".join(found) if found else 0)
    OUTPUT.write_text(json.dumps(collected, indent=1) + "\n", encoding="utf-8", newline="\n")
