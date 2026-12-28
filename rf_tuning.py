
import json
from pathlib import Path
from itertools import product

import pandas as pd

from random_forest import create_rf_model
from tree_cv import load_train_folds, run_cv


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "max_models"


def read_summary(experiment_id):

    return pd.read_csv(
        RESULTS / experiment_id / "summary.csv",
        index_col=0
    )


def extract_metrics(summary):

    return {
        "Accuracy": summary.loc["Accuracy", "mean"],
        "Macro-F1": summary.loc["Macro-F1", "mean"],
        "Macro-F1 std": summary.loc["Macro-F1", "std"],
        "Weighted-F1": summary.loc["Weighted-F1", "mean"],
        "Balanced Accuracy": summary.loc["Balanced Accuracy", "mean"],
        "fit_time_seconds": summary.loc["fit_time_seconds", "mean"]
    }


def select_best(rows):

    return sorted(
        rows,
        key=lambda row: (
            -row["Macro-F1"],
            row["Macro-F1 std"],
            row["fit_time_seconds"]
        )
    )[0]


def main():

    comparison = []

    for mode in ["raw", "engineered", "combined"]:

        comparison.append({
            "feature_mode": mode,
            **extract_metrics(read_summary(f"rf_pilot_{mode}"))
        })

    pd.DataFrame(comparison).to_csv(
        RESULTS / "rf_feature_comparison.csv",
        index=False
    )

    data = load_train_folds()
    rows = []

    def experiment(trees, depth, weight=None):

        params = {
            "feature_mode": "engineered",
            "n_estimators": trees,
            "max_depth": depth,
            "class_weight": weight,
            "random_state": 42
        }

        if trees == 40 and depth == 16 and weight is None:
            experiment_id = "rf_pilot_engineered"
        else:
            experiment_id = f"rf_n{trees}_d{depth}_w{weight}"

        print(f"\nExperiment: {experiment_id}", flush=True)

        summary_path = RESULTS / experiment_id / "summary.csv"

        if summary_path.exists():
            summary = read_summary(experiment_id)
        else:
            _, _, summary = run_cv(
                create_rf_model(**params),
                experiment_id,
                "Random Forest",
                data=data
            )

        result = {
            "experiment_id": experiment_id,
            **params,
            **extract_metrics(summary)
        }

        rows.append(result)

        pd.DataFrame(rows).to_csv(
            RESULTS / "rf_tuning_results.csv",
            index=False
        )

        return result

    # Этап 1. Подбор параметров деревьев
    for trees, depth in product(
        [40, 100],
        [8, 16, None]
    ):
        experiment(trees, depth)

    best_structure = select_best(rows)

    # Этап 2. Исследование балансировки
    for weight in ["balanced", "balanced_subsample"]:

        experiment(
            best_structure["n_estimators"],
            best_structure["max_depth"],
            weight
        )

    best = select_best(rows)

    best_params = {
        key: best[key]
        for key in [
            "feature_mode",
            "n_estimators",
            "max_depth",
            "class_weight",
            "random_state"
        ]
    }

    with open(
        RESULTS / "rf_best_params.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(best_params, file, indent=4)

    pd.DataFrame([best]).to_csv(
        RESULTS / "rf_best_params.csv",
        index=False
    )

    print("\nALL RESULTS:")
    print(pd.DataFrame(rows).to_string(index=False))

    print("\nBEST PARAMETERS:")
    print(best_params)

    print("\nBEST MACRO-F1:", best["Macro-F1"])


if __name__ == "__main__":
    main()
