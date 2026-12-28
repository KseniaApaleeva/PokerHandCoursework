
import json
from itertools import product

import pandas as pd

from xgb_model import create_xgb_model
from tree_cv import load_train_folds, run_cv

from rf_tuning import (
    RESULTS,
    read_summary,
    extract_metrics,
    select_best
)


def main():

    comparison = []

    for mode in ["raw", "engineered", "combined"]:

        comparison.append({
            "feature_mode": mode,
            **extract_metrics(read_summary(f"xgb_pilot_{mode}"))
        })

    pd.DataFrame(comparison).to_csv(
        RESULTS / "xgb_feature_comparison.csv",
        index=False
    )

    data = load_train_folds()
    rows = []

    def experiment(trees, depth, rate, weight=None):

        params = {
            "feature_mode": "engineered",
            "n_estimators": trees,
            "max_depth": depth,
            "learning_rate": rate,
            "class_weight": weight,
            "random_state": 42
        }

        if (
            trees == 50
            and depth == 5
            and rate == 0.2
            and weight is None
        ):
            experiment_id = "xgb_pilot_engineered"

        else:
            experiment_id = (
                f"xgb_n{trees}_d{depth}_lr{rate}_w{weight}"
            )

        print(f"\nExperiment: {experiment_id}", flush=True)

        summary_path = RESULTS / experiment_id / "summary.csv"

        if summary_path.exists():

            summary = read_summary(experiment_id)

        else:

            _, _, summary = run_cv(
                create_xgb_model(**params),
                experiment_id,
                "XGBoost",
                data=data
            )

        result = {
            "experiment_id": experiment_id,
            **params,
            **extract_metrics(summary)
        }

        rows.append(result)

        pd.DataFrame(rows).to_csv(
            RESULTS / "xgb_tuning_results.csv",
            index=False
        )

        return result

    # Этап 1. Подбор гиперпараметров
    for trees, depth, rate in product(
        [50, 100],
        [3, 5],
        [0.1, 0.2]
    ):

        experiment(trees, depth, rate)

    best_structure = select_best(rows)

    # Этап 2. Балансировка
    experiment(
        best_structure["n_estimators"],
        best_structure["max_depth"],
        best_structure["learning_rate"],
        "balanced"
    )

    best = select_best(rows)

    best_params = {
        key: best[key]
        for key in [
            "feature_mode",
            "n_estimators",
            "max_depth",
            "learning_rate",
            "class_weight",
            "random_state"
        ]
    }

    with open(
        RESULTS / "xgb_best_params.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(best_params, file, indent=4)

    pd.DataFrame([best]).to_csv(
        RESULTS / "xgb_best_params.csv",
        index=False
    )

    print("\nALL RESULTS:")
    print(pd.DataFrame(rows).to_string(index=False))

    print("\nBEST PARAMETERS:")
    print(best_params)

    print("\nBEST MACRO-F1:", best["Macro-F1"])


if __name__ == "__main__":
    main()
