
import json
from pathlib import Path

import pandas as pd
import numpy as np
import joblib
import xgboost
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from random_forest import create_rf_model
from xgb_model import create_xgb_model
from tree_cv import load_train_folds
from final_evaluation import fit_and_save


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "max_models"
PLOTS = ROOT / "plots" / "max_models"


def save_importance(model, X, name, experiment_id):

    transformer = model.named_steps["features"]

    if transformer == "passthrough":
        names = X.columns
    else:
        names = transformer.transform(X.head(1)).columns

    values = model.named_steps["classifier"].feature_importances_

    importance = pd.DataFrame({
        "feature": names,
        "importance": values
    }).sort_values("importance", ascending=False)

    importance.to_csv(
        ROOT / "results" / experiment_id / "feature_importance.csv",
        index=False
    )

    ordered = importance.sort_values("importance")

    fig, ax = plt.subplots(figsize=(11, 7))

    ax.barh(
        ordered["feature"],
        ordered["importance"],
        color="steelblue"
    )

    ax.set_xlabel("Feature importance")
    ax.set_title(f"{name}: feature importance")

    fig.tight_layout()

    fig.savefig(
        PLOTS / f"{experiment_id}_feature_importance.png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"\n{name}: TOP 5 FEATURES")
    print(importance.head(5).to_string(index=False))


def main():

    PLOTS.mkdir(parents=True, exist_ok=True)

    X, y, _ = load_train_folds()

    configurations = [
        (
            "Random Forest",
            "final_rf",
            "rf_best_params.json",
            create_rf_model
        ),
        (
            "XGBoost",
            "final_xgb",
            "xgb_best_params.json",
            create_xgb_model
        )
    ]

    for name, experiment_id, params_file, factory in configurations:

        with open(
            RESULTS / params_file,
            encoding="utf-8"
        ) as file:

            params = json.load(file)

        print(f"\nTraining {name}", flush=True)

        model, metadata = fit_and_save(
            estimator=factory(**params),
            X_fit=X,
            y_fit=y,
            model_name=name,
            experiment_id=experiment_id,
            root=ROOT
        )

        if experiment_id == "final_xgb":

            metadata["xgboost_version"] = xgboost.__version__

            with open(
                ROOT / "results" / experiment_id / "metadata.json",
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    metadata,
                    file,
                    indent=4,
                    ensure_ascii=False
                )

        save_importance(
            model,
            X,
            name,
            experiment_id
        )

        loaded = joblib.load(
            ROOT / "models" / f"{experiment_id}.joblib"
        )

        assert np.array_equal(
            model.predict(X.head(10)),
            loaded.predict(X.head(10))
        )

        print(f"{experiment_id}: SAVED AND VERIFIED")

    print("\nAll models trained successfully")


if __name__ == "__main__":
    main()
