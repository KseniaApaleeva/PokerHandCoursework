
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import pandas as pd

from sklearn.base import clone

from feature_engineering import CARD_COLUMNS
from evaluation import evaluate_model
from predictions import make_predictions


ROOT = Path(__file__).resolve().parent


def load_train_folds():

    columns = CARD_COLUMNS + ["CLASS"]

    df = pd.concat([
        pd.read_csv(
            ROOT / "data/poker-hand-training-true.data",
            header=None,
            names=columns
        ),
        pd.read_csv(
            ROOT / "data/poker-hand-testing.data",
            header=None,
            names=columns
        )
    ], ignore_index=True)

    split = pd.read_csv(
        ROOT / "splits/proposed_split.csv"
    )

    folds = pd.read_csv(
        ROOT / "splits/cv_folds.csv"
    )

    train_split = split.loc[split["split"] == "train"]

    train = train_split.merge(
        folds,
        on=["sample_id", "hand_id"],
        validate="one_to_one"
    )

    assert len(train) == len(train_split) == len(folds)
    assert train["sample_id"].is_unique
    assert set(train["fold"]) == {0, 1, 2}
    assert train.groupby("hand_id")["fold"].nunique().max() == 1

    train = train.set_index("sample_id")

    X = df.loc[train.index, CARD_COLUMNS]
    y = df.loc[train.index, "CLASS"]

    assert np.array_equal(
        y.to_numpy(),
        train["CLASS"].to_numpy()
    )

    return X, y, train["fold"]


def run_cv(estimator, experiment_id, model_name, data=None):

    if data is None:
        data = load_train_folds()

    X, y, folds = data

    output = ROOT / "results" / "max_models" / experiment_id
    output.mkdir(parents=True, exist_ok=True)

    metric_rows = []
    per_class_rows = []
    prediction_rows = []

    for fold in range(3):

        print(f"\nFold {fold + 1}/3", flush=True)

        train_mask = folds != fold
        val_mask = folds == fold

        X_train = X.loc[train_mask]
        y_train = y.loc[train_mask]

        X_val = X.loc[val_mask]
        y_val = y.loc[val_mask]

        assert y_train.nunique() == 10
        assert y_val.nunique() == 10

        model = clone(estimator)

        start = perf_counter()
        model.fit(X_train, y_train)
        fit_time = perf_counter() - start

        start = perf_counter()
        predictions = model.predict(X_val)
        predict_time = perf_counter() - start

        metrics, per_class, matrix = evaluate_model(
            y_val,
            predictions,
            model_name
        )

        metrics["fold"] = fold
        metrics["fit_time_seconds"] = fit_time
        metrics["predict_time_seconds"] = predict_time

        metric_rows.append(metrics)

        per_class["fold"] = fold
        per_class_rows.append(per_class)

        fold_predictions = make_predictions(
            X_val,
            y_val,
            predictions,
            model_name,
            experiment_id
        )

        fold_predictions["fold"] = fold
        prediction_rows.append(fold_predictions)

        oof = pd.concat(prediction_rows, ignore_index=True)

        oof.to_csv(
            output / "cv_predictions.csv.gz",
            index=False
        )

        pd.DataFrame(matrix).to_csv(
            output / f"confusion_matrix_fold_{fold}.csv",
            index=False
        )

        pd.DataFrame(metric_rows).to_csv(
            output / "fold_metrics.csv",
            index=False
        )

        pd.concat(per_class_rows, ignore_index=True).to_csv(
            output / "per_class.csv",
            index=False
        )

        print(f"Accuracy: {metrics['Accuracy']:.6f}", flush=True)
        print(f"Macro-F1: {metrics['Macro-F1']:.6f}", flush=True)
        print(f"Fit time: {fit_time:.2f} seconds", flush=True)

    assert oof["sample_id"].is_unique
    assert pd.Index(oof["sample_id"]).sort_values().equals(X.index.sort_values())

    fold_metrics = pd.DataFrame(metric_rows)
    per_class = pd.concat(per_class_rows, ignore_index=True)

    numeric_metrics = (
        fold_metrics.select_dtypes(include="number")
        .drop(columns="fold")
    )

    summary = numeric_metrics.agg(["mean", "std"]).T

    summary.to_csv(output / "summary.csv")

    with open(output / "parameters.json", "w", encoding="utf-8") as file:
        json.dump(
            {
                key: repr(value)
                for key, value in estimator.get_params().items()
            },
            file,
            indent=4
        )

    print("\nCV summary:")
    print(summary)

    return fold_metrics, per_class, summary
