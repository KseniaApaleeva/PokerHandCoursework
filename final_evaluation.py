
import numpy as np
import pandas as pd
import joblib
import sklearn
import json

from pathlib import Path
from time import perf_counter
from sklearn.base import clone

from evaluation import evaluate_model
from predictions import make_predictions


def fit_and_save(
    estimator,
    X_fit,
    y_fit,
    model_name,
    experiment_id,
    root="."
):

    if not X_fit.index.equals(y_fit.index):
        raise ValueError("Индексы X и y не совпадают")

    if not X_fit.index.is_unique:
        raise ValueError("Повторяются sample_id")

    root = Path(root)

    model_dir = root / "models"
    result_dir = root / "results" / experiment_id

    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    model = clone(estimator)

    # Обучение
    start = perf_counter()

    model.fit(X_fit, y_fit)

    fit_time = perf_counter() - start

    # Сохранение модели
    joblib.dump(
        model,
        model_dir / f"{experiment_id}.joblib"
    )

    # Информация об эксперименте
    metadata = {
        "Модель": model_name,
        "experiment_id": experiment_id,
        "Размер обучения": len(X_fit),
        "Время обучения, с": fit_time,
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "joblib_version": joblib.__version__,
        "Параметры": {
            key: repr(value)
            for key, value in model.get_params().items()
        }
    }

    with open(
        result_dir / "metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=4
        )

    # Сохраняем состав обучающей выборки
    pd.DataFrame({
        "sample_id": X_fit.index
    }).to_csv(
        result_dir / "train_ids.csv",
        index=False
    )

    return model, metadata


def evaluate_and_save(
    model,
    metadata,
    X_eval,
    y_eval,
    root="."
):

    result_dir = (
        Path(root)
        / "results"
        / metadata["experiment_id"]
    )

    train_ids = pd.read_csv(
        result_dir / "train_ids.csv"
    )["sample_id"]

    if not set(train_ids).isdisjoint(X_eval.index):
        raise ValueError(
            "Обучающие и проверочные строки пересекаются"
        )

    if y_eval.nunique() != 10:
        raise ValueError(
            "В выборке представлены не все классы"
        )

    # Предсказание
    start = perf_counter()

    y_pred = model.predict(X_eval)

    predict_time = perf_counter() - start

    # Общий формат предсказаний
    predictions = make_predictions(
        X_eval,
        y_eval,
        y_pred,
        metadata["Модель"],
        metadata["experiment_id"]
    )

    # Расчёт метрик
    metrics, per_class, matrix = evaluate_model(
        y_eval,
        y_pred,
        metadata["Модель"]
    )

    metrics["Размер обучения"] = (
        metadata["Размер обучения"]
    )

    metrics["Размер проверки"] = len(X_eval)

    metrics["Время обучения, с"] = (
        metadata["Время обучения, с"]
    )

    metrics["Время предсказания, с"] = (
        predict_time
    )

    # Сохранение результатов
    predictions.to_csv(
        result_dir / "predictions.csv",
        index=False
    )

    pd.DataFrame([metrics]).to_csv(
        result_dir / "metrics.csv",
        index=False
    )

    per_class.to_csv(
        result_dir / "per_class.csv",
        index=False
    )

    pd.DataFrame(matrix).to_csv(
        result_dir / "confusion_matrix.csv",
        index=False
    )

    normalized_matrix = (
        matrix / matrix.sum(axis=1, keepdims=True)
    )

    pd.DataFrame(normalized_matrix).to_csv(
        result_dir / "normalized_matrix.csv",
        index=False
    )

    return metrics, per_class, matrix
