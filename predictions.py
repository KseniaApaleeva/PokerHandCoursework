
import numpy as np
import pandas as pd


def make_predictions(
    X_eval,
    y_eval,
    y_pred,
    model_name,
    experiment_id
):

    y_pred = np.asarray(y_pred)

    if not X_eval.index.is_unique:
        raise ValueError("Повторяются sample_id")

    if not X_eval.index.equals(y_eval.index):
        raise ValueError("Индексы X и y не совпадают")

    if y_pred.shape != (len(y_eval),):
        raise ValueError("Некорректный размер предсказаний")

    if not np.isin(y_pred, np.arange(10)).all():
        raise ValueError("Некорректные классы")

    return pd.DataFrame({
        "sample_id": X_eval.index,
        "y_true": y_eval.to_numpy(),
        "y_pred": y_pred,
        "model_name": model_name,
        "experiment_id": experiment_id
    })


def align_predictions(reference, predictions):

    ref = reference.set_index("sample_id")
    pred = predictions.set_index("sample_id")

    if not ref.index.is_unique or not pred.index.is_unique:
        raise ValueError("Повторяются идентификаторы")

    if set(ref.index) != set(pred.index):
        raise ValueError("Выборки моделей различаются")

    pred = pred.reindex(ref.index)

    if not np.array_equal(
        ref["y_true"].to_numpy(),
        pred["y_true"].to_numpy()
    ):
        raise ValueError("Истинные классы не совпадают")

    return pred["y_pred"].to_numpy()
