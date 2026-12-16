
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)

CLASSES = np.arange(10)


def evaluate_model(y_true, y_pred, model_name):

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=CLASSES,
            zero_division=0
        )
    )

    # Отсутствующий класс нельзя надёжно оценить
    absent = support == 0

    recall[absent] = np.nan
    f1[absent] = np.nan

    all_classes_present = not absent.any()

    metrics = {
        "Модель": model_name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Macro-F1": (
            f1.mean() if all_classes_present else np.nan
        ),
        "Weighted-F1": f1_score(
            y_true,
            y_pred,
            labels=CLASSES,
            average="weighted",
            zero_division=0
        ),
        "Balanced Accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),
        "Macro Precision": precision.mean(),
        "Macro Recall": (
            recall.mean() if all_classes_present else np.nan
        )
    }

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=CLASSES
    )

    per_class = pd.DataFrame({
        "Класс": CLASSES,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Support": support,
        "Правильно распознано": matrix.diagonal()
    })

    return metrics, per_class, matrix
