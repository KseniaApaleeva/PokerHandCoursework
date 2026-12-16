
import numpy as np
import pandas as pd

from scipy.stats import binomtest


def mcnemar_unique_hands(
    y_true,
    pred_a,
    pred_b,
    hand_ids,
    sample_ids,
    seed=42
):

    data = pd.DataFrame({
        "sample_id": np.asarray(sample_ids),
        "hand_id": np.asarray(hand_ids),
        "y_true": np.asarray(y_true),
        "pred_a": np.asarray(pred_a),
        "pred_b": np.asarray(pred_b)
    })

    if not data["sample_id"].is_unique:
        raise ValueError("Повторяются sample_id")

    if data.isna().any().any():
        raise ValueError("Обнаружены пропуски")

    # Оставляем одну запись каждой уникальной руки
    data = (
        data.sort_values("sample_id")
        .sample(frac=1, random_state=seed)
        .drop_duplicates("hand_id")
    )

    correct_a = data["y_true"] == data["pred_a"]
    correct_b = data["y_true"] == data["pred_b"]

    both_correct = int(
        (correct_a & correct_b).sum()
    )

    both_wrong = int(
        (~correct_a & ~correct_b).sum()
    )

    b = int(
        (correct_a & ~correct_b).sum()
    )

    c = int(
        (~correct_a & correct_b).sum()
    )

    if b + c == 0:
        p_value = 1.0

    else:
        p_value = binomtest(
            b,
            n=b + c,
            p=0.5,
            alternative="two-sided"
        ).pvalue

    return {
        "Обе модели правы": both_correct,
        "Обе модели ошиблись": both_wrong,
        "Только A права": b,
        "Только B права": c,
        "Уникальных рук": len(data),
        "Разница Accuracy": (b - c) / len(data),
        "p-value": p_value
    }
