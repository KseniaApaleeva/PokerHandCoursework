
import numpy as np
import pandas as pd

from predictions import make_predictions


CLASS_NAMES = {
    0: "Старшая карта",
    1: "Одна пара",
    2: "Две пары",
    3: "Тройка",
    4: "Стрит",
    5: "Флеш",
    6: "Фулл-хаус",
    7: "Каре",
    8: "Стрит-флеш",
    9: "Флеш-рояль"
}

SUIT_NAMES = {
    1: "♥",
    2: "♠",
    3: "♦",
    4: "♣"
}

RANK_NAMES = {
    1: "A",
    11: "J",
    12: "Q",
    13: "K"
}


def format_hand(row):

    cards = []

    for i in range(1, 6):

        suit = int(row[f"S{i}"])
        rank = int(row[f"C{i}"])

        rank_name = RANK_NAMES.get(
            rank, str(rank)
        )

        cards.append(
            rank_name + SUIT_NAMES[suit]
        )

    return " ".join(cards)


def build_error_table(
    X_eval,
    y_eval,
    y_pred,
    model_name
):

    predictions = make_predictions(
        X_eval,
        y_eval,
        y_pred,
        model_name,
        "error_analysis"
    )

    errors = predictions.loc[
        predictions["y_true"]
        != predictions["y_pred"]
    ].copy()

    wrong_cards = X_eval.loc[
        errors["sample_id"]
    ]

    if errors.empty:
        errors["Карты"] = pd.Series(
            index=errors.index,
            dtype="str"
        )
    else:
        errors["Карты"] = wrong_cards.apply(
            format_hand,
            axis=1
        ).to_numpy()

    errors["Истинная комбинация"] = (
        errors["y_true"].map(CLASS_NAMES)
    )

    errors["Предсказанная комбинация"] = (
        errors["y_pred"].map(CLASS_NAMES)
    )

    return errors


def summarize_errors(errors):

    return (
        errors.groupby([
            "Истинная комбинация",
            "Предсказанная комбинация"
        ])
        .size()
        .reset_index(name="Количество ошибок")
        .sort_values(
            "Количество ошибок",
            ascending=False
        )
    )
