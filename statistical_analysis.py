
import numpy as np
import pandas as pd

from sklearn.metrics import f1_score


def macro_f1_from_matrix(matrix):

    tp = np.diagonal(
        matrix, axis1=-2, axis2=-1
    )

    actual = matrix.sum(axis=-1)
    predicted = matrix.sum(axis=-2)

    denominator = actual + predicted

    scores = np.divide(
        2 * tp,
        denominator,
        out=np.zeros_like(tp, dtype=float),
        where=denominator != 0
    )

    return scores.mean(axis=-1)


def paired_group_bootstrap(
    y_true,
    pred_a,
    pred_b,
    groups,
    n_bootstrap=1000,
    seed=42
):

    y_true = np.asarray(y_true)
    pred_a = np.asarray(pred_a)
    pred_b = np.asarray(pred_b)
    groups = np.asarray(groups)

    arrays = [y_true, pred_a, pred_b, groups]

    if any(a.ndim != 1 for a in arrays):
        raise ValueError("Ожидаются одномерные массивы")

    if len(set(map(len, arrays))) != 1:
        raise ValueError("Размеры массивов различаются")

    if not all(
        np.isin(a, np.arange(10)).all()
        for a in [y_true, pred_a, pred_b]
    ):
        raise ValueError("Некорректные классы")

    if len(np.unique(y_true)) != 10:
        raise ValueError("Представлены не все классы")

    if pd.isna(groups).any():
        raise ValueError("Отсутствуют hand_id")

    group_table = pd.DataFrame({
        "group": groups,
        "CLASS": y_true
    })

    if group_table.groupby("group")["CLASS"].nunique().max() > 1:
        raise ValueError("Противоречивая разметка групп")

    rng = np.random.default_rng(seed)

    matrices_a = np.zeros(
        (n_bootstrap, 10, 10),
        dtype=np.int64
    )

    matrices_b = np.zeros_like(matrices_a)

    groups_per_class = {}

    for class_id in range(10):

        mask = y_true == class_id

        unique_groups, inverse = np.unique(
            groups[mask],
            return_inverse=True
        )

        n_groups = len(unique_groups)

        groups_per_class[class_id] = n_groups

        counts = np.zeros(
            (n_groups, 20),
            dtype=np.int64
        )

        # Вклад каждой группы в матрицы ошибок
        np.add.at(
            counts,
            (inverse, pred_a[mask].astype(int)),
            1
        )

        np.add.at(
            counts,
            (inverse, 10 + pred_b[mask].astype(int)),
            1
        )

        # Объединяем одинаковые шаблоны
        patterns, frequencies = np.unique(
            counts,
            axis=0,
            return_counts=True
        )

        probabilities = frequencies / n_groups

        # Генерируем повторные выборки порциями
        for start in range(0, n_bootstrap, 100):

            end = min(start + 100, n_bootstrap)

            weights = rng.multinomial(
                n_groups,
                probabilities,
                size=end - start
            )

            sampled_counts = weights @ patterns

            matrices_a[start:end, class_id, :] = (
                sampled_counts[:, :10]
            )

            matrices_b[start:end, class_id, :] = (
                sampled_counts[:, 10:]
            )

    bootstrap_a = macro_f1_from_matrix(matrices_a)
    bootstrap_b = macro_f1_from_matrix(matrices_b)

    differences = bootstrap_a - bootstrap_b

    score_a = f1_score(
        y_true, pred_a,
        labels=np.arange(10),
        average="macro",
        zero_division=0
    )

    score_b = f1_score(
        y_true, pred_b,
        labels=np.arange(10),
        average="macro",
        zero_division=0
    )

    lower, upper = np.percentile(
        differences,
        [2.5, 97.5]
    )

    result = {
        "Macro-F1 A": score_a,
        "Macro-F1 B": score_b,
        "Разница": score_a - score_b,
        "Нижняя граница 95% ДИ": lower,
        "Верхняя граница 95% ДИ": upper,
        "Количество повторений": n_bootstrap,
        "Уникальных рук класса 9": groups_per_class[9]
    }

    return result, differences
