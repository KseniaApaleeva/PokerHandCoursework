
import numpy as np
import pandas as pd


CARD_COLUMNS = [
    column
    for i in range(1, 6)
    for column in (f"S{i}", f"C{i}")
]


def generate_features(X, include_original=False):

    # Получаем только исходные признаки карт
    cards = X[CARD_COLUMNS].to_numpy(dtype=np.float64)

    if not np.isfinite(cards).all():
        raise ValueError("Обнаружены пропущенные значения")

    if not np.equal(cards, np.floor(cards)).all():
        raise ValueError("Коды карт должны быть целыми")

    suits = cards[:, ::2]
    ranks = cards[:, 1::2]

    if not ((suits >= 1) & (suits <= 4)).all():
        raise ValueError("Некорректная масть")

    if not ((ranks >= 1) & (ranks <= 13)).all():
        raise ValueError("Некорректный номинал")

    cards = cards.astype(np.int16)

    suits = cards[:, ::2]
    ranks = cards[:, 1::2]

    # Проверяем отсутствие одинаковых карт
    card_ids = (suits - 1) * 13 + ranks

    if (np.diff(np.sort(card_ids, axis=1), axis=1) == 0).any():
        raise ValueError("Обнаружены одинаковые карты")

    # Частоты каждого номинала
    rank_counts = np.column_stack([
        (ranks == rank).sum(axis=1, dtype=np.int8)
        for rank in range(1, 14)
    ])

    # Частоты каждой масти
    suit_counts = np.column_stack([
        (suits == suit).sum(axis=1, dtype=np.int8)
        for suit in range(1, 5)
    ])

    # Сортировка номиналов
    sorted_ranks = np.sort(ranks, axis=1)

    # Туз как старшая карта
    ranks_high = np.where(ranks == 1, 14, ranks)
    sorted_high = np.sort(ranks_high, axis=1)

    gaps_low = np.diff(sorted_ranks, axis=1)
    gaps_high = np.diff(sorted_high, axis=1)

    features = pd.DataFrame({

        "unique_ranks": (rank_counts > 0).sum(axis=1),
        "unique_suits": (suit_counts > 0).sum(axis=1),

        "max_rank_count": rank_counts.max(axis=1),
        "max_suit_count": suit_counts.max(axis=1),

        "pair_count": (rank_counts == 2).sum(axis=1),
        "triple_count": (rank_counts == 3).sum(axis=1),

        "min_rank": sorted_ranks[:, 0],
        "max_rank": sorted_ranks[:, -1],

        "rank_span_low":
            sorted_ranks[:, -1] - sorted_ranks[:, 0],

        "rank_span_high":
            sorted_high[:, -1] - sorted_high[:, 0],

        "rank_gaps_low":
            (gaps_low > 1).sum(axis=1),

        "rank_gaps_high":
            (gaps_high > 1).sum(axis=1),

        "max_rank_gap_low": gaps_low.max(axis=1),
        "max_rank_gap_high": gaps_high.max(axis=1),

    }, index=X.index).astype(np.int16)

    if include_original:

        original = pd.DataFrame(
            cards,
            columns=CARD_COLUMNS,
            index=X.index
        )

        return pd.concat([original, features], axis=1)

    return features
