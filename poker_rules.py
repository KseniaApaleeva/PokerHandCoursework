
from collections import Counter
from numbers import Integral


def classify_hand(row):

    row = list(row)

    if len(row) != 10:
        raise ValueError("Необходимо передать 5 карт")

    if not all(isinstance(v, Integral) for v in row):
        raise ValueError("Коды карт должны быть целыми числами")

    suits = row[::2]
    ranks = row[1::2]

    # Проверяем допустимость значений
    if not all(1 <= s <= 4 for s in suits):
        raise ValueError("Некорректная масть")

    if not all(1 <= r <= 13 for r in ranks):
        raise ValueError("Некорректный номинал")

    cards = list(zip(suits, ranks))

    if len(set(cards)) != 5:
        raise ValueError("Обнаружены одинаковые карты")

    # Частоты номиналов
    counts = sorted(
        Counter(ranks).values(),
        reverse=True
    )

    unique_ranks = sorted(set(ranks))

    # Проверяем одинаковые масти
    is_flush = len(set(suits)) == 1

    # Туз как старшая карта
    is_royal_sequence = (
        unique_ranks == [1, 10, 11, 12, 13]
    )

    # Проверяем последовательность номиналов
    is_straight = (
        len(unique_ranks) == 5
        and (
            unique_ranks[-1] - unique_ranks[0] == 4
            or is_royal_sequence
        )
    )

    if is_flush and is_royal_sequence:
        return 9

    if is_flush and is_straight:
        return 8

    if counts == [4, 1]:
        return 7

    if counts == [3, 2]:
        return 6

    if is_flush:
        return 5

    if is_straight:
        return 4

    if counts == [3, 1, 1]:
        return 3

    if counts == [2, 2, 1]:
        return 2

    if counts == [2, 1, 1, 1]:
        return 1

    return 0
