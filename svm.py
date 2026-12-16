
import numpy as np

from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def create_svm_model(
    C=1.0,
    gamma="scale",
    class_weight=None
):
    return Pipeline([
        ("scaler", StandardScaler()),

        ("classifier", SVC(
            kernel="rbf",
            C=C,
            gamma=gamma,
            class_weight=class_weight,
            cache_size=256
        ))
    ])


def sample_positions(y, size, seed=42):

    labels = np.asarray(y)
    rng = np.random.default_rng(seed)

    reserved = []

    for class_id in range(10):

        positions = np.flatnonzero(
            labels == class_id
        )

        if len(positions) == 0:
            raise ValueError(
                f"Отсутствует класс {class_id}"
            )

        positions = rng.permutation(positions)

        # Сохраняем все записи самых редких классов
        if class_id >= 7:
            reserved.extend(positions)

        else:
            reserved.extend(positions[:20])

    reserved = np.array(reserved, dtype=int)

    if not len(reserved) <= size <= len(labels):
        raise ValueError(
            "Недопустимый размер подвыборки"
        )

    mask = np.ones(len(labels), dtype=bool)
    mask[reserved] = False

    remaining = rng.permutation(
        np.flatnonzero(mask)
    )

    selected = np.concatenate([
        reserved,
        remaining[:size - len(reserved)]
    ])

    return selected
