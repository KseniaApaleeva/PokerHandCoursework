
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from feature_engineering import generate_features, CARD_COLUMNS


ROOT = Path(__file__).resolve().parent
PLOTS = ROOT / "plots" / "max_eda"
RESULTS = ROOT / "results" / "max_eda"


def main():

    PLOTS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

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

    # Используем только общую обучающую выборку
    split = pd.read_csv(
        ROOT / "splits/proposed_split.csv"
    )

    train_split = split.loc[split["split"] == "train"]
    train_ids = train_split["sample_id"]

    if not train_ids.is_unique:
        raise ValueError("Повторяются sample_id")

    train = df.loc[train_ids]

    if not np.array_equal(
        train["CLASS"].to_numpy(),
        train_split["CLASS"].to_numpy()
    ):
        raise ValueError("Не совпадают классы исходных строк")

    X = train[CARD_COLUMNS]
    y = train["CLASS"]

    features = generate_features(X)

    print("Train shape:", X.shape)
    print("Features shape:", features.shape)

    sns.set_theme(style="whitegrid")

    # 1. Описательная статистика
    features.describe().T.to_csv(
        RESULTS / "feature_summary.csv"
    )

    class_counts = y.value_counts().sort_index()

    class_counts.to_csv(
        RESULTS / "class_counts.csv"
    )

    features.groupby(y).mean().to_csv(
        RESULTS / "class_feature_means.csv"
    )

    print("Descriptive statistics: DONE")

    # 2. Распределение новых признаков
    fig, axes = plt.subplots(4, 4, figsize=(18, 14))

    for ax, name in zip(axes.flat, features.columns):

        distribution = (
            features[name]
            .value_counts(normalize=True)
            .sort_index()
            * 100
        )

        ax.bar(
            distribution.index,
            distribution.values,
            color="steelblue"
        )

        ax.set_title(name)
        ax.set_ylabel("Percent")

    for ax in list(axes.flat)[len(features.columns):]:
        ax.set_visible(False)

    fig.suptitle("Engineered feature distributions")
    fig.tight_layout()

    fig.savefig(
        PLOTS / "feature_distributions.png",
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Feature distributions: DONE")

    # 3. Матрица корреляций
    correlation = features.corr(method="pearson")

    correlation.to_csv(
        RESULTS / "feature_correlations.csv"
    )

    fig, ax = plt.subplots(figsize=(15, 12))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        ax=ax
    )

    ax.set_title("Pearson feature correlations")

    fig.tight_layout()

    fig.savefig(
        PLOTS / "feature_correlations.png",
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Correlation matrix: DONE")

    # 4. Сравнение распределений по классам
    selected_features = [
        "max_rank_count",
        "max_suit_count",
        "pair_count",
        "rank_span_high"
    ]

    fig, axes = plt.subplots(2, 2, figsize=(18, 12))

    for ax, name in zip(axes.flat, selected_features):

        distribution = pd.crosstab(
            y,
            features[name],
            normalize="index"
        )

        distribution.to_csv(
            RESULTS / f"{name}_by_class.csv"
        )

        sns.heatmap(
            distribution,
            annot=True,
            fmt=".0%",
            cmap="Blues",
            vmin=0,
            vmax=1,
            ax=ax
        )

        ax.set_title(name)
        ax.set_ylabel("Poker hand class")

    fig.suptitle("Feature distributions within classes")
    fig.tight_layout()

    fig.savefig(
        PLOTS / "features_by_class.png",
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Class distributions: DONE")
    print("EDA completed successfully")


if __name__ == "__main__":
    main()
