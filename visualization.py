
from pathlib import Path
import matplotlib.pyplot as plt


def plot_model_comparison(comparison, output_dir="plots"):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = [
        "Accuracy",
        "Macro-F1",
        "Weighted-F1",
        "Balanced Accuracy"
    ]

    data = comparison[metrics].dropna()

    if data.empty:
        print("Итоговые результаты пока отсутствуют")
        return

    ax = data.plot(
        kind="bar",
        figsize=(14, 7),
        width=0.8
    )

    ax.set_title("Сравнение качества моделей")
    ax.set_xlabel("Модель")
    ax.set_ylabel("Значение метрики")
    ax.set_ylim(0, 1.05)

    plt.xticks(rotation=15)
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / "final_model_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


def plot_time_comparison(comparison, output_dir="plots"):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    columns = [
        "Время обучения, с",
        "Время предсказания, с"
    ]

    data = comparison[columns].dropna()

    if data.empty:
        print("Данные о времени пока отсутствуют")
        return

    ax = data.plot(
        kind="bar",
        figsize=(12, 6)
    )

    ax.set_title("Сравнение времени работы моделей")
    ax.set_xlabel("Модель")
    ax.set_ylabel("Время, секунды")

    plt.xticks(rotation=15)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / "final_time_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

import pandas as pd
import seaborn as sns


def plot_confusion_matrices(
    experiments,
    class_names,
    root="."
):

    root = Path(root)
    output_dir = root / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)

    for model_name, experiment_id in experiments.items():

        path = (
            root / "results" / experiment_id
            / "normalized_matrix.csv"
        )

        if not path.exists():
            print(f"{model_name}: матрица пока отсутствует")
            continue

        matrix = pd.read_csv(path, index_col=0)

        if matrix.shape != (10, 10):
            raise ValueError(f"Некорректная матрица: {path}")

        labels = [class_names[i] for i in range(10)]

        plt.figure(figsize=(12, 9))

        sns.heatmap(
            matrix.to_numpy(),
            annot=True,
            fmt=".1%",
            cmap="Blues",
            vmin=0,
            vmax=1,
            xticklabels=labels,
            yticklabels=labels
        )

        plt.title(f"Матрица ошибок: {model_name}")
        plt.xlabel("Предсказанный класс")
        plt.ylabel("Истинный класс")
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()

        plt.savefig(
            output_dir / f"{experiment_id}_confusion.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.show()
        plt.close()
