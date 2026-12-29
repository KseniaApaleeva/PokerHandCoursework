
from pathlib import Path
import pandas as pd


def collect_results(experiments, root="."):
    rows = []

    for model_name, experiment_id in experiments.items():

        path = (
            Path(root)
            / "results"
            / experiment_id
            / "metrics.csv"
        )

        if not path.exists():
            print(f"{model_name}: результаты пока отсутствуют")
            rows.append({"Модель": model_name})
            continue

        metrics = pd.read_csv(path)

        if len(metrics) != 1:
            raise ValueError(f"Некорректный файл: {path}")

        row = metrics.iloc[0].to_dict()
        row["Модель"] = model_name

        rows.append(row)

    return pd.DataFrame(rows).set_index("Модель")
