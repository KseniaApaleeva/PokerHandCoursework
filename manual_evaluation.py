
from pathlib import Path
import pandas as pd
import joblib

from manual_examples import create_manual_examples


def evaluate_manual_examples(
    experiments,
    class_names,
    root="."
):

    root = Path(root)

    X_manual, y_manual = create_manual_examples()

    results = pd.DataFrame({
        "Истинный класс": y_manual,
        "Комбинация": y_manual.map(class_names)
    })

    summary = []

    for model_name, experiment_id in experiments.items():

        path = root / "models" / f"{experiment_id}.joblib"

        if not path.exists():
            print(f"{model_name}: модель пока отсутствует")
            continue

        model = joblib.load(path)

        predictions = model.predict(X_manual)

        correct = predictions == y_manual.to_numpy()

        results[model_name] = predictions

        summary.append({
            "Модель": model_name,
            "Правильных ответов": int(correct.sum()),
            "Всего примеров": len(y_manual),
            "Accuracy": correct.mean()
        })

    output_dir = root / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = pd.DataFrame(summary)

    results.to_csv(
        output_dir / "manual_predictions.csv",
        index=False
    )

    summary.to_csv(
        output_dir / "manual_summary.csv",
        index=False
    )

    return results, summary
