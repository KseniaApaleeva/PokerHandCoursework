
from pathlib import Path
import pandas as pd

from predictions import align_predictions
from statistical_analysis import paired_group_bootstrap
from comparison_tools import mcnemar_unique_hands


def compare_models(
    experiment_a,
    experiment_b,
    hand_info,
    root="."
):

    root = Path(root)

    pred_a = pd.read_csv(
        root / "results" / experiment_a / "predictions.csv"
    )

    pred_b = pd.read_csv(
        root / "results" / experiment_b / "predictions.csv"
    )

    y_true = pred_a["y_true"].to_numpy()
    y_pred_a = pred_a["y_pred"].to_numpy()
    y_pred_b = align_predictions(pred_a, pred_b)

    sample_ids = pred_a["sample_id"].to_numpy()

    groups = hand_info.loc[
        sample_ids, "hand_id"
    ].to_numpy()

    bootstrap_result, differences = paired_group_bootstrap(
        y_true,
        y_pred_a,
        y_pred_b,
        groups,
        n_bootstrap=1000,
        seed=42
    )

    mcnemar_result = mcnemar_unique_hands(
        y_true,
        y_pred_a,
        y_pred_b,
        groups,
        sample_ids,
        seed=42
    )

    result = {
        "Модель A": experiment_a,
        "Модель B": experiment_b,
        **bootstrap_result,
        **mcnemar_result
    }

    table = pd.DataFrame([result])

    output_dir = root / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    table.to_csv(
        output_dir / f"statistics_{experiment_a}_{experiment_b}.csv",
        index=False
    )

    return table
