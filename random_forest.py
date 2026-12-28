
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from feature_engineering import generate_features


def create_rf_model(
    feature_mode="engineered",
    n_estimators=100,
    max_depth=None,
    min_samples_leaf=1,
    max_features="sqrt",
    class_weight=None,
    random_state=42,
    n_jobs=-1
):

    if feature_mode == "raw":

        transformer = "passthrough"

    elif feature_mode in ("engineered", "combined"):

        transformer = FunctionTransformer(
            generate_features,
            validate=False,
            check_inverse=False,
            kw_args={
                "include_original": feature_mode == "combined"
            }
        )

    else:
        raise ValueError("Неизвестный режим признаков")

    return Pipeline([

        ("features", transformer),

        ("classifier", RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=n_jobs
        ))

    ])
