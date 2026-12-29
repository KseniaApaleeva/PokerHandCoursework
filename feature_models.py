
from sklearn.preprocessing import (
    FunctionTransformer,
    StandardScaler
)
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from feature_engineering import generate_features


def create_logreg_features(
    include_original=False,
    C=0.1,
    class_weight=None
):

    return Pipeline([

        ("features", FunctionTransformer(
            generate_features,
            kw_args={
                "include_original": include_original
            },
            validate=False
        )),

        ("scaler", StandardScaler()),

        ("classifier", LogisticRegression(
            C=C,
            class_weight=class_weight,
            solver="lbfgs",
            max_iter=300,
            random_state=42
        ))

    ])


from sklearn.svm import SVC
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from feature_engineering import CARD_COLUMNS


def create_svm_features(
    include_original=False,
    C=10,
    gamma="scale",
    class_weight="balanced"
):

    if include_original:

        preprocessing = ColumnTransformer([

            ("original", OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ), CARD_COLUMNS),

            ("additional", StandardScaler(),
             list(range(10, 24)))

        ])

    else:

        preprocessing = StandardScaler()

    return Pipeline([

        ("features", FunctionTransformer(
            generate_features,
            kw_args={
                "include_original": include_original
            },
            validate=False
        )),

        ("preprocessing", preprocessing),

        ("classifier", SVC(
            kernel="rbf",
            C=C,
            gamma=gamma,
            class_weight=class_weight,
            cache_size=256
        ))

    ])
