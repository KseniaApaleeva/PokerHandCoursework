
from xgboost import XGBClassifier

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.utils.class_weight import compute_sample_weight

from feature_engineering import generate_features


class PokerXGBClassifier(ClassifierMixin, BaseEstimator):

    def __init__(
        self,
        n_estimators=50,
        max_depth=5,
        learning_rate=0.2,
        subsample=1.0,
        colsample_bytree=1.0,
        class_weight=None,
        random_state=42,
        n_jobs=-1
    ):

        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.class_weight = class_weight
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):

        sample_weight = None

        if self.class_weight == "balanced":

            sample_weight = compute_sample_weight(
                class_weight="balanced",
                y=y
            )

        elif self.class_weight is not None:

            raise ValueError("Неизвестный режим балансировки")

        self.model_ = XGBClassifier(
            objective="multi:softprob",
            num_class=10,
            eval_metric="mlogloss",
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            importance_type="gain",
            tree_method="hist",
            device="cpu",
            random_state=self.random_state,
            n_jobs=self.n_jobs
        )

        self.model_.fit(
            X,
            y,
            sample_weight=sample_weight
        )

        self.classes_ = self.model_.classes_
        self.n_features_in_ = self.model_.n_features_in_
        self.feature_importances_ = self.model_.feature_importances_

        return self

    def predict(self, X):

        return self.model_.predict(X)

    def predict_proba(self, X):

        return self.model_.predict_proba(X)


def create_xgb_model(
    feature_mode="engineered",
    n_estimators=50,
    max_depth=5,
    learning_rate=0.2,
    subsample=1.0,
    colsample_bytree=1.0,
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

        ("classifier", PokerXGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=n_jobs
        ))

    ])
