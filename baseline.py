
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline


def create_dummy_model():

    model = Pipeline([
        (
            "classifier",
            DummyClassifier(
                strategy="most_frequent"
            )
        )
    ])

    return model
