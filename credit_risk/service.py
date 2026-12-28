"""Train once and score applicants; shared by the app, the notebook and the tests."""
from dataclasses import dataclass

import pandas as pd

from .data import load_clean, split
from .explain import Explainer
from .genai import build_case
from .model import best_threshold, decision_model, out_of_fold_pd


@dataclass
class Service:
    data: pd.DataFrame
    model: object
    explainer: Explainer
    threshold: float

    def pd(self, X):
        return self.model.predict_proba(X)[:, 1]

    def case(self, row):
        return build_case(row, float(self.pd(row)[0]), self.explainer.top_factors(row), self.threshold)


def train_service():
    data = load_clean()
    X_train, _, y_train, _ = split(data)
    threshold = best_threshold(y_train, out_of_fold_pd(decision_model(), X_train, y_train))
    model = decision_model().fit(X_train, y_train)
    return Service(data, model, Explainer(model), threshold)
