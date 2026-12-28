"""SHAP factors, summed from encoded columns back to the original features."""
import numpy as np
import pandas as pd
import shap

LABELS = {
    "person_income": "annual income",
    "loan_amnt": "loan amount",
    "loan_percent_income": "loan-to-income ratio",
    "person_emp_length": "employment length",
    "cb_person_cred_hist_length": "credit history length",
    "cb_person_default_on_file": "previous default on file",
    "person_home_ownership": "home ownership",
    "loan_intent": "loan purpose",
}


def source_feature(column):
    if column.startswith("home_"):
        return "person_home_ownership"
    if column.startswith("intent_"):
        return "loan_intent"
    return {"log_income": "person_income", "emp_missing": "person_emp_length",
            "prior_default": "cb_person_default_on_file"}.get(column, column)


class Explainer:
    """SHAP values are in log-odds: positive raises the PD, negative lowers it."""

    def __init__(self, pipeline):
        self.features = pipeline.named_steps["features"]
        self.tree = shap.TreeExplainer(pipeline.named_steps["model"])
        self.base_value = float(np.ravel(self.tree.expected_value)[0])

    def shap_frame(self, X):
        encoded = self.features.transform(X)
        values = pd.DataFrame(self.tree.shap_values(encoded.to_numpy()),
                              columns=encoded.columns, index=X.index)
        return values.T.groupby(source_feature).sum().T

    def top_factors(self, row, n=5):
        values = self.shap_frame(row).iloc[0]
        order = values.abs().sort_values(ascending=False).index[:n]
        return [{"feature": f, "label": LABELS[f], "value": display_value(f, row.iloc[0][f]),
                 "shap": round(float(values[f]), 3),
                 "direction": "raises risk" if values[f] > 0 else "lowers risk"}
                for f in order]


def display_value(feature, value):
    if pd.isna(value):
        return "not provided"
    if feature in ("person_income", "loan_amnt"):
        return f"${value:,.0f}"
    if feature == "loan_percent_income":
        return f"{value:.0%}"
    if feature in ("person_emp_length", "cb_person_cred_hist_length"):
        return f"{value:.0f} years"
    if feature == "cb_person_default_on_file":
        return "yes" if value == "Y" else "no"
    return {"DEBTCONSOLIDATION": "debt consolidation",
            "HOMEIMPROVEMENT": "home improvement"}.get(value, str(value).lower())
