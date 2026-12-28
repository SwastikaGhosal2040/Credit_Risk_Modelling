"""Feature building, PD models, decision policy and validation metrics."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import SEED

HOME = ["RENT", "MORTGAGE", "OWN", "OTHER"]
INTENT = ["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"]
GRADES = list("ABCDEFG")

COST_MISSED_DEFAULT = 5.0  # approving a loan that defaults
COST_REJECTED_GOOD = 1.0   # turning away a loan that would have been repaid
DECLINE_PD = 0.50
MAX_LOAN_TO_INCOME = 0.30


class CreditFeatures(BaseEstimator, TransformerMixin):
    """Impute and encode raw columns. Medians are learned in fit() only."""

    def __init__(self, use_grade_rate=False, use_age=False):
        self.use_grade_rate = use_grade_rate
        self.use_age = use_age

    def fit(self, X, y=None):
        self.emp_median_ = float(X["person_emp_length"].median())
        if self.use_grade_rate:
            self.rate_median_ = float(X["loan_int_rate"].median())
            self.grade_rate_ = X.groupby("loan_grade")["loan_int_rate"].median().to_dict()
        return self

    def transform(self, X):
        out = pd.DataFrame(index=X.index)
        out["log_income"] = np.log(X["person_income"].astype(float))
        out["loan_amnt"] = X["loan_amnt"].astype(float)
        out["loan_percent_income"] = X["loan_percent_income"].astype(float)
        out["person_emp_length"] = X["person_emp_length"].astype(float).fillna(self.emp_median_)
        out["emp_missing"] = X["person_emp_length"].isna().astype(float)
        out["cb_person_cred_hist_length"] = X["cb_person_cred_hist_length"].astype(float)
        out["prior_default"] = (X["cb_person_default_on_file"] == "Y").astype(float)
        for value in HOME:
            out[f"home_{value}"] = (X["person_home_ownership"] == value).astype(float)
        for value in INTENT:
            out[f"intent_{value}"] = (X["loan_intent"] == value).astype(float)
        if self.use_age:
            out["person_age"] = X["person_age"].astype(float)
        if self.use_grade_rate:
            out["grade"] = X["loan_grade"].map({g: i for i, g in enumerate(GRADES)}).astype(float)
            by_grade = X["loan_grade"].map(self.grade_rate_).fillna(self.rate_median_)
            out["loan_int_rate"] = X["loan_int_rate"].fillna(by_grade).astype(float)
        return out


def logistic(use_grade_rate=False, use_age=True):
    return Pipeline([
        ("features", CreditFeatures(use_grade_rate, use_age)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(class_weight="balanced", max_iter=2000)),
    ])


def boosting(use_grade_rate=False, use_age=True):
    """Default-parameter gradient boosting, used for the benchmark table."""
    return Pipeline([
        ("features", CreditFeatures(use_grade_rate, use_age)),
        ("model", HistGradientBoostingClassifier(random_state=SEED)),
    ])


def decision_model():
    """The deployed PD model: no grade, no rate, no age; small trees to limit overfitting.

    A higher loan-to-income ratio can never lower the PD (monotonic constraint).
    """
    return Pipeline([
        ("features", CreditFeatures(use_grade_rate=False, use_age=False)),
        ("model", HistGradientBoostingClassifier(
            max_leaf_nodes=8, learning_rate=0.1, max_iter=300,
            min_samples_leaf=40, early_stopping=False, random_state=SEED,
            monotonic_cst={"loan_percent_income": 1})),
    ])


def cv():
    return StratifiedKFold(5, shuffle=True, random_state=SEED)


def out_of_fold_pd(model, X, y):
    return cross_val_predict(model, X, y, cv=cv(), method="predict_proba")[:, 1]


def scores(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return {"roc_auc": float(roc_auc_score(y, p)),
            "pr_auc": float(average_precision_score(y, p)),
            "ks": float((tpr - fpr).max())}


def cost_per_loan(y, p, threshold):
    y, refused = np.asarray(y), np.asarray(p) >= threshold
    missed = ((y == 1) & ~refused).sum() * COST_MISSED_DEFAULT
    rejected = ((y == 0) & refused).sum() * COST_REJECTED_GOOD
    return float((missed + rejected) / len(y))


def best_threshold(y, p):
    """Cheapest PD cut-off. Pass out-of-fold training scores, never test scores."""
    grid = np.round(np.arange(0.02, 0.61, 0.01), 2)
    return float(min(grid, key=lambda t: cost_per_loan(y, p, t)))


def psi(expected, actual, bins=10):
    edges = np.quantile(expected, np.linspace(0, 1, bins + 1))[1:-1]
    def share(x):
        counts = np.bincount(np.searchsorted(edges, x, side="right"), minlength=bins)
        return np.clip(counts / len(x), 1e-6, None)
    e, a = share(np.asarray(expected)), share(np.asarray(actual))
    return float(((a - e) * np.log(a / e)).sum())


def calibration_table(y, p, bins=10):
    t = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    t["decile"] = pd.qcut(t["p"], bins, labels=False, duplicates="drop") + 1
    return t.groupby("decile").agg(loans=("y", "size"), predicted=("p", "mean"),
                                   observed=("y", "mean")).reset_index()


def decide(pd_value, loan_to_income, threshold):
    """The rule that makes the decision. No generated text is involved."""
    if pd_value >= DECLINE_PD:
        return "DECLINE", f"PD is at or above the {DECLINE_PD:.0%} decline limit"
    if loan_to_income > MAX_LOAN_TO_INCOME:
        return "REVIEW", f"Loan-to-income is above the {MAX_LOAN_TO_INCOME:.0%} affordability limit"
    if pd_value >= threshold:
        return "REVIEW", f"PD is at or above the {threshold:.0%} approval limit"
    return "APPROVE", f"PD is below the {threshold:.0%} approval limit"


def risk_band(pd_value, threshold):
    return "Low" if pd_value < threshold else "Medium" if pd_value < DECLINE_PD else "High"


def make_applicant(income, home, emp_length, intent, amount, prior_default, history):
    """One raw-format row. Loan-to-income is rounded to 2 dp, as in the dataset."""
    return pd.DataFrame([{
        "person_income": income, "person_home_ownership": home,
        "person_emp_length": np.nan if emp_length is None else emp_length,
        "loan_intent": intent, "loan_amnt": amount,
        "loan_percent_income": round(amount / income, 2),
        "cb_person_default_on_file": "Y" if prior_default else "N",
        "cb_person_cred_hist_length": history,
    }])
