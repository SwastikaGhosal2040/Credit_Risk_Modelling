import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from credit_risk.data import split
from credit_risk.model import CreditFeatures, decide, make_applicant, psi


def test_cleaning(svc):
    assert len(svc.data) == 32409
    assert svc.data["person_age"].max() <= 100
    assert not svc.data.duplicated().any()


def test_model_quality_and_overfitting(svc):
    X_train, X_test, y_train, y_test = split(svc.data)
    train, test = (roc_auc_score(y, svc.pd(X)) for X, y in ((X_train, y_train), (X_test, y_test)))
    assert test > 0.89
    assert train - test < 0.03
    assert psi(svc.pd(X_train), svc.pd(X_test)) < 0.1


def test_excluded_columns_cannot_change_the_pd(svc):
    row = svc.data.iloc[[10]].copy()
    before = svc.pd(row)
    row[["person_age", "loan_int_rate"]] = [90, 23.0]
    row["loan_grade"] = "G"
    assert np.array_equal(before, svc.pd(row))


def test_imputation_uses_training_rows_only(svc):
    train, test = svc.data.iloc[:1000], svc.data.iloc[1000:1010].copy()
    test["person_emp_length"] = np.nan
    out = CreditFeatures().fit(train).transform(test)
    assert (out["person_emp_length"] == train["person_emp_length"].median()).all()
    assert (out["emp_missing"] == 1).all()


def test_shap_adds_up_and_has_sensible_signs(svc):
    rows = svc.data.sample(500, random_state=1)
    shap = svc.explainer.shap_frame(rows)
    log_odds = np.log(svc.pd(rows) / (1 - svc.pd(rows)))
    assert np.allclose(shap.sum(axis=1) + svc.explainer.base_value, log_odds, atol=1e-3)
    assert spearmanr(rows["loan_percent_income"], shap["loan_percent_income"])[0] > 0.5
    assert spearmanr(rows["person_income"], shap["person_income"])[0] < -0.5


def test_decision_rule():
    assert decide(0.05, 0.10, 0.2)[0] == "APPROVE"
    assert decide(0.05, 0.31, 0.2)[0] == "REVIEW"
    assert decide(0.20, 0.10, 0.2)[0] == "REVIEW"
    assert decide(0.50, 0.10, 0.2)[0] == "DECLINE"


def test_unknown_employment_is_accepted(svc):
    row = make_applicant(50000, "RENT", None, "MEDICAL", 5000, False, 3)
    assert 0 < svc.pd(row)[0] < 1
