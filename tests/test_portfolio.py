"""20 portfolio questions compared with hand-written pandas."""
import json

import pytest

from credit_risk.portfolio import answer, query_portfolio, show
from tests.test_guardrails import FakeClient

rate = lambda d: d.loan_status.mean()
QUESTIONS = [
    ("What is the default rate?", rate),
    ("Default rate for renters with debt-consolidation loans?",
     lambda d: rate(d[(d.person_home_ownership == "RENT") & (d.loan_intent == "DEBTCONSOLIDATION")])),
    ("Default rate for home owners", lambda d: rate(d[d.person_home_ownership == "OWN"])),
    ("Default rate for mortgage holders", lambda d: rate(d[d.person_home_ownership == "MORTGAGE"])),
    ("Default rate for medical loans", lambda d: rate(d[d.loan_intent == "MEDICAL"])),
    ("Default rate for grade D", lambda d: rate(d[d.loan_grade == "D"])),
    ("Default rate for applicants with a previous default",
     lambda d: rate(d[d.cb_person_default_on_file == "Y"])),
    ("Default rate for applicants without a previous default",
     lambda d: rate(d[d.cb_person_default_on_file == "N"])),
    ("Default rate for loan-to-income at least 30%", lambda d: rate(d[d.loan_percent_income >= 0.30])),
    ("Default rate for income at most 35,000", lambda d: rate(d[d.person_income <= 35000])),
    ("How many loans are there?", len),
    ("How many venture loans are there?", lambda d: (d.loan_intent == "VENTURE").sum()),
    ("Number of loans in grade G", lambda d: (d.loan_grade == "G").sum()),
    ("How many renters have income at least 100000?",
     lambda d: ((d.person_home_ownership == "RENT") & (d.person_income >= 100000)).sum()),
    ("Average loan for education", lambda d: d[d.loan_intent == "EDUCATION"].loan_amnt.mean()),
    ("Average income of home owners", lambda d: d[d.person_home_ownership == "OWN"].person_income.mean()),
    ("Average interest rate for grade A", lambda d: d[d.loan_grade == "A"].loan_int_rate.mean()),
    ("Total lent for home improvement", lambda d: d[d.loan_intent == "HOMEIMPROVEMENT"].loan_amnt.sum()),
    ("Default rate by grade", lambda d: d.groupby("loan_grade").loan_status.mean().to_dict()),
    ("Average loan by purpose", lambda d: d.groupby("loan_intent").loan_amnt.mean().to_dict()),
]


@pytest.mark.parametrize("question,expected", QUESTIONS, ids=[q for q, _ in QUESTIONS])
def test_answer_matches_pandas(svc, question, expected):
    out, want = answer(question, svc.data), expected(svc.data)
    metric = out["result"]["metric"]
    if isinstance(want, dict):
        assert out["result"]["groups"] == pytest.approx(want)
        assert all(show(metric, v) in out["text"] for v in want.values())
    else:
        assert out["result"]["value"] == pytest.approx(want)
        assert show(metric, want) in out["text"]


@pytest.mark.parametrize("question", [
    "Default rate by age", "Tell me a joke", "Default rate for income between 20000 and 30000"])
def test_unclear_or_protected_questions_are_refused(svc, question):
    assert answer(question, svc.data)["result"] is None


@pytest.mark.parametrize("args", [
    {"metric": "drop"}, {"metric": "default_rate", "filters": {"person_age": {"min": 60}}},
    {"metric": "default_rate", "filters": {"loan_grade": ["Z"]}},
    {"metric": "default_rate", "group_by": "person_age"}])
def test_query_rejects_anything_not_listed(svc, args):
    with pytest.raises(ValueError):
        query_portfolio(svc.data, **args)


def test_wrong_number_from_llm_is_replaced(svc):
    call = {"content": None, "tool_calls": [{"id": "1", "type": "function", "function": {
        "name": "query_portfolio", "arguments": json.dumps({"metric": "default_rate"})}}]}
    out = answer("What is the default rate?", svc.data, FakeClient(call, {"content": "It is 3.7%."}))
    assert out["source"] == "llm" and "21.9%" in out["text"] and "3.7%" not in out["text"]
