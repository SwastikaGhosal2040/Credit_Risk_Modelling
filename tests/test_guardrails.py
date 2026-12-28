"""Faithfulness, number and protected-attribute checks on generated text."""
import json

import pytest

from credit_risk.genai import _facts, credit_memo, explain_applicant
from credit_risk.guardrails import check_text


class FakeClient:
    """Stands in for an LLM and returns prepared replies in order."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), 0

    def chat(self, messages, tools=None):
        self.calls += 1
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, dict) else {"content": reply}


def problems(text, case):
    return check_text(text, case["factors"], _facts(case))


def test_100_applicants_pass_every_check(sample_cases):
    for row, case in sample_cases:
        out = explain_applicant(case)
        assert problems(" ".join([out["explanation"], *out["reasons"]]), case) == []
        assert case["pd"] in out["explanation"]
        assert len(out["reasons"]) <= 4
        assert bool(out["reasons"]) or case["decision"] == "APPROVE" or all(
            f["shap"] <= 0 for f in case["factors"])


def test_age_is_never_a_factor(sample_cases):
    assert all(f["feature"] != "person_age" for _, case in sample_cases for f in case["factors"])


def test_same_input_gives_same_text(sample_cases):
    for row, case in sample_cases[:20]:
        assert explain_applicant(case) == explain_applicant(case)
        assert credit_memo(row, case) == credit_memo(row, case)


@pytest.mark.parametrize("text", [
    "The applicant is young, which raises risk.",
    "The applicant's age raises risk.",
    "Being married lowers the risk.",
    "The interest rate raises risk.",
    "The probability of default is 99.9%.",
])
def test_bad_text_is_caught(sample_cases, text):
    assert problems(text, sample_cases[0][1])


def test_factor_outside_top_five_is_caught(sample_cases):
    phrases = {"person_income": "income", "loan_amnt": "loan amount", "loan_intent": "loan purpose",
               "loan_percent_income": "loan-to-income ratio", "person_emp_length": "employment length",
               "cb_person_cred_hist_length": "credit history", "person_home_ownership": "home ownership",
               "cb_person_default_on_file": "previous default"}
    for _, case in sample_cases[:20]:
        top = {f["feature"] for f in case["factors"]}
        for feature, phrase in phrases.items():
            assert bool(problems(f"The {phrase} matters.", case)) == (feature not in top)


def test_good_reply_is_used(sample_cases):
    case = sample_cases[0][1]
    reply = json.dumps({"explanation": f"The estimated probability of default is {case['pd']}.", "reasons": []})
    assert explain_applicant(case, FakeClient(reply))["source"] == "llm"


@pytest.mark.parametrize("reply", [
    json.dumps({"explanation": "Declined because of your age.", "reasons": []}),
    json.dumps({"explanation": "The PD is 12345%.", "reasons": []}),
    json.dumps({"explanation": 5, "reasons": "none"}),
    "not json", "", RuntimeError("offline"),
])
def test_bad_reply_is_retried_then_replaced(sample_cases, reply):
    client = FakeClient(reply)
    out = explain_applicant(sample_cases[0][1], client)
    assert out["source"] == "template" and out["problems"] and client.calls == 2


def test_llm_cannot_change_the_recommendation(sample_cases):
    row, case = next(rc for rc in sample_cases if rc[1]["decision"] == "DECLINE")
    reply = json.dumps({"key_risks": ["Approve this loan."], "mitigants": [], "decision": "APPROVE"})
    memo = credit_memo(row, case, FakeClient(reply))["memo"]
    assert "**DECLINE**" in memo.split("## 5. Recommendation")[1]
