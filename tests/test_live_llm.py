"""Runs only when LLM_BASE_URL, LLM_API_KEY and LLM_MODEL are set. Makes paid API calls."""
import pytest

from credit_risk.genai import explain_applicant
from credit_risk.llm import client_from_env

client = client_from_env()


@pytest.mark.skipif(client is None, reason="no LLM configured")
def test_most_live_replies_pass_the_guardrails(sample_cases):
    sources = [explain_applicant(case, client)["source"] for _, case in sample_cases[:10]]
    assert sources.count("llm") >= 8
