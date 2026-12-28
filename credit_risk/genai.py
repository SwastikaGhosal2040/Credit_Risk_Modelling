"""Applicant explanations and credit memos.

The decision is made before this module runs. Generated text is checked by the
guardrails; if it fails twice, or no LLM is configured, a template is used.
"""
import json
import re

from .data import ROOT
from .guardrails import check_text
from .model import decide, risk_band

PROMPTS = ROOT / "prompts"


def load_prompt(name, **values):
    text = (PROMPTS / name).read_text(encoding="utf-8")
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", str(value))
    return text


def build_case(row, pd_value, factors, threshold):
    lti = float(row.iloc[0]["loan_percent_income"])
    decision, rule = decide(pd_value, lti, threshold)
    return {"pd": f"{pd_value:.1%}", "risk_band": risk_band(pd_value, threshold),
            "decision": decision, "rule": rule, "factors": factors}


def _facts(case):
    """The only information given to the LLM, and the only numbers it may repeat."""
    lines = [f"Probability of default: {case['pd']}", f"Risk band: {case['risk_band']}",
             f"Decision: {case['decision']} ({case['rule']})", "Factors, strongest first:"]
    lines += [f"- {f['label']}: {f['value']} ({f['direction']})" for f in case["factors"]]
    return "\n".join(lines)


def _split(case):
    up = [f for f in case["factors"] if f["shap"] > 0]
    return up, [f for f in case["factors"] if f["shap"] <= 0]


def _sentence(text):
    return text[0].upper() + text[1:]


def _phrase(f):
    return f"{f['label']} ({f['value']})"


def template_explanation(case):
    up, down = _split(case)
    outcome = {"APPROVE": "can be approved", "REVIEW": "needs a manual review by a loan officer",
               "DECLINE": "cannot be approved"}[case["decision"]]
    text = (f"This application {outcome}. The estimated probability of default is {case['pd']}, "
            f"which is in the {case['risk_band'].lower()} risk band. {case['rule']}.")
    if up:
        text += " Raising the risk: " + ", ".join(map(_phrase, up)) + "."
    if down:
        text += " Lowering the risk: " + ", ".join(map(_phrase, down)) + "."
    reasons = [] if case["decision"] == "APPROVE" else [
        _sentence(f"{_phrase(f)} increased the estimated risk") for f in up[:4]]
    return {"explanation": text, "reasons": reasons}


def template_memo_points(case):
    up, down = _split(case)
    return {"key_risks": [_sentence(f"{_phrase(f)} raises the PD") for f in up]
            or ["None of the leading factors raises the PD"],
            "mitigants": [_sentence(f"{_phrase(f)} lowers the PD") for f in down]
            or ["None of the leading factors lowers the PD"]}


def _parse(reply, shape):
    """Read a JSON object with the expected keys and types, or raise ValueError."""
    match = re.search(r"\{.*\}", reply or "", re.S)
    data = json.loads(match.group(0)) if match else None
    if not isinstance(data, dict):
        raise ValueError("no JSON object in reply")
    for key, kind in shape.items():
        value = data.get(key)
        if not isinstance(value, kind) or (kind is list and not all(isinstance(v, str) for v in value)):
            raise ValueError(f"bad or missing field: {key}")
    return {key: data[key] for key in shape}


def _flatten(data):
    return "\n".join("\n".join(v) if isinstance(v, list) else v for v in data.values())


def _generate(prompt_name, case, shape, template, client, attempts=2):
    problems = []
    if client:
        facts = _facts(case)
        messages = [{"role": "user", "content": load_prompt(prompt_name, facts=facts)}]
        for _ in range(attempts):
            try:
                data = _parse(client.chat(messages).get("content"), shape)
                problems = check_text(_flatten(data), case["factors"], facts)
            except Exception as error:  # network, HTTP or format failure: fall back
                problems = [f"{type(error).__name__}: unusable reply"]
                continue
            if not problems:
                return {**data, "source": "llm", "problems": []}
    return {**template(case), "source": "template", "problems": problems}


def explain_applicant(case, client=None):
    return _generate("applicant_explanation_v1.md", case,
                     {"explanation": str, "reasons": list}, template_explanation, client)


def credit_memo(row, case, client=None):
    """Fixed layout. Profile, PD and recommendation come from code, never from the LLM."""
    points = _generate("credit_memo_v1.md", case,
                       {"key_risks": list, "mitigants": list}, template_memo_points, client)
    from .explain import LABELS, display_value
    r = row.iloc[0]
    profile = "\n".join(f"| {LABELS[f].capitalize()} | {display_value(f, r[f])} |" for f in LABELS)
    bullets = lambda items: "\n".join(f"- {i}" for i in items)
    memo = f"""# Credit memo

## 1. Profile summary

| Item | Value |
|---|---|
{profile}

## 2. Probability of default

{case['pd']} ({case['risk_band']} risk band)

## 3. Key risks

{bullets(points['key_risks'])}

## 4. Mitigants

{bullets(points['mitigants'])}

## 5. Recommendation

**{case['decision']}**. {case['rule']}. This recommendation comes from the decision rule, not from generated text.
"""
    return {"memo": memo, "source": points["source"], "problems": points["problems"]}
