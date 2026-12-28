"""Portfolio questions: a validated pandas query, with an LLM or keywords choosing its arguments."""
import json
import re

from .guardrails import check_numbers
from .model import GRADES, HOME, INTENT

CATEGORIES = {"person_home_ownership": HOME, "loan_intent": INTENT, "loan_grade": GRADES,
              "cb_person_default_on_file": ["Y", "N"]}
RANGES = ["person_income", "loan_amnt", "loan_percent_income", "loan_int_rate"]
METRICS = {"default_rate": ("loan_status", "mean"), "loan_count": ("loan_status", "size"),
           "average_loan": ("loan_amnt", "mean"), "average_income": ("person_income", "mean"),
           "average_rate": ("loan_int_rate", "mean"), "total_lent": ("loan_amnt", "sum")}

_range = {"type": "object", "properties": {"min": {"type": "number"}, "max": {"type": "number"}}}
TOOL = {"type": "function", "function": {
    "name": "query_portfolio",
    "description": "Compute one metric over the loan portfolio. Range limits are inclusive. "
                   "loan_percent_income is a fraction: 0.3 means 30%.",
    "parameters": {"type": "object", "required": ["metric"], "properties": {
        "metric": {"type": "string", "enum": list(METRICS)},
        "group_by": {"type": "string", "enum": list(CATEGORIES)},
        "filters": {"type": "object", "additionalProperties": False, "properties": {
            **{c: {"type": "array", "items": {"type": "string", "enum": v}} for c, v in CATEGORIES.items()},
            **{c: _range for c in RANGES}}}}}}}


def query_portfolio(df, metric, filters=None, group_by=None):
    """Only listed metrics, columns and values are accepted; nothing is evaluated as code."""
    if metric not in METRICS:
        raise ValueError(f"unknown metric: {metric}")
    if group_by is not None and group_by not in CATEGORIES:
        raise ValueError(f"cannot group by: {group_by}")
    for column, wanted in (filters or {}).items():
        if column in CATEGORIES:
            if not isinstance(wanted, list) or not set(wanted) <= set(CATEGORIES[column]):
                raise ValueError(f"unknown value for {column}: {wanted}")
            df = df[df[column].isin(wanted)]
        elif column in RANGES:
            if not isinstance(wanted, dict) or not set(wanted) <= {"min", "max"}:
                raise ValueError(f"bad range for {column}: {wanted}")
            if "min" in wanted:
                df = df[df[column] >= float(wanted["min"])]
            if "max" in wanted:
                df = df[df[column] <= float(wanted["max"])]
        else:
            raise ValueError(f"cannot filter on: {column}")
    column, how = METRICS[metric]
    result = {"metric": metric, "filters": filters or {}, "loans": len(df)}
    if group_by:
        grouped = df.groupby(group_by)[column].agg(how).sort_values(ascending=False)
        result["groups"] = {k: float(v) for k, v in grouped.items()}
    else:
        result["value"] = float(df[column].agg(how)) if len(df) else None
    return result


def show(metric, value):
    if metric == "default_rate":
        return f"{value:.1%}"
    if metric == "loan_count":
        return f"{value:,.0f}"
    return f"{value:.2f}%" if metric == "average_rate" else f"${value:,.0f}"


def summarise(result):
    name = result["metric"].replace("_", " ")
    if not result["loans"]:
        return "No loans match that question."
    if "groups" in result:
        rows = ", ".join(f"{k}: {show(result['metric'], v)}" for k, v in result["groups"].items())
        return f"{name.capitalize()} by group, highest first: {rows}. Based on {result['loans']:,} loans."
    return f"The {name} is {show(result['metric'], result['value'])}, based on {result['loans']:,} loans."


HOME_WORDS = {"RENT": r"\brent(ers?|ing)?\b", "MORTGAGE": r"\bmortgages?\b",
              "OWN": r"\b(home ?owners?|owners?|own)\b"}
INTENT_WORDS = {"EDUCATION": r"\beducation\b", "MEDICAL": r"\bmedical\b", "VENTURE": r"\bventure\b",
                "PERSONAL": r"\bpersonal\b", "DEBTCONSOLIDATION": r"\bdebt[- ]?consolidation\b",
                "HOMEIMPROVEMENT": r"\bhome[- ]?improvement\b"}
GROUP_WORDS = {"loan_grade": r"\bby (loan )?grade\b", "loan_intent": r"\bby (loan )?(purpose|intent)\b",
               "person_home_ownership": r"\bby (home ownership|housing)\b",
               "cb_person_default_on_file": r"\bby (previous|prior|past) default\b"}
RANGE_WORDS = {"loan_percent_income": r"loan[- ]to[- ]income", "person_income": r"income",
               "loan_amnt": r"(?:loan amount|loans?)", "loan_int_rate": r"(?:interest )?rate"}


def parse_question(question):
    """Keyword parser used when no LLM is configured. Returns None if it is unsure."""
    q = question.lower()
    metric = next((m for m, rx in {
        "average_rate": r"(average|mean) (interest )?rate", "average_income": r"(average|mean) income",
        "average_loan": r"(average|mean) loan", "total_lent": r"\btotal (lent|amount|lending)\b",
        "loan_count": r"how many|number of", "default_rate": r"default rate|how risky|share .*default",
    }.items() if re.search(rx, q)), None)
    if metric is None or re.search(r"\bage|\baged|years old", q):
        return None
    filters = {}
    home = [k for k, rx in HOME_WORDS.items() if re.search(rx, q)]
    intent = [k for k, rx in INTENT_WORDS.items() if re.search(rx, q)]
    grades = [g.upper() for g in re.findall(r"\bgrades? ([a-g])\b", q)]
    if home:
        filters["person_home_ownership"] = home
    if intent:
        filters["loan_intent"] = intent
    if grades:
        filters["loan_grade"] = grades
    if re.search(r"(without|no) (a )?(previous|prior|past) default", q):
        filters["cb_person_default_on_file"] = ["N"]
    elif re.search(r"with (a )?(previous|prior|past) default", q):
        filters["cb_person_default_on_file"] = ["Y"]
    for column, words in RANGE_WORDS.items():
        # "at least/at most" are inclusive, matching query_portfolio.
        m = re.search(words + r" (?:of )?(at least|at most) \$?([\d,.]*\d)(%?)", q)
        if m:
            value = float(m.group(2).replace(",", ""))
            if column == "loan_percent_income" and m.group(3):
                value /= 100
            filters[column] = {"min" if m.group(1) == "at least" else "max": value}
            q = q.replace(m.group(0), " ")
    group = next((c for c, rx in GROUP_WORDS.items() if re.search(rx, q)), None)
    if re.search(r"\b(over|under|above|below|more than|less than|between)\b", q):
        return None  # a limit it cannot read exactly: better no answer than a wrong one
    return {"metric": metric, "filters": filters, "group_by": group}


def answer(question, df, client=None):
    """Return {"text", "result", "source"}. Every number comes from pandas."""
    if client:
        from .genai import load_prompt
        messages = [{"role": "system", "content": load_prompt("portfolio_qa_v1.md")},
                    {"role": "user", "content": question}]
        try:
            reply = client.chat(messages, tools=[TOOL])
            calls = reply.get("tool_calls") or []
            if calls:
                call = calls[0]
                args = json.loads(call["function"]["arguments"])
                result = query_portfolio(df, args["metric"], args.get("filters"), args.get("group_by"))
                facts = summarise(result)
                messages += [{"role": "assistant", "content": reply.get("content"), "tool_calls": [call]},
                             {"role": "tool", "tool_call_id": call["id"], "content": facts}]
                text = client.chat(messages, tools=[TOOL]).get("content") or ""
                if not text or check_numbers(text, facts + " " + question):
                    text = facts
                return {"text": text, "result": result, "source": "llm"}
        except Exception:
            pass  # fall through to the keyword parser
    parsed = parse_question(question)
    if parsed is None:
        return {"text": "I can't answer that reliably. Try a metric such as default rate, number of loans, "
                        "average loan or average income, with filters like renters, medical loans, grade D or "
                        "'income at least 50000'.", "result": None, "source": "none"}
    result = query_portfolio(df, **parsed)
    return {"text": summarise(result), "result": result, "source": "keywords"}
