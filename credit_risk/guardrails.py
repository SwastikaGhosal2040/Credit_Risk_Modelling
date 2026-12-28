"""Checks that generated text must pass before anyone sees it."""
import re

PROTECTED = re.compile(
    r"\b(age|aged|ages|years? old|young(er)?|old(er)? (person|people|applicant)s?|elderly|senior citizen|"
    r"gender|sex|male|female|woman|women|man|men|race|racial|ethnic\w*|religio\w*|"
    r"nationality|national origin|marital|married|divorced|pregnan\w*|disab\w*)\b", re.I)

MENTIONS = {
    "loan_percent_income": r"loan[- ]to[- ]income|share of (your |their |the )?(annual )?income|percent(age)? of income",
    "person_income": r"\b(income|salary|earnings)\b",
    "loan_amnt": r"\b(loan amount|amount requested|loan size|size of the loan)\b",
    "person_emp_length": r"\b(employ\w*|job tenure|time in work)\b",
    "cb_person_cred_hist_length": r"\b(credit history|credit file|length of credit)\b",
    "cb_person_default_on_file": r"\b(previous|prior|past|earlier) defaults?\b|default on file",
    "person_home_ownership": r"\b(home[- ]?owner\w*|rent|rents|renter|renting|mortgage|housing)\b",
    "loan_intent": r"\b(loan purpose|purpose of the loan|loan intent)\b",
    "loan_grade": r"\b(loan|credit|risk) grade\b",
    "loan_int_rate": r"\binterest rate\b",
}
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def mentioned_features(text):
    # Remove the ratio first, so "loan-to-income" is not also read as "income".
    ratio = re.compile(MENTIONS["loan_percent_income"], re.I)
    rest = ratio.sub(" ", text)
    found = {f for f, rx in MENTIONS.items()
             if f != "loan_percent_income" and re.search(rx, rest, re.I)}
    return found | ({"loan_percent_income"} if ratio.search(text) else set())


def numbers(text):
    return {float(n.replace(",", "")) for n in NUMBER.findall(text)}


def check_faithful(text, factors):
    extra = mentioned_features(text) - {f["feature"] for f in factors}
    return [f"mentions a factor outside the top list: {f}" for f in sorted(extra)]


def check_numbers(text, allowed_text):
    return [f"number not in the model output: {n:g}"
            for n in sorted(numbers(text) - numbers(allowed_text))]


def check_protected(text):
    return [f"protected attribute: {m.group(0)}" for m in PROTECTED.finditer(text)]


def check_text(text, factors, allowed_text):
    return check_faithful(text, factors) + check_numbers(text, allowed_text) + check_protected(text)
