"""Streamlit app: applicant form -> PD -> SHAP chart -> explanation -> memo, plus portfolio Q&A.

Run with: streamlit run app.py
"""
import matplotlib.pyplot as plt
import streamlit as st

from credit_risk.genai import credit_memo, explain_applicant
from credit_risk.llm import client_from_env
from credit_risk.model import HOME, INTENT, make_applicant
from credit_risk.portfolio import answer
from credit_risk.service import train_service

st.set_page_config(page_title="Credit risk assistant", layout="wide")


@st.cache_resource(show_spinner="Training the model (first run only)...")
def service():
    return train_service()


def factor_chart(factors):
    factors = factors[::-1]
    values = [f["shap"] for f in factors]
    fig, ax = plt.subplots(figsize=(7, 2.9))
    ax.barh([f"{f['label']}: {f['value']}" for f in factors], values, height=0.55,
            color=["#ec4647" if v > 0 else "#257de0" for v in values])
    ax.axvline(0, color="#666666", linewidth=0.8)
    pad = 0.04 * max(abs(v) for v in values)
    for i, v in enumerate(values):
        ax.text(v + (pad if v > 0 else -pad), i, f"{v:+.2f}", va="center",
                ha="left" if v > 0 else "right", fontsize=9, color="#191919")
    ax.margins(x=0.18)
    ax.set_xlabel("Effect on risk (log-odds): left lowers it, right raises it", color="#666666")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(left=False, colors="#191919")
    fig.tight_layout()
    return fig


def pretty(value):
    return {"DEBTCONSOLIDATION": "Debt consolidation",
            "HOMEIMPROVEMENT": "Home improvement"}.get(value, value.capitalize())


svc, client = service(), client_from_env()
st.title("Credit risk assistant")
st.caption("The model and a fixed rule make the decision. Generated text only explains it. "
           + ("LLM connected." if client else "No LLM configured: using built-in templates."))
applicant_tab, portfolio_tab = st.tabs(["Assess an applicant", "Ask about the portfolio"])

with applicant_tab:
    form_col, result_col = st.columns([1, 2], gap="large")
    with form_col, st.form("applicant"):
        income = st.number_input("Annual income ($)", 4_000, 6_000_000, 42_000, step=1_000)
        amount = st.number_input("Loan amount ($)", 500, 35_000, 12_000, step=500)
        intent = st.selectbox("Loan purpose", INTENT, index=4, format_func=pretty)
        home = st.selectbox("Home ownership", HOME, format_func=pretty)
        employed = st.number_input("Years employed (leave empty if unknown)", 0, 60, 3)
        history = st.number_input("Credit history (years)", 0, 60, 4)
        prior = st.checkbox("Previous default on file")
        submitted = st.form_submit_button("Assess", type="primary")
    if submitted:
        row = make_applicant(income, home, employed, intent, amount, prior, history)
        case = svc.case(row)
        st.session_state["assessment"] = (case, explain_applicant(case, client),
                                          credit_memo(row, case, client))
    with result_col:
        if "assessment" not in st.session_state:
            st.info("Fill in the form and select Assess.")
        else:
            case, text, memo = st.session_state["assessment"]
            a, b, c = st.columns(3)
            a.metric("Probability of default", case["pd"])
            b.metric("Risk band", case["risk_band"])
            c.metric("Decision", case["decision"].capitalize())
            fig = factor_chart(case["factors"])
            st.pyplot(fig)
            plt.close(fig)
            st.subheader("Explanation")
            st.markdown(text["explanation"].replace("$", r"\$"))
            for reason in text["reasons"]:
                st.markdown("- " + reason.replace("$", r"\$"))
            if text["problems"] or memo["problems"]:
                st.caption("A generated reply failed the safety checks, so a template was used.")
            st.download_button("Download credit memo", memo["memo"], "credit_memo.md", "text/markdown")

with portfolio_tab:
    question = st.text_input("Question", "Default rate for renters with debt consolidation loans?")
    if question:
        reply = answer(question, svc.data, client)
        st.markdown(reply["text"].replace("$", r"\$"))
        if reply["result"]:
            with st.expander("Query that produced this answer"):
                st.json(reply["result"])
