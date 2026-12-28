# 13 · Credit Risk Modelling with Generative AI

**Module:** Generative AI (Python, scikit-learn, SHAP, an LLM API, Streamlit)  **Dataset:** [Credit Risk Dataset (Kaggle, laotse)](https://www.kaggle.com/datasets/laotse/credit-risk-dataset)  **Column profile:** [DATA_PROFILE.md](DATA_PROFILE.md)

**Live app:** [credit-risk-modelling-swastika.streamlit.app](https://credit-risk-modelling-swastika.streamlit.app)

---

## 1. Project description

**Business context.** A lender wants to automate first-level credit decisions. It needs (a) an accurate, explainable **probability-of-default (PD) model**, and (b) a **GenAI layer** that turns each model decision into a clear explanation and a credit memo for loan officers, and that lets managers query the portfolio in plain English. The model must stay the decision-maker; the LLM only explains and summarises.

**Objective.** Clean the data, analyse default drivers, train and validate PD models (handling leakage and class imbalance), explain them with SHAP, then build an LLM-powered app that generates applicant explanations, credit memos and natural-language portfolio answers, with guardrails.

**Stakeholders.** Credit-risk team, loan officers, compliance / model-risk management, applicants (adverse-action notices).

**Key questions**
1. Which borrower and loan features drive default?
2. How accurate is a PD model, with and without the lender's own grade and rate?
3. Which applicants should be approved, reviewed or declined (threshold and cost)?
4. How can an LLM explain decisions faithfully and safely?

### Answers to the key questions

1. **What drives default?** The lender's grade has the strongest link: default rises from 10% for grade A to 98% for grade G. Among borrower features it is affordability: 22% default when the loan is 20–30% of income, 69% at 30–40%. Low income, renting and a previous default also raise risk; age barely matters. *Evidence: [section 6](#6-observations-from-this-data), [notebook](credit_risk_model.ipynb) Part A and Part B section 5.*
2. **How accurate is the PD model?** Gradient boosting reaches a test ROC-AUC of **0.949 with** the lender's grade and rate and **0.908 without** them. The deployed model also leaves out age and scores **0.899**. *Evidence: [section 9](#9-results), notebook Part B sections 3–4.*
3. **Who should be approved, reviewed or declined?** Approve when PD is below 17% and the loan is at most 30% of income. Decline when PD is 50% or more. Review everyone else. The 17% cut-off assumes a missed default costs 5 times a rejected good loan. Approved loans default at 6%, reviewed at 27% and declined at 92%. *Evidence: [section 9](#9-results), notebook Part B section 4.*
4. **How can an LLM explain decisions faithfully and safely?** The model and fixed rules decide; the LLM only explains. Replies are checked for reasons the model did not use, wrong numbers and protected attributes, and a template replaces any reply that fails twice. So far this is tested with simulated replies only, not a live LLM. *Evidence: [section 5C](#c-generative-ai-layer-and-its-tests), [`guardrails.py`](credit_risk/guardrails.py), [`tests/`](tests), [section 11](#11-limitations).*

## 2. Dataset

`credit_risk_dataset.csv`: 32,581 loans × 12 columns.

| Column | Meaning | Notes |
|---|---|---|
| `person_age` | Age | 5 rows over 100 (max 144) |
| `person_income` | Annual income | 4k – 6M, heavily skewed |
| `person_home_ownership` | RENT / MORTGAGE / OWN / OTHER | |
| `person_emp_length` | Years employed | 2.7% missing; 2 rows over 60 |
| `loan_intent` | EDUCATION / MEDICAL / VENTURE / PERSONAL / DEBTCONSOLIDATION / HOMEIMPROVEMENT | |
| `loan_grade` | A–G (lender's risk grade) | **Leakage risk** |
| `loan_amnt` | Loan amount | 500 – 35,000 |
| `loan_int_rate` | Interest rate | 9.6% missing; set by grade (**leakage risk**) |
| `loan_status` | **Target**: 1 = default | 21.8% |
| `loan_percent_income` | Loan ÷ income | |
| `cb_person_default_on_file` | Past default Y/N | |
| `cb_person_cred_hist_length` | Credit history (years) | |

---

## 3. Data cleaning

| # | Step | Code idea | Result |
|---|---|---|---|
| 1 | Remove exact duplicates | `df.drop_duplicates()` | −165 rows |
| 2 | Remove impossible ages / employment | `age ≤ 100`, `emp_length ≤ 60` | −7 rows → **32,409 rows** |
| 3 | Impute `loan_int_rate` **within grade** | `groupby('loan_grade').transform(lambda s: s.fillna(s.median()))` | Rates are priced by grade |
| 4 | Impute `person_emp_length` | Median, plus a `emp_missing` flag | |
| 5 | Transform skewed income | `log_income = np.log(person_income)` | |
| 6 | Encode | One-hot for home ownership, intent and default-on-file; ordinal for grade (only in the "with grade" model) | |
| 7 | Split **before** fitting anything | `train_test_split(stratify=y, test_size=0.2, random_state=42)` | No leakage from imputation or scaling |
| 8 | Pipeline | `ColumnTransformer` + model in one `Pipeline` | Same transforms in training and in the app |
| 9 | Data checks | Interest rate ranges overlap across grades C–E (min 6.0%) | Flag as a data-quality note |

---

## 4. Exploratory data analysis (EDA)

- Target balance (21.9% default) and its implication: use stratification and class weights, and judge models by PR-AUC/recall, not accuracy
- **Default rate by** grade, home ownership, intent, past default, income quintile, loan-to-income band, age band (bar charts with a baseline line)
- Box plots of income, loan amount, rate and loan-to-income by status
- Correlation heat map; **WoE / Information Value** table to rank features the way credit scorecards do
- Interest-rate distribution by grade (shows why grade and rate are near-duplicates of the lender's judgement)

---

## 5. Modelling & testing

### A. Models

| Model | Features | ROC-AUC | PR-AUC | KS |
|---|---|---|---|---|
| Logistic Regression (balanced) | all incl. grade & rate | 0.876 | 0.710 | 0.61 |
| Gradient Boosting (HistGB) | all incl. grade & rate | **0.948** | **0.906** | **0.76** |
| Logistic Regression | **without** grade & rate | 0.818 | 0.630 | 0.49 |
| Gradient Boosting | **without** grade & rate | 0.904 | 0.821 | 0.65 |

*(80/20 stratified split, random_state = 42. Reproduce these and add cross-validation.)*

**Leakage discussion:** grade and rate add ~4–6 AUC points but are the lender's own risk view. Use the "without" model if the goal is to *replace* manual grading, or "with" if grading already happens upstream. Document the choice.

### B. Model testing checklist

| Test | Method | Pass condition |
|---|---|---|
| Generalisation | 5-fold stratified CV | AUC std < 0.01 |
| Overfitting | Train vs test AUC gap | < 0.03 |
| Calibration | Reliability curve, Brier score | Predicted PD ≈ observed default per decile |
| Threshold | Cost matrix (e.g. missed default = 5× a rejected good loan) | Choose the threshold that minimises expected cost; report recall and precision there |
| Stability | PSI of score distribution between train and test | PSI < 0.1 |
| Fairness | Approval rate and default rate by age band; equal-opportunity gap | Gap documented; no protected attributes in explanations |
| Explainability | SHAP global + local; sign checks (higher loan-to-income → higher PD) | Directions make business sense |

### C. Generative AI layer and its tests

1. **Applicant explanation.** Prompt = applicant features + PD + risk band + top-5 SHAP factors (name, value, direction). The LLM returns a plain-language explanation and 3–4 adverse-action reasons. **The LLM never sees or changes the decision logic.**
2. **Credit memo.** A fixed template: profile summary → PD and band → key risks → mitigants → recommendation (from the rule, not the LLM).
3. **Portfolio Q&A (tool use).** The user asks, "Default rate for renters with debt-consolidation loans?" The LLM calls a `query_portfolio(filters)` tool → pandas runs it → the LLM summarises the returned numbers.
4. **GenAI tests:**
   - *Faithfulness:* every factor the LLM mentions must be in the SHAP top-5 list (automated string check over 100 sampled applicants).
   - *Number accuracy:* the PD and amounts in the text must equal the model output (regex check).
   - *No protected attributes:* age must not appear as a reason (blocklist check).
   - *Consistency:* the same input gives the same reasons (temperature 0); log prompts and responses.
   - *Q&A accuracy:* compare 20 answers against hand-written pandas results.

---

## 6. Observations (from this data)

1. **After cleaning:** 32,409 loans, **21.9% default**.
2. **Lender grade is extremely predictive:** default rises from A 10% → B 16% → C 21% → **D 59% → E 65% → F 71% → G 98%**. There's a cliff between C and D.
3. **Affordability is the strongest borrower-side signal:** loan-to-income ≤ 10% → 12% default; 20–30% → 22%; **30–40% → 69%; above 40% → 74%**.
4. **Income:** the bottom income quintile (≤ $35k) defaults at **43%**, the top quintile at 9%.
5. **Housing:** renters 31.6% and "other" 31.1% vs mortgage 12.6% and **owners 7.5%**.
6. **History:** applicants with a previous default default at **37.9%** vs 18.4% without.
7. **Purpose:** debt consolidation (28.7%), medical (26.8%) and home improvement (26.2%) are riskiest; venture (14.9%) and education (17.3%) are safest.
8. **Age is not a driver** (21–26% across bands). That's good for fairness, since age can be excluded without hurting accuracy.
9. **Models:** gradient boosting reaches **AUC 0.95** (0.90 without grade and rate) and clearly beats logistic regression. Grade and rate add ~4–6 AUC points.

## 7. Recommendations

1. **Hard affordability rule:** refer or decline when loan-to-income > 30% (default jumps from 22% to 69%+), whatever the other factors.
2. **Use the gradient-boosting PD model** for approve / review / decline bands, with the threshold set from a cost matrix, not 0.5.
3. **Re-examine grades D–G:** with 59–98% default, these loans are rarely profitable even at high rates. Tighten eligibility or require collateral.
4. **Price for housing and history:** renters and prior defaulters need a risk premium or smaller limits; owners can get faster approvals.
5. **Deploy the LLM as an explainer only,** with faithfulness and protected-attribute checks in CI. Loan officers get memos in seconds and applicants get clear adverse-action reasons.
6. **Model governance:** monitor PSI monthly, recalibrate quarterly, and keep a fairness report by age band.

## 8. Deliverables

| File | What it is |
|---|---|
| [`credit_risk_model.ipynb`](credit_risk_model.ipynb) | Part A: 23-step EDA with hypothesis tests, KPIs and dashboard charts. Part B: models and validation. Outputs are saved |
| [`data/credit_risk_dataset_cleaned.csv`](data/credit_risk_dataset_cleaned.csv) | Cleaned data with derived columns, for analysis and dashboards. The model does not use it |
| [`app.py`](app.py) | Streamlit app: applicant form → PD → SHAP chart → explanation → downloadable memo, plus portfolio Q&A |
| [`credit_risk/`](credit_risk) | Shared code used by the notebook, the app and the tests |
| [`prompts/`](prompts) | Versioned LLM prompt templates |
| [`tests/`](tests) | Faithfulness, number, protected-attribute, model and 20-question Q&A checks |
| [`reports/metrics.json`](reports/metrics.json) | Metrics written by the notebook |

![Demo of the app](assets/demo.gif)

### Try it online

[Open the live app](https://credit-risk-modelling-swastika.streamlit.app). It runs on Streamlit Community Cloud with the built-in templates, no LLM. If it is asleep after a quiet spell, wake it and allow a minute to start.

### Run it

Tested with Python 3.12.

```
pip install -r requirements.txt
streamlit run app.py
python -m pytest
```

The app trains the model when it first starts, which takes a few seconds.

**Optional LLM.** Without one, explanations come from built-in templates and portfolio questions from a keyword parser. To use an LLM, set `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL` for any service with a chat-completions API. Replies that fail the checks twice are replaced by the template.

---

## 9. Results

Measured on the 20% test set (6,482 loans). Section 5 lists the original targets; this table is what the notebook produces.

| Model | Grade & rate | ROC-AUC | PR-AUC | KS | 5-fold AUC |
|---|---|---|---|---|---|
| Logistic regression | yes | 0.869 | 0.693 | 0.59 | 0.869 ± 0.006 |
| Gradient boosting | yes | 0.949 | 0.907 | 0.76 | 0.944 ± 0.002 |
| Logistic regression | no | 0.818 | 0.629 | 0.49 | 0.817 ± 0.005 |
| Gradient boosting | no | 0.908 | 0.823 | 0.64 | 0.895 ± 0.004 |
| **Deployed model** | no (and no age) | **0.899** | **0.810** | **0.62** | 0.892 ± 0.005 |

The deployed model leaves out grade and rate because it replaces manual grading, and age because it is a protected attribute. It uses small trees to limit overfitting. A higher loan-to-income ratio can never lower the PD; this constraint costs about 0.002 AUC.

| Check | Result | Condition |
|---|---|---|
| 5-fold AUC standard deviation | 0.005 | < 0.01 |
| Train minus test AUC | 0.015 | < 0.03 |
| Largest calibration gap in any decile | 0.027 | < 0.05 |
| PSI, train to test | 0.003 | < 0.1 |
| Brier score | 0.085 | reported |

**Threshold.** With a missed default costing 5 times a rejected good loan, the best PD cut-off is 0.17. It catches 82% of defaults at 53% precision, and costs 30% less per loan than a 0.50 cut-off.

| Decision | Rule | Share of loans | Default rate |
|---|---|---|---|
| Approve | PD < 0.17 and loan-to-income ≤ 30% | 64% | 6% |
| Review | Everything else | 23% | 27% |
| Decline | PD ≥ 0.50 | 13% | 92% |

---

## 10. Fairness

Age is not a model input and cannot be given as a reason. Among applicants who repaid, approval rates by age still range from 76% (20–25) to 82% (46–55), a gap of 5.7 points. The 46–55 and 56+ groups have only 102 and 33 test loans, so their figures are uncertain. Credit history length stays in the model and is strongly correlated with age (0.81), so it can act as a proxy.

## 11. Limitations

- The LLM path is tested with simulated replies only. `tests/test_live_llm.py` runs against a real service once one is configured, and should pass before any real use.
- The text checks use word patterns. They catch known wording, not every possible paraphrase.
- The 5:1 cost ratio is an assumption. Replace it with the lender's real losses.
- The data has no dates, so performance over time is untested. PSI compares two random splits, not two periods.
- With an LLM configured, applicant facts such as income are sent to that service, and prompts and replies are logged in `logs/` (not committed).
- This is a learning project, not a system approved for real lending.
