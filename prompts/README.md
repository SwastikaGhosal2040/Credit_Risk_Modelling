# Prompts

Each file name ends in a version number. To change a prompt, add a new version and update the file name in the code, so logged replies can be traced to the exact wording.

| File | Used by | Output |
|---|---|---|
| `applicant_explanation_v1.md` | `genai.explain_applicant` | Explanation and up to 4 reasons (JSON) |
| `credit_memo_v1.md` | `genai.credit_memo` | Key risks and mitigants (JSON) |
| `portfolio_qa_v1.md` | `portfolio.answer` | Tool call, then a short answer |
