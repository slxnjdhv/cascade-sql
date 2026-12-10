# Annotation protocol: wrong Text-to-SQL answers (blinded)

You will label 100 cases in `blinded_annotation_sheet.csv` (open it in Excel or Google Sheets).
Each row is a question from the BIRD benchmark where a small language model's SQL query returned a
different result from the benchmark's reference query. Cases are in random order. You are not shown how
confident the system was, or why a case was selected. Please do not look these up, and do not discuss
cases with the other annotator until both of you have finished.

Time needed: about 1–2 minutes per case (2–3 hours in total). You may stop and resume.

## For each case

1. Read the **question** and the **evidence**. The evidence is a hint written by the benchmark authors.
2. Compare the **predicted SQL** and **reference SQL**, and their results (first rows shown).
3. Decide which single category best explains why the results differ, and write its code in
   **category**.
4. In **defensible_prediction**, write **yes** if a reasonable expert could accept the predicted query as
   a correct answer to the question (given the evidence), otherwise **no**.
5. Optionally add a short note.

## Categories (use the code)

| Code | Category | Use when |
|---|---|---|
| REF | Incorrect reference query | The reference SQL does not answer the question as asked (e.g. sorts the wrong way, wrong AND/OR precedence, wrong column), and the prediction is correct or closer. |
| EVID | Incorrect or misleading evidence | The evidence text names a wrong value, table or formula, and the prediction follows the evidence. |
| AMBIG | Ambiguous question | The question allows more than one reasonable reading, and the prediction matches a different reading from the reference. |
| EQUIV | Equivalent answer, different format | Both queries answer the question, but the output differs only in format: rounding, an extra or missing column, percentage vs. fraction, date format, duplicate rows. |
| PROJ | Wrong projection | The prediction returns the wrong columns. |
| FILT | Missing or wrong filter | A WHERE/HAVING condition is missing, extra or wrong. |
| LINK | Schema linking | Wrong table, column or join path. |
| AGG | Aggregation, DISTINCT or grouping | Wrong aggregate function, missing DISTINCT, wrong GROUP BY. |
| NEST | Nested logic or question semantics | Wrong sub-query logic, ranking, comparison, or misunderstanding of what is asked. |
| TYPE | Output type or arithmetic | Integer division, date casts, string/number comparison, case sensitivity, NULL handling. |
| OTHER | Other | Anything else; explain in notes. |

REF, EVID and AMBIG are "not a model error" categories. All others are genuine model errors.

## Rules

- Choose the **single main** reason. If several apply, pick the one that, if fixed, would make the result match.
- Judge against the question first; use the evidence as the benchmark intends.
- If unsure between two categories, pick one and note the other.
- Do not change the cases or their order.

## After both annotators finish

Disagreements are resolved by discussion between the two annotators, with the reason recorded. Agreement is reported as Cohen's kappa on the category codes, and separately on the "not a model error" grouping (REF/EVID/AMBIG vs. the rest).
