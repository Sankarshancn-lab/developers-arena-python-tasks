"""Generate truthful career materials and update verified project progress."""

import argparse
from pathlib import Path

from scripts.build_documentation import evidence, markdown_table, verify

ROOT = Path(__file__).resolve().parents[1]

REPORTS = ROOT / "reports"

CAREER = REPORTS / "career"

TITLE = "Customer Churn Risk and Retention Intelligence"

TASKS = {
    "resume": "Customize resume project entry",
    "linkedin": "Review and optimize LinkedIn project/profile draft",
    "interview": "Complete mock interview rehearsal",
    "networking": "Identify contacts and prepare tailored outreach",
}


def write(path: Path, content: str) -> None:
    """Write a UTF-8 document."""
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        content.strip() + "\n",
        encoding="utf-8",
    )


def generate(e: dict) -> None:
    """Build career drafts from existing verified evaluation evidence."""
    m = e["metrics"]

    ap = f"{m['average_precision']:.4f}"

    auc = f"{m['roc_auc']:.4f}"

    f1 = f"{m['f1']:.4f}"

    accuracy = f"{m['accuracy']:.1%}"

    capture = f"{e['capture10']:.1%}"

    count = e["tests"]

    write(CAREER / "resume_project.md", f"""
# Resume project entry

## {TITLE}

Python | pandas | scikit-learn | FastAPI | Streamlit | pytest | Git

- Developed an end-to-end churn classification and retention analytics
  capstone using 500 customer records, with stratified splitting,
  data-quality validation, EDA and leakage-aware model selection.

- Evaluated a frozen random forest on a 100-record internal holdout:
  AP {ap}, ROC-AUC {auc}, F1 {f1}; implemented threshold-based
  customer prioritization and descriptive model explanations.

- Built local FastAPI and Streamlit interfaces, risk ranking and an
  illustrative retention ROI calculator; passed {count} automated tests.

Keep the most relevant two or three bullets for each application.

The dataset may be synthetic; do not present internal results as verified
production performance or claim measured business savings.
""")

    write(CAREER / "linkedin_draft.md", f"""
# LinkedIn profile and project post draft

## Suggested headline

M.Tech Data Science Student | Python | SQL | Machine Learning |
Data Analytics | FastAPI | Streamlit

## Project description

Built an end-to-end Customer Churn Risk and Retention Intelligence capstone
covering data validation, EDA, feature selection, model comparison,
threshold optimization, explainability and local application deployment.

## Post draft

I completed a data science capstone focused on customer churn and
retention prioritization.

The project combines a reproducible machine learning pipeline with a
FastAPI prediction service and an interactive Streamlit dashboard.

On a frozen 100-customer internal holdout, the selected model achieved
Average Precision {ap}, F1 {f1} and accuracy {accuracy}.

The top 10% of ranked customers captured {capture} of observed churners.

The release test suite passed {count} automated tests.

An important learning was that unusually strong model performance
requires careful leakage investigation and data-provenance checks.

The dataset may be synthetic, and these are internal evaluation results,
not established real-world performance.

#DataScience #MachineLearning #Python #FastAPI #Streamlit

Add a repository link only after confirming publication and data rights.

Use only screenshots that are safe to share publicly.
""")

    write(CAREER / "interview_preparation.md", f"""
# Interview preparation

## 60-second explanation

The business challenge is to identify customers at risk of leaving and
help retention teams prioritize outreach.

I built a Python pipeline to validate data, perform EDA, compare models
and optimize a threshold.

The selected random forest was frozen before holdout evaluation.

I exposed the shared prediction service through FastAPI and built
a Streamlit dashboard for risk ranking, explanations and illustrative ROI.

## Technical questions with model answers

### 1. Why stratify the split?

Churn is uncommon. Stratification preserves class representation.

### 2. Why use Average Precision?

It summarizes precision-recall performance under class imbalance.

### 3. How did you prevent preprocessing leakage?

Preprocessing was fitted within training cross-validation pipelines.

### 4. What was the final model?

A reduced-feature random forest using five predictors.

### 5. How was the cutoff selected?

F1 was optimized using out-of-fold training scores, then frozen.

### 6. What did the final holdout confusion matrix show?

- True negatives: {e['tn']}
- False positives: {e['fp']}
- False negatives: {e['fn']}
- True positives: {e['tp']}

### 7. Why exclude TotalCharges?

Its consistency with the expected billing relationship was poor.

### 8. Does tenure prove a causal churn driver?

No. It is a strong association requiring feature-timing checks.

### 9. Are churn probabilities calibrated?

No. They are model scores and should not be treated as actual
probabilities of future churn.

### 10. How does explainability work?

Global permutation importance measures changes in model performance.

Reference substitution describes individual score sensitivity.

Neither establishes causality.

### 11. What does the ROI scenario establish?

An illustrative calculation using user-defined assumptions, not
actual savings or causal impact.

### 12. What would you improve before production use?

Validate real-world data provenance, feature timestamps, external
performance, calibration, monitoring and a controlled retention pilot.

### 13. How did you test deployment?

Unit, API, Streamlit and integration checks.

The release test suite recorded {count} passing tests.

### 14. What is the biggest limitation?

Small internal holdout and potential synthetic or rule-generated data.

## Actual holdout metrics

{markdown_table(e)}

## Mock interview rehearsal

- Explain the business problem without using technical jargon.
- Explain the pipeline from data collection to model deployment.
- Interpret the confusion matrix and the chosen threshold.
- Demonstrate the prediction and risk ranking pages.
- Explain limitations honestly and outline future improvements.

Complete the rehearsal before marking the interview task complete.
""")

    write(CAREER / "networking_plan.md", """
# Networking and outreach plan

## Target roles

- Junior data scientist
- Data analyst
- Junior machine learning engineer
- Business intelligence analyst
- Analytics or data science intern

## Preferred contacts

Identify three relevant professionals, alumni, recruiters or mentors.

Review their role and personalize each message before sending.

## Connection request draft

Hello [Name], I am an M.Tech Data Science student developing practical
skills in Python, analytics and machine learning.

I recently completed an end-to-end churn prediction capstone and would
value connecting with professionals working in your area.

## Follow-up draft

Thank you for connecting.

My recent capstone combines model development,
FastAPI and Streamlit.

I would appreciate any advice on the skills and portfolio evidence
most useful for entry-level analytics roles.

Do not send identical messages indiscriminately.

No messages are sent automatically by this generator.
""")

    write(CAREER / "submission_checklist.md", f"""
# Final submission checklist

## Verified evidence

- [x] Frozen model and holdout fingerprints checked
- [x] Documentation structural verification passed
- [x] {count} recorded automated tests passed
- [x] Twelve-slide presentation generated
- [x] Final notebook execution checked

## Manual release checks

- [x] User confirmed visual review of PDF, slides and screenshots.
- [ ] Confirm the raw dataset redistribution rights.
- [ ] Exclude unauthorized raw data and customer-level screenshots.
- [ ] Check project Git status and ignore patterns.
- [ ] Ensure the virtual environment, caches and secrets are excluded.
- [ ] Choose the authorized repository visibility and submission branch.
- [ ] Verify the final commit and remote revision after submission.

Do not treat project completion as proof of publication or deployment.

Public GitHub submission requires a separate rights and scope review.
""")

    write(REPORTS / "weekly_report.md", f"""
# Week 12 capstone report

## What I learned

I completed the end-to-end data science workflow, including data
validation, EDA, feature engineering, leakage-aware model comparison,
threshold optimization, model persistence, internal holdout evaluation,
explainability, local deployment and integration testing.

## Work completed

Developed {TITLE} using Python, scikit-learn, FastAPI and Streamlit.

Documented the business problem, technical architecture, evaluation,
limitations and illustrative business recommendations.

## Key results

Average Precision {ap}; F1 {f1}; accuracy {accuracy} on the internal
holdout.

The release test suite recorded {count} passing tests.

## Challenges and improvements

Investigated class imbalance, TotalCharges inconsistency, strong tenure
association and data provenance.

Preserved the frozen holdout and documented that real-world
generalization and financial impact remain unverified.
""")


def update_tracker(completed: set[str]) -> None:
    """Record user-confirmed activities without claiming actions performed."""
    phase7 = 100 * len(completed) / len(TASKS)

    overall = (6 + phase7 / 100) / 7 * 100

    rows = "\n".join(
        f"| {label} | {'100%' if key in completed else '0%'} |"
        for key, label in TASKS.items()
    )

    write(REPORTS / "project_tracker.md", f"""
# Capstone progress tracker

| Phase | Completion |
|---|---:|
| 1. Project setup | 100% |
| 2. Data collection | 100% |
| 3. Exploratory analysis | 100% |
| 4. Model development | 100% |
| 5. Deployment preparation | 100% |
| 6. Documentation | 100% |
| 7. Career preparation | {phase7:.0f}% |

## Career activities

| Task | Completion |
|---|---:|
{rows}

Overall completion: **{overall:.1f}%**.

Phase 7 percentages reflect user-confirmed activities.

GitHub publication and public deployment are tracked separately.
""")

    print(
        f"Phase 7 completion: {phase7:.0f}%"
    )

    print(
        f"Overall completion: {overall:.1f}%"
    )


def main() -> None:
    """Gate career preparation on completed documentation and user review."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--docs-reviewed",
        action="store_true",
    )

    parser.add_argument(
        "--completed",
        nargs="*",
        choices=tuple(TASKS),
        default=[],
    )

    args = parser.parse_args()

    if not args.docs_reviewed:
        parser.error(
            "Inspect the PDF, presentation and screenshots first."
        )

    verify()

    e = evidence()

    generate(e)

    update_tracker(
        set(args.completed)
    )

    print(
        "[PASS] Career preparation materials generated."
    )


if __name__ == "__main__":
    main()