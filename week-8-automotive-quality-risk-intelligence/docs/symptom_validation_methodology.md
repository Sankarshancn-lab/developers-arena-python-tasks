# Symptom Extraction Validation Methodology

## 1. Objective

Conduct a preliminary evaluation of the rule-based automotive
symptom extraction pipeline against reviewed complaint annotations.

## 2. Evaluation Scope

The original sampling plan included 100 development,
100 validation and 200 holdout complaints.

Due to annotation effort and the broader business analysis
objectives, the current evaluation was reduced to a pilot
of 30 development complaints.

The first 30 records from the previously randomly ordered
development sample were selected.

The remaining 70 development records remain pending.

No independent validation or holdout accuracy is claimed.

## 3. Annotation Procedure

Each complaint was reviewed against 20 predefined automotive
symptom categories using annotation protocol version 1.1.0.

Annotation suggestions were generated with AI assistance
and reviewed through the local annotation application.

The resulting labels are preliminary reference annotations,
not independently established ground truth.

## 4. Annotation Labels

- A: Affirmed
- N: Negated
- U: Uncertain
- H: Hypothetical
- M: Ambiguous
- X: Not supported
- R: Review required

Multiple context labels may be assigned when supported
by the same complaint.

The primary binary evaluation treats any label containing
A as positive. Other completed labels are nonpositive.

Nonpositive labels do not prove that a symptom was absent
from the actual vehicle.

## 5. Evaluation Metrics

The evaluation will report:

- True positives, false positives and false negatives
- True negatives
- Precision, recall and F1-score
- Micro-averaged metrics
- Macro-averaged metrics across supported categories
- Per-category support
- Context classification performance
- Error analysis
- All-nonpositive baseline accuracy

Undefined metrics will be explicitly identified.

## 6. Reproducibility

The pilot annotations, sample manifest, source data,
symptom dictionary, extraction algorithm and annotation
guidelines are recorded using SHA-256 fingerprints.

The extraction algorithm must not be modified before
the initial pilot evaluation.

Any subsequent modifications must be reported separately
from the frozen baseline.

## 7. Limitations

- Small sample size.
- Development-only evaluation.
- AI-assisted annotation.
- No independent second annotator.
- No inter-annotator agreement measurement.
- Limited positive examples.
- Severe class imbalance.
- Some symptom categories have no positive examples.
- No independent holdout performance estimate.
- Reported symptoms are not confirmed mechanical defects.

## 8. Privacy

Complaint-level narratives and frozen annotations remain
in the local ignored data directory.

Only aggregate evaluation results should be published
in the project repository.
