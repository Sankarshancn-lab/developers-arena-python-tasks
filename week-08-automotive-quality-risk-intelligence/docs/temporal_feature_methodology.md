# Temporal Feature Engineering

## Historical windows

Rolling means use the preceding 3, 6 and 12 months.

The 12-month population standard deviation measures
historical complaint-count variability.

Historical windows exclude the current month and
all subsequent observations.

Incomplete historical windows remain missing.

## Recent activity

Recent activity includes the current completed month
and the previous two months.

The preceding comparison window contains the three
months before that recent window.

Growth ratio:

    (recent 3-month count + 1)
    / (preceding 3-month count + 1)

The added constant prevents division by zero.

## Stabilized anomaly score

    (current count - prior 12-month mean)
    / max(prior standard deviation,
          square root of prior mean,
          1)

The denominator floor reduces exaggerated scores
from zero or very small historical variance.

This is a descriptive anomaly index, not a calibrated
normal-distribution statistic or statistical p-value.

## Monitoring categories

Established history requires:

- At least 12 prior observation months.
- At least 6 complaints in the previous 12 months.
- At least 3 active complaint months in that window.

Emerging low-history status applies to groups not
meeting the established-history criteria when:

- The current and preceding two months contain at
  least 5 complaints in total.
- The current month contains at least 3 complaints.

These thresholds are preliminary analyst-defined
monitoring heuristics, not validated alert thresholds.

## Temporal leakage controls

No future complaint observations are used.

No recall outcomes, NLP symptoms or full-period group
summary statistics enter feature construction.

Randomly sampled historical windows are independently
recalculated.

Prefix invariance verifies that removing future rows
does not change earlier feature values.

## Limitations

Complaint reporting histories are sparse and lack
vehicle exposure denominators.

The anomaly score does not establish a defect.

Severity is based on reported outcomes.

Historical source revisions cannot be fully eliminated.

Monitoring eligibility and risk scores are different:
eligibility determines which groups receive further
assessment, not which groups are confirmed hazardous.
