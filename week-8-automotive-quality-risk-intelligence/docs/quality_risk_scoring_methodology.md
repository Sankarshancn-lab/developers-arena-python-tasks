# Quality Investigation Priority Scoring

## Purpose

Prioritize automotive vehicle-component investigation
candidates using transparent fixed-weight heuristics.

The score is not a probability of recall, confirmed
mechanical defect or validated safety rating.

## Primary weights

- Current complaint volume: 20 points.
- Recent complaint volume: 15 points.
- Anomaly intensity: 20 points.
- Complaint growth: 15 points.
- Reported severity: 25 points.
- Multiple alert signals: 5 points.

## Fixed normalization anchors

Current complaint volume reaches its maximum index at
15 complaints.

Recent three-month complaint volume reaches its maximum
index at 30 complaints.

Positive stabilized anomaly scores reach the maximum
index at 6.

Growth ratios of 1 or below contribute zero growth
points. A ratio of 4 reaches the maximum index.

Severity uses the greater of current severe complaint
count divided by 3 and recent severe count divided
by 6, capped at 1.

Multiple-signal evidence uses the number of signals
minus one, divided by three.

All indices are bounded between zero and one.

These anchors are analyst-defined, not empirically
calibrated thresholds.

## Missing evidence

Unavailable dimensions contribute no evidence points.

The available score weight is reported separately.

A missing-evidence upper-bound score is also recorded
to identify potentially unstable priority assignments.

This upper bound is not a statistical confidence interval.

## Priority classification

- P1: score at least 80.
- P2: score at least 60 but below 80.
- P3: score at least 40 but below 60.
- P4: score below 40.

## Safety review

Reported safety outcomes are preserved independently
of numerical priority classification.

Monthly investigation ranking places safety-review
candidates first, followed by reported fatalities,
reported injuries and the numerical score.

The candidate score table covers cluster alerts only.
Individual safety reviews outside cluster alerts remain
available in the full alert panel.

## Sensitivity analysis

Primary, safety-focused and trend-focused weights are
compared using development-period alerts only.

Rank correlation and priority-category changes describe
sensitivity to subjective weighting assumptions.

They do not measure recall prediction accuracy.

## Temporal safeguards

All scores use information from the current completed
month and preceding observations.

No recall outcome labels or future complaint counts
enter score construction.

No full-period normalization statistics are used.

Ranks are calculated within individual alert dates.

NLP features are excluded from the primary score.

## Limitations

Complaint volume and anomaly dimensions are correlated.

The weighting system has not been calibrated to actual
engineering costs or confirmed defects.

Low-history groups may receive fewer evidence points.

Reported severity is affected by reporting selection
and source revisions.

There are no exposure-adjusted vehicle failure rates.

The score supports investigation decisions and must
not replace individual safety assessment.
