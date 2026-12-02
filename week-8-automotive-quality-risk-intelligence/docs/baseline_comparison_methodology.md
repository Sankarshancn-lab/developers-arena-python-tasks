# Complaint-Volume Baseline Comparison

## Objective

Evaluate whether the proposed alert and ranking
system provides better retrospective recall
association than simple complaint-volume rules.

## Experiment 1

All active vehicle-component group-months
form a common candidate population.

The proposed system and both volume baselines
receive the same monthly alert budget.

The recent-volume baseline uses current-month
volume when a full three-month history is unavailable.

## Experiment 2

All methods rank the same existing quality alerts.

Each method selects up to 20 alerts per month.

Methods:
- Numerical priority score.
- Safety-first ranking.
- Current complaint volume.

## Outcome

Matching make, model, model year and component family.

Recall receipt must occur strictly after the alert
availability date and within 180 days.

## Metrics

Association rate, associated observations,
unique matched campaigns, earliest lead time
and relative lift against current-volume selection.

## Limitations

Recall matching is a proxy outcome.

Association rates are not confirmed defect accuracy.

Equal-budget comparisons are retrospective.

The first experiment uses the proposed system's
monthly workload as the shared comparison budget.

The second experiment evaluates ranking only
within the proposed alert candidate population.

Repeated observations may be dependent.

A maximum of 20 monthly investigations is an
illustrative business capacity assumption.

The safety-first method has a broader review
objective than recall association alone.

No model is recalibrated using recall outcomes.
