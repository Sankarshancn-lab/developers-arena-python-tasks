# Emerging Quality Alert Detection

## Purpose

Generate interpretable vehicle-component investigation
candidates from monthly complaint reporting activity.

## Volume anomaly

Requires established historical support and:

- Stabilized anomaly score of at least 3.
- At least 3 complaints in the current month.
- At least 2 complaints above the historical mean.

## Sustained growth

Requires established historical support and:

- At least 6 complaints in the recent 3-month window.
- Smoothed growth ratio of at least 2.
- An increase of at least 3 complaints compared with
  the preceding 3-month window.
- At least 2 current-month complaints.

## Emerging cluster

Uses the previously established emerging low-history
eligibility criteria.

## Safety concentration

At least 2 complaints with reported severe outcomes
in the current vehicle-component month.

This signal does not require established history.

## Individual safety review

Any current-month severe complaint creates a separate
review flag. A single severe complaint does not
automatically become a cluster alert.

## Combined alert

At least one of the four configured alert signals
must be triggered.

Signals may overlap, so individual signal totals
must not be interpreted as unique alert counts.

Repeated monthly alerts can occur for the same group.
Subsequent evaluation will distinguish alert-months
from distinct alert episodes.

## Timing

Alerts become available on the first day following
the completed observation month.

No recall outcomes or NLP features are used.

## Sensitivity analysis

Nine combinations of anomaly and growth thresholds
are assessed using development-period alert volumes.

The primary thresholds remain fixed. Alert counts
alone cannot establish predictive performance.

## Limitations

Thresholds are analyst-defined and not calibrated
recall probabilities.

Complaint counts lack exposure denominators.

Safety outcomes are consumer-reported.

Missing alerts do not establish vehicle safety.

A complaint can contribute to multiple component
groups.

Historical source revisions may affect the apparent
availability of information.
