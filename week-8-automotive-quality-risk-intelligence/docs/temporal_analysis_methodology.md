# Temporal Analysis Methodology

## Objective

Identify emerging patterns in vehicle-component complaint
reporting activity using historical monthly observations.

## Study period

January 2020 through December 2024.

## Analytical unit

A vehicle-component group is defined by normalized vehicle
make, model, model year and harmonized component family.

Each complaint is counted once within a group. A complaint
may belong to multiple component families, so counts summed
across groups are complaint-group relationships rather than
unique complaints.

## Availability timing

Monthly aggregation uses the availability date constructed
during data cleaning as the later of complaint receipt and
record addition dates.

A completed monthly signal becomes eligible for evaluation
on the first calendar day of the following month.

For conservative recall comparisons, an alert must precede
the recall report receipt date.

Availability dates are historical proxies. The available
dataset does not reconstruct every historical source revision.

## Eligibility

The primary panel requires a matchable component family,
non-placeholder vehicle make and model, and valid model year.

Groups are not selected based on future recall occurrence.

## Dynamic observation panel

Each group begins in its first observed complaint month and
continues through December 2024. Months without observed
complaints are explicitly represented by zero counts.

Months preceding the first observed complaint are excluded.

Zero counts indicate no observed complaint reports in the
source, not absence of mechanical problems.

## Severity

Severe complaints report at least one crash, fire, injury
or fatality according to the cleaned source indicators.

Severity shares use complaints with known severity values.
A zero denominator produces a missing percentage.

## Temporal partitions

- Development: 2020–2022.
- Validation: 2023.
- Temporal holdout: 2024.

These are calendar partitions, not evidence of independent
blind testing. Aggregate historical patterns have already
been inspected during exploratory analysis.

## Subsequent risk modeling requirements

Rolling baselines must use prior months only.

Group eligibility for an alert must depend only on information
available by the alert date.

Full-period group summaries must not be used to select or
score historical alerts.

Recall outcomes, future complaint counts and NLP symptom
features must not enter the primary risk score.

## Limitations

Complaint counts are reporting activity, not exposure-adjusted
vehicle failure rates.

Complaint histories are left-truncated at January 2020.

Historical source revisions and changes in reporting behavior
may influence observed trends.

The panel cannot determine when a vehicle was introduced,
sold, retired or no longer exposed to use.
