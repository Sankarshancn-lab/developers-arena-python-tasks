# Automotive Symptom Annotation Guidelines

## 1. Project Information

Project:

Automotive Quality Risk Intelligence -

Early Detection of Vehicle Defect Trends

and Recall Risk Prioritization.

Annotation protocol version: 1.1.0

Symptom dictionary version: 1.0.2

Baseline extraction engine version: 1.0.0

Data source: NHTSA vehicle complaints.

Annotation unit: Individual complaint.

Annotation type: Multilabel classification.

Number of symptom categories: 20.

## 2. Objective

Identify automotive symptoms described in

vehicle complaint narratives and classify

their linguistic context.

Manual annotations provide a reference

standard for evaluating symptom extraction.

Annotations represent reported experiences,

not independently verified mechanical defects.

## 3. General Annotation Principles

1\. Read the entire complaint narrative.

2\. Evaluate all 20 symptom categories.

3\. Use semantic meaning rather than exact

&#x20;  keyword matching.

4\. Annotate only symptoms supported by

&#x20;  the narrative.

5\. Do not infer mechanical causes without

&#x20;  sufficient textual evidence.

6\. Do not inspect extraction predictions

&#x20;  before completing annotation.

7\. Do not use recall outcomes or structured

&#x20;  severity indicators to determine labels.

8\. Retain all randomly selected complaints,

&#x20;  including short and duplicate narratives.

9\. Annotate symptoms associated with the

&#x20;  subject vehicle.

10\. Do not treat warning indicators alone

&#x20;   as proof that a symptom occurred.

## 4. Annotation Labels

A - AFFIRMED

The narrative reports that the symptom

occurred or is occurring.

N - NEGATED

The narrative explicitly states that the

symptom did not occur or was ruled out.

U - UNCERTAIN

The symptom is suspected, but its occurrence

is not established within the narrative.

H - HYPOTHETICAL

The symptom is described as conditional,

anticipated or a possible future event.

M - AMBIGUOUS

The narrative contains a symptom-related

expression whose meaning cannot be

determined reliably.

X - NOT\_MENTIONED

The symptom is not supported by the

narrative.

R - REVIEW\_REQUIRED

The annotator requires additional review

before assigning a reliable classification.

Blank - NOT\_ANNOTATED

The annotation decision has not been made.

Blank must never be interpreted as X.

## 5. Symptom Category Definitions

### SYM001 - Engine stalling

Unexpected stopping, shutdown or loss

of engine operation while running.

Include:

- Engine stalled.

- Engine died while driving.

- Engine unexpectedly shut off.

- Engine cut out.

Exclude:

- Intentional engine shutdown.

- Normal automatic start-stop operation.

- Starting failure without a reported stall.

### SYM002 - Loss of propulsion power

Reported loss or reduction of propulsion

capability.

Include:

- Engine lost power.

- Reduced engine power.

- Loss of propulsion.

- Inability to accelerate.

Exclude:

- Power steering assistance loss.

- Explicit electrical accessory power loss.

- Battery failure without propulsion loss.

Use M for generic power-loss statements

that cannot be assigned confidently to

propulsion or electrical systems.

### SYM003 - Engine overheating

Reported excessive engine temperature

or abnormal engine overheating.

Include:

- Engine overheated.

- Engine temperature was too high.

Exclude:

- Normal engine operating temperature.

- Cabin overheating.

- Battery overheating alone.

- Temperature warnings without sufficient

&#x20; evidence of engine overheating.

### SYM004 - Excessive oil consumption

Reported abnormal engine oil consumption.

Include:

- Excessive oil consumption.

- High oil consumption.

- Burning too much oil.

- Repeated abnormal oil depletion.

Exclude:

- Routine oil replacement.

- Normal oil changes.

- External oil leakage alone.

### SYM005 - Engine knocking

Reported knocking sounds originating

from the engine.

Include:

- Engine knocking.

- Knocking noise from the engine.

- Engine making knocking sounds.

Exclude:

- Door knocking.

- Transmission grinding.

- Unrelated suspension noises.

- Unspecified vehicle noises.

### SYM006 - Braking malfunction

Reported abnormal braking operation

or impaired braking capability.

Include:

- Brake failure.

- Brakes failed.

- Loss of braking.

- Brakes did not work.

- Brake pedal went to the floor.

- Abnormally hard brake pedal.

- Substantially reduced braking response.

Exclude:

- Routine brake maintenance.

- Brake noise alone.

- Normal braking.

- Unexpected braking without evidence

&#x20; of another braking malfunction.

Unexpected braking is evaluated separately

under SYM007.

Both categories may be assigned when

independent evidence supports both.

### SYM007 - Unexpected braking

Reported unintended or unexpected braking

without an intended driver braking command.

Include:

- Phantom braking.

- Unintended braking.

- Unexpected braking.

- Braking for no apparent reason.

- Unexpected automatic brake application.

Exclude:

- Intentional braking.

- Normal braking.

- Appropriate automatic emergency braking

&#x20; in response to an established hazard.

### SYM008 - Steering difficulty

Reported abnormal difficulty controlling

or turning the steering system.

Include:

- Steering wheel locked.

- Steering became difficult.

- Difficult to steer.

- Unable to steer.

- Steering wheel was hard to turn.

Exclude:

- Normal parked steering lock.

- Steering noise alone.

- Routine steering adjustment.

Do not automatically infer power steering

failure from steering difficulty.

### SYM009 - Steering assist loss

Reported loss, reduction or malfunction

of steering assistance.

Include:

- Loss of power steering.

- Power steering failed.

- Loss of steering assist.

- Steering assist failure.

Exclude:

- Propulsion power loss.

- Steering difficulty without evidence

&#x20; of assistance loss.

- Steering noise alone.

SYM008 and SYM009 may both be assigned

when both symptoms are supported.

### SYM010 - Transmission slipping

Reported slipping of the transmission

or engaged gears.

Include:

- Transmission slipping.

- Transmission slips.

- Reported gear slippage.

Exclude:

- General transmission malfunction

&#x20; without evidence of slipping.

- Normal gear changes.

- Shifting difficulty alone.

### SYM011 - Gear shifting malfunction

Reported abnormal difficulty or inability

to shift or engage vehicle gears.

Include:

- Unable to shift.

- Difficulty shifting.

- Transmission would not shift.

- Gear shifting failure.

- Stuck in gear.

- Failure to engage a requested gear.

Exclude:

- Normal gear changes.

- Routine transmission maintenance.

- Transmission slipping alone.

### SYM012 - Starting failure

Reported inability to start the vehicle

or engine.

Include:

- Vehicle would not start.

- Engine failed to start.

- Unable to start the vehicle.

- No-start condition.

Exclude:

- Normal successful starting.

- Intentional engine shutdown.

- Engine stall without a subsequent

&#x20; starting problem.

### SYM013 - Battery malfunction

Reported abnormal battery operation,

charging or charge retention.

Include:

- Battery failure.

- Dead battery.

- Battery became discharged abnormally.

- Battery would not charge.

- Battery would not hold a charge.

Exclude:

- Routine battery replacement.

- Normal battery charging.

- Battery warning indicators alone.

- Alternator failure without evidence

&#x20; of battery malfunction.

### SYM014 - Smoke

Reported abnormal smoke originating

from the subject vehicle or its components.

Include:

- Smoke from the engine.

- Smoke from the dashboard.

- Smoke from the hood.

- Vehicle smoking.

- Smoke from another vehicle component.

Exclude:

- Cigarette smoke.

- Smoke from unrelated external sources.

- Normal exhaust vapor.

- Steam clearly identified as steam

&#x20; rather than smoke.

Use M when the source or nature of

the reported smoke cannot be determined.

### SYM015 - Burning odour

Reported abnormal burning smell

associated with the vehicle.

Include:

- Burning smell.

- Burning odor.

- Burning odour.

- Smell of something burning.

Exclude:

- Unrelated environmental odors.

- Fuel smell without a burning smell.

- Normal operating odors without

&#x20; evidence of abnormal conditions.

### SYM016 - Fuel leakage

Reported leakage of vehicle fuel.

Include:

- Fuel leak.

- Gasoline leak.

- Fuel leaking.

- Leakage of gasoline.

Exclude:

- Engine oil leakage.

- Coolant leakage.

- Water leakage.

- Fuel smell alone without sufficient

&#x20; evidence of leakage.

Use U when fuel leakage is suspected

but not established.

### SYM017 - Air bag non-deployment

Reported failure of an airbag to deploy

when deployment was expected or when

the narrative explicitly alleges a

deployment failure.

Include:

- Airbags failed to deploy.

- Reported airbag non-deployment.

- Airbags did not deploy during a

&#x20; reported event where the complainant

&#x20; expected deployment.

Exclude:

- Normal airbag deployment.

- Airbag warning lights alone.

- Normal non-deployment when deployment

&#x20; was not expected.

Use M when the narrative mentions

non-deployment but does not establish

whether it was reported as a malfunction.

Do not independently infer whether

engineering deployment thresholds

were satisfied.

### SYM018 - Unintended acceleration

Reported vehicle acceleration without

the intended acceleration command.

Include:

- Unintended acceleration.

- Uncommanded acceleration.

- Vehicle accelerated on its own.

- Acceleration without pressing the

&#x20; accelerator.

Exclude:

- Intentional acceleration.

- Normal acceleration.

- Inability to accelerate.

- Propulsion power loss.

### SYM019 - Windshield cracking

Reported cracking or fracture of

the vehicle windshield.

Include:

- Windshield cracked.

- Crack in the windshield.

- Cracked windshield.

- Windshield developed a crack.

Exclude:

- Windshield cleaning.

- Ordinary scratches without cracking.

- Damage to unrelated vehicle windows.

Do not infer a manufacturing defect

from the presence of a crack.

### SYM020 - Camera malfunction

Reported malfunction of the rear-facing,

rearview or backup camera.

Include:

- Rear camera failure.

- Backup camera malfunction.

- Rearview camera stopped working.

- Backup camera did not work.

- Abnormal rear camera operation.

Exclude:

- Front camera malfunction.

- Unrelated driver assistance cameras.

- Normal camera operation.

- Unrelated infotainment problems.

Use M when a camera malfunction is

reported but the camera type is unclear.

The scope of this category is restricted

to rear-facing camera systems.

## 6. Intrinsic Negative Expressions

Some symptoms are naturally described

using negative expressions.

Examples:

"The vehicle would not start."

SYM012 = A

"The brakes did not work."

SYM006 = A

"The transmission would not shift."

SYM011 = A

"The battery would not charge."

SYM013 = A

"The engine did not stall."

SYM001 = N

Interpret the meaning of the symptom,

not merely the presence of words

such as no, not or never.

## 7. Context Classification Examples

"The engine stalled while driving."

SYM001 = A

"There was no engine knocking."

SYM005 = N

"The mechanic suspects engine knocking."

SYM005 = U

"I am worried that the engine might stall."

SYM001 = H

"The vehicle lost power."

SYM002 = M

"The engine lost power."

SYM002 = A

"I lost power steering."

SYM009 = A

SYM002 = X

"The vehicle lost power to the radio."

SYM002 = X

"The steering wheel became hard to turn."

SYM008 = A

SYM009 = X unless assistance loss

is independently supported.

## 8. Multiple Symptoms

A complaint can contain multiple

symptom categories.

Example:

"The engine stalled and smoke appeared."

SYM001 = A

SYM014 = A

All unsupported categories are X.

Do not infer additional symptoms

from mechanical relationships alone.

## 9. Repeated Symptoms

Repeated mentions of the same symptom

within a complaint do not increase

the number of complaint-level labels.

## 10. Mixed Contexts

A symptom can appear in multiple

contexts within one complaint.

Use semicolon-separated labels in

the following canonical order:

A;N;U;H;M

Example:

"The engine never stalled before,

but today the engine stalled."

SYM001 = A;N

Example:

"The mechanic suspects engine knocking,

and I later heard the engine knocking."

SYM005 = A;U

Do not combine X or R with other labels.

If an unresolved classification requires

review, use R and explain the issue

in annotation\_notes.

## 11. Historical Symptoms

Previously experienced symptoms may

be AFFIRMED if explicitly reported

for the subject vehicle.

A repaired symptom remains a

historically reported symptom.

Do not interpret historical symptoms

as proof of an active defect.

Symptoms attributed exclusively to

other vehicles must not be assigned

to the subject vehicle.

## 12. Ambiguous and Difficult Cases

Use M when the narrative itself

contains insufficient information.

Use R when the annotator needs

additional review.

Do not force uncertain symptoms

into the AFFIRMED category.

Do not use extraction predictions

to resolve manual annotation decisions.

## 13. Annotation Completion

For every complaint:

- Review the complete narrative.

- Evaluate all 20 symptom categories.

- Populate all symptom labels.

- Record an anonymized annotator ID.

- Add notes when necessary.

- Set review\_required to YES when

&#x20; unresolved R labels remain.

- Otherwise set review\_required to NO.

- Set annotation\_status to COMPLETED

&#x20; only when every category is labeled

&#x20; and no unresolved R labels remain.

## 14. Primary Evaluation

The primary evaluation compares

manually annotated affirmed symptoms

with engine-predicted affirmed symptoms.

Any mixed-context label containing A

is positive for primary evaluation.

Other resolved labels are non-positive

for the affirmed symptom task.

A non-positive label does not necessarily

mean the symptom was absent in reality.

Report:

- True positives.

- False positives.

- False negatives.

- Precision.

- Recall.

- F1-score.

- Micro-averaged F1-score.

- Macro-averaged F1-score.

- Exact match ratio.

- Per-category evaluation support.

Undefined metrics must be reported

transparently.

## 15. Secondary Evaluation

Secondary evaluation examines:

- Candidate symptom detection.

- Context classification.

- Mixed-context preservation.

- Ambiguous symptom handling.

- False-positive error categories.

- False-negative error categories.

Manual annotations must remain

independent of engine predictions.

## 16. Temporal Separation

Development:

2020-2022, 100 complaints.

Validation:

2023, 100 complaints.

Holdout:

2024, 200 complaints.

Development annotations support

error analysis and rule refinement.

Validation annotations support

method selection and refinement.

Freeze the extraction rules before

final holdout evaluation.

Holdout annotations must not be used

for further rule refinement.

## 17. Privacy

- Keep annotation narratives local.

- Do not publish annotation datasets.

- Do not include personal information

&#x20; in annotation notes.

- Do not commit raw or masked complaint

&#x20; narratives to GitHub.

- Publish aggregate evaluation results.

## 18. Limitations

- Manual labels are not verified

&#x20; mechanical diagnoses.

- Single-annotator bias may remain.

- Rare symptoms may have limited support.

- Complaint narratives may be incomplete.

- Masking does not guarantee anonymity.

- Duplicate narratives may reduce

&#x20; statistical independence.

- Historical records may contain

&#x20; retrospective revisions.

- The holdout period was previously

&#x20; examined at the aggregate EDA level.

- Sample sizes are practical choices

&#x20; rather than power-based estimates.

## 19. Revision History

Version 1.0.0:

Initial annotation protocol.

Version 1.1.0:

Reviewed all 85 dictionary patterns.

Aligned symptom category names with

the verified dictionary.

Clarified the scope of braking

malfunction, unexpected braking,

steering difficulty, gear shifting

malfunction and battery malfunction.

Restricted camera malfunction to

rear-facing camera systems.

Clarified electrical power loss,

airbag non-deployment, historical

symptoms and mixed-context labeling.

No extraction rules were modified.
