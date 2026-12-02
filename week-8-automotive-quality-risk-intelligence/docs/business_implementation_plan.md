# AQRI | Proposed implementation plan

This is an illustrative 12-week pilot, not a deployed system or an approved staffing commitment.

| Phase | Weeks | Owner | Activities | Acceptance gate |
|---|---|---|---|---|
| Preparation | 1–2 | Data governance and quality analytics | Confirm input availability, review taxonomy and privacy, establish existing workflow baseline | Data quality and safety escalation rules approved |
| Shadow monitoring | 3–6 | Quality analytics | Produce monthly queues without altering existing decisions; record workload and overlap with volume baseline | Reproducible queues and reviewed data gaps |
| Controlled investigation | 7–10 | Quality engineering and product safety | Review cases, consolidate repeated alerts, record engineering findings and time spent | Safety escalation remains independent; case outcomes documented |
| Evaluation | 11–12 | Quality leadership | Compare workload, usefulness and timeliness; decide continuation or revision | Documented decision and follow-up evaluation plan |

## Measurement framework

| KPI | Measurement |
|---|---|
| Workload | Unique cases and alert observations reviewed per month |
| Review efficiency | Median analyst minutes per case |
| Usefulness | Reviewed cases warranting further investigation / reviewed cases |
| Safety responsiveness | Time from report availability to safety review |
| Coverage | Distinct subsequently associated campaigns at equal workload |
| Lead time | Days from alert availability to subsequent recall report receipt, among matches |
| Data quality | Missing fields, duplicate keys and mapping coverage |
| Engineering findings | Engineer-confirmed concerns documented by case |

A budget of 20 monthly investigations was used for retrospective comparison only; actual capacity must be agreed. Set prospective targets after measuring the operational baseline. Continue follow-up beyond the pilot to complete 180-day outcomes. No financial savings or avoided defects are established. Restrict access to narratives, retain audit logs and avoid publishing identifiers or personal details. Pause adoption if data quality or safety escalation deteriorates.
