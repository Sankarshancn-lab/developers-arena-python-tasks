# AQRI | Business recommendations

**Decision:** Pilot a complaint-based investigation queue alongside existing quality engineering processes, rather than replacing them with a recall prediction system.

| Action | Evidence | Owner | Priority |
|---|---|---|---|
| Monitor emerging complaint clusters | 341 of 5,122 signal observations associated with a recall within 180 days (6.66%) | Quality analytics | High |
| Preserve independent safety review | Safety-first ranking covered 18 campaigns in 2024 versus 12 for volume ranking; association rates 8.33% versus 7.50% | Product safety | Critical |
| Retain volume ranking as benchmark | Overall volume ranking achieved 8.08% versus 6.92% for numerical priority ranking | Quality engineering | High |
| Use alert selection for broader coverage | 191 versus 156 campaigns at equal workload overall; 2024 association rate nevertheless fell to 4.78% versus 5.66% | Quality analytics | High |
| Consolidate repeat alerts into case reviews | 10,900 alert observations formed 6,591 consecutive-month episodes | Quality operations | High |
| Review component mappings with engineers | Harmonized family matches improve coverage but do not establish identical defects | Data governance | Medium |
| Validate prospectively | Historical association is not confirmed defect prediction or operational benefit | Quality leadership | Critical |

Do not suppress individual severe reports merely because no group alert was generated. Use the heuristic score to explain prioritization, not as a recall probability. NLP is supplementary: the revised dictionary achieved 50% recall on a reused 30-document development pilot, not an independent test.

Evidence: `reports/baseline_comparison_metrics.csv`, `signal_validation_summary.csv`, `recall_episode_validation_summary.csv`, `matching_feasibility_summary.csv`, and `evaluation_v110/symptom_evaluation_metrics.csv` (all under reports).
