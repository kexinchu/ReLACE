# Targeted NGFix Fairness Plan

We no longer run the full `4 x 4 x 3 = 48` NGFix grid as full 5-hour jobs.
The sweep dimensions mostly proxy one hidden variable: maintenance aggressiveness.

Protocol:

1. Run one ReLACE default full 5-hour baseline per dataset.
2. Run 45-60 minute NGFix pilots from `ngfix_targeted_plan.csv`, starting with the six `coarse` rows and `repair_batch_or_budget=medium`.
3. Split matching:
   - same-recall searches the aggressive half first: `10/heavy/medium`, `5/heavy/medium`.
   - same-budget searches the conservative half first: `20/medium/medium`, `20/light/medium`, `40/light/medium`.
4. Run fallback pilots only when needed:
   - recall fallback: `5/unthrottled/medium` or `10/heavy/large`.
   - budget fallback: `40/light/small`.
5. Promote only shortlisted configs to full 5-hour runs.

Stop rule for pilots:

- If after 45-60 minutes a config has recall more than 1 percentage point below the current target, maintenance budget higher than a better candidate, and worse tail latency, mark it dominated.
- Do not promote dominated configs to full runs.

This demonstrates a transparent, reproducible tuning process without claiming global optimality for NGFix.
