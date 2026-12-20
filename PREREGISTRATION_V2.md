# Version 2 pre-registration

Fill in the blanks, commit this file with the code, tag the commit, and push it **before**
downloading any data after 2024-12-31. GitHub's timestamp on the tag is the evidence that
these decisions came first.

```bash
git add -A && git commit -m "v2 pre-registration"
git tag -a v2-preregistered -m "Decisions fixed before 2025 data"
git push && git push --tags
```

## Why there is a version 2

Version 1 (commit `f2a3715`) tested each strategy against zero but never tested the research
question, LightGBM against momentum, directly. Its 2024 test was evaluated more than once.
The changes below were chosen after reviewing version 1's 2015–2024 results, so 2015–2024
cannot test them. **2025 is the only clean test of version 2.**

## Schedule

| Period | Dates | Use |
|---|---|---|
| Tuning | 2015-01-01 to 2021-12-31, folds 2018–2021 | Choose settings |
| Validation | 2022-01-01 to 2023-12-31 | Descriptive. Already seen in version 1 |
| 2024 | 2024-01-02 to 2024-12-31 | Training data only. Not evaluated |
| **Held-out test** | 2025-01-02 to 2025-12-31 | **Evaluated once** |

## Primary hypothesis

**H_6.** Mean daily difference between LightGBM long-short net return and momentum long-short
net return equals zero. Two-sided Newey–West test, 5 lags, level 5%. Decision rule fixed now:
reject if p < 0.05. Report the result whatever it is.

Secondary (descriptive, BH and BY within the family): H_1 to H_5 as in version 1, except H_5
now compares LightGBM long-only with the **equal-weighted** universe.

## Settings (`--profile v2`)

| Setting | Version 1 | Version 2 |
|---|---|---|
| Quantile ties | by permno | split equally |
| Signals near a period end | kept | dropped if the holding runs past the end |
| Early stopping | on the scored fold | on the last 252 training days, purged |
| Entry on a delisting day | allowed | skipped |
| H_5 benchmark | cap-weighted | equal-weighted |
| Factor attribution | none | Fama–French 3 + momentum, descriptive |
| Everything else | unchanged | unchanged |

## Procedure

1. Download into a **new** folder so version 1's data stay untouched:
   `python main.py --profile v2 --wrds --wrds-cache-dir data/raw_v2 --output reports/v2_dev_val`
   (this runs tuning and validation; 2025 stays locked).
2. Run the held-out year **once**:
   `python main.py --profile v2 --data data/raw_v2 --output reports/v2_test_2025 --run-final-test`
3. Commit everything in `reports/v2_test_2025/`, including `checkpoint/` and `metrics_summary.json`.
4. Any later run on 2025 is post-hoc and must be labelled so.

## Fill in before committing

- Date of this commit: 12/20/2026
- Have you looked at any 2025 returns of these stocks, or of momentum, in any form? No
- Anything you would change after seeing 2025 will go in a version 3, not here. Initials: IS
