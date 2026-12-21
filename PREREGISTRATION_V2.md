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

## Addendum 1 — CRSP data format (2026-12-20, before any 2025 data was downloaded)

**Why.** CRSP stopped updating its legacy SIZ tables (`crsp.dsf`, `dsedelist`, `dsi`,
`stocknames`) after the December 2024 release. The download in step 1 of the procedure
therefore stopped at 2024-12-31, and 2025 exists only in the CIZ tables (Flat File Format 2.0).

**What changes.** Only the data source. Version 2 reads every year, 2014–2025, from the CIZ
tables (`crsp.dsf_v2`, `stksecurityinfohist`, `stkdelists`, `inddlyseriesdata` series
1000200/1000201), saved in the same file layout (`src/data/ciz_fetcher.py`,
`--profile v2` sets `crsp_format='ciz'`). Every methodology setting above is unchanged.
Version 1 keeps the SIZ tables.

**Check against SIZ on 2014–2024** (data capped at 2024-12-31; no 2025 data downloaded):

| Item | Result |
|---|---|
| Daily rows | 10,853,135 in both; 3,791 SIZ-only, 7,264 CIZ-only (< 0.07%) |
| Daily returns | Identical on 97.2% of 10.76M rows; the rest differ by at most 1e-6 (rounding in the 6th decimal), except one row by 0.0015 |
| Prices, volume, shares | Differ on 0.02%, 0%, 0.1% of rows |
| Market index (vw / ew) | Max daily difference 8e-6 / 3.9e-5 over 2,768 days |
| Universe rule | Same stocks at every mid-year date except at most 5 of ~4,000 |
| Delistings | 5,875 of 5,888 matched; Shumway status identical on all 5,875 |
| Missing delisting returns | Unresolved (non-Shumway) 117 in SIZ, 39 in CIZ: CIZ supplies 78 merger returns |

**New version 2 baseline.** Tuning on the CIZ data chose different settings from tuning on the
SIZ data, because the top grid candidates have nearly equal dev ICs. The CIZ run is the
baseline; the SIZ-tuned settings are **not** used, whichever looks better, because choosing
between them after seeing their validation results would be selection.

| | SIZ (superseded, `reports/v2_dev_val`) | **CIZ (baseline, `reports/v2_dev_val_ciz2024`)** |
|---|---|---|
| LightGBM | depth 2, 3 leaves, lr 0.01, 22 trees, dev IC 0.0091 | depth 4, 14 leaves, lr 0.05, 6 trees, dev IC 0.0105 |
| Ridge alpha | 100 | 10 |
| Validation H_6 | −3.94%/yr, t −0.245, p 0.806 | −6.87%/yr, t −0.485, p 0.628 |

**Procedure, replacing steps 1 and 2.**

1. Download 2014–2025 from CIZ into a new folder and run the held-out year **once**, without
   printing results:
   `python main.py --profile v2 --wrds --wrds-cache-dir data/raw_v2_ciz --output reports/v2_test_2025 --run-final-test --quiet`
2. Before looking at 2025, `v2_gate.py` checks that this run chose the same settings and
   reproduced the baseline's tuning and validation numbers. It prints the 2025 results only
   if they match. If they do not match, the 2025 results are not read, and the difference is
   investigated and reported first.
3. Commit the run's summary files, not files holding CRSP rows (`*.parquet`).

Initials: ____
