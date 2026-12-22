# Phase 5B roster: who runs which subjects, and every rerun

Slot assignments and the rerun log for `docs/PHASE5B_PLAN.md` (sections 11 and D4). This file is not frozen: slots can
change without touching the plan. Run records do not store the Kaggle account, so accounts are **stated, not recorded**
unless a notebook logs one.

## Slots (plan section 11)

| Batch | Kaggle account | Subjects | Runs | Status |
|---|---|---|---|---|
| cache build | `sainikshithreddy` | — | — | not started |
| pilot | `sainikshithreddy` | sub-01 (V2, never analysed) | 1 | not started |
| 1 | `sainikshithreddy` | sub-01, sub-02 | 6 | not started |
| 2 | `sainikshithreddy` | sub-03, sub-04 | 6 | not started |
| 3 | `rajojisaranya` | sub-05, sub-06, sub-07 | 9 | not started |
| 4 | `csrinidhi` | sub-08, sub-09, sub-10 | 9 | not started |
| standby | `dilipili`, `sarampallivamshith` | none until D4 applies | — | — |

## Rerun log (D4)

Rule: same-account resume first. Standby takes over only after 2 failed attempts on the assigned account or quota
exhaustion. Finished subjects (valid `run_record.json` and checkpoint hash for every run) are kept; only unfinished
subjects are rerun, at the exact `phase5b-go` commit. One row per attempt after the first.

| Date (UTC) | Batch | Account | Kaggle version | Subjects rerun | Subjects kept | Reason | Commit | Outcome |
|---|---|---|---|---|---|---|---|---|
| (none yet) | | | | | | | | |
