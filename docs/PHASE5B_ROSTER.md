# Phase 5B roster: who runs which subjects, and every rerun

Slot assignments and the rerun log for `docs/PHASE5B_PLAN.md` (sections 11, 14 and D4). This file is not frozen: slots
can change without touching the plan.

Two account columns, kept apart on purpose:
- **Recorded:** the account the notebook wrote into its outputs. Both 5B notebooks require `KAGGLE_ACCOUNT` (no
  default; they stop if it is empty). It is stored in every `run_record.json` (`kaggle_account`) and in the cache
  build's `phase5b_gates.json`. Copy it from those files, not from memory. This is what someone typed, not proof of
  who ran the version.
- **Verified on version page:** filled only after someone opened the Kaggle version page (owner and version number)
  and confirmed it matches. Until then: `not checked`.

## Slots (plan section 11)

| Batch | Assigned account | Account recorded | Account verified on version page | Kaggle version | Subjects | Runs | Status |
|---|---|---|---|---|---|---|---|
| cache build | `sainikshithreddy` | — | not checked | — | — | — | not started |
| pilot | `sainikshithreddy` | — | not checked | — | sub-01 (V2, never analysed) | 1 | not started |
| 1 | `sainikshithreddy` | — | not checked | — | sub-01, sub-02 | 6 | not started |
| 2 | `sainikshithreddy` | — | not checked | — | sub-03, sub-04 | 6 | not started |
| 3 | `rajojisaranya` | — | not checked | — | sub-05, sub-06, sub-07 | 9 | not started |
| 4 | `csrinidhi` | — | not checked | — | sub-08, sub-09, sub-10 | 9 | not started |
| standby | `dilipili`, `sarampallivamshith` | — | not checked | — | none until D4 applies | — | — |

## Rerun log (D4, section 14)

Rules:
- Same-account resume first.
- Standby takes over only after **2 failed attempts** on the assigned account or quota exhaustion. A failed attempt is
  a committed version that ends in an error; a clean time-guard stop is a resume, not a failure.
- Finished subjects (valid `run_record.json` and checkpoint hash for every run) are kept.
- Within an unfinished subject, the standby keeps a finished run only if the original version's output is attached and
  its `run_record.json` and `best.pt` SHA-256 verify. Otherwise the notebook moves the whole subject aside and reruns
  it, at the exact `phase5b-go` commit.

One row per attempt after the first.

| Date (UTC) | Batch | Account recorded | Account verified on version page | Kaggle version | Subjects rerun | Subjects / runs kept | Reason | Commit | Outcome |
|---|---|---|---|---|---|---|---|---|---|
| (none yet) | | | | | | | | | |
