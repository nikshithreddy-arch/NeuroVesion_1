# Phase 5A roster: who runs which subjects

**Status: DRAFT.** Names and Kaggle accounts are still to be filled in.

This file is separate from the frozen plan (`docs/PHASE5_PLAN.md`, section 11), so a slot can change hands without
touching the plan or its tags. It changes only *who* runs a subject. The subjects, configurations, seed and code stay as
frozen, and all 10 subjects are run.

## Slots

| Slot | Person | Kaggle account | Work | Runs | GPU time (estimate) | Status |
|---|---|---|---|---|---|---|
| P5 | (name to fill in) | (to fill in) | cache build, then pilot (sub-01 / B1) | not analysed | 0.5 h + 1.1 h | not started |
| P5 | (name to fill in) | (to fill in) | sub-01, sub-02, sub-03, sub-04 | 8 (V1, V2 each) | 7.6 h | not started |
| Teammate A | (name to fill in) | (to fill in) | sub-05, sub-06, sub-07 | 6 (V1, V2 each) | 5.7 h | not started |
| Teammate B | (name to fill in) | (to fill in) | sub-08, sub-09, sub-10 | 6 (V1, V2 each) | 5.7 h | not started |

P5 also aggregates the results. Sub-01 appears twice on purpose: the pilot's B1 run goes to `results/phase5/pilot/` and
is never analysed; the V1 and V2 runs go to `results/phase5/sub-01/`.

## What each runner does

Start only after P5 confirms that the tag `phase5-go` is pushed. Use only your own Kaggle account.

1. Import `kaggle/neurovision_phase5.ipynb` and edit only `SUBJECTS`:
   - P5: `["sub-01", "sub-02", "sub-03", "sub-04"]`
   - Teammate A: `["sub-05", "sub-06", "sub-07"]`
   - Teammate B: `["sub-08", "sub-09", "sub-10"]`
2. Add the two cache datasets P5 shared, set the accelerator to **GPU T4 x2**, and turn the internet on.
3. **Save Version → Save & Run All (Commit).** Never run it interactively.
4. Download `phase5_results_<subjects>_<time>.zip` from the version's Output and send it to P5. If the run stopped at the
   time guard, attach that version as input and run Save & Run All again.
5. **Do not delete the notebook version.** The checkpoints exist only there.

If anything stops with an error, send P5 the message and the zip, and do not rerun or edit anything (plan, section 13).

## P5 checklist (plan, section 12)

- [ ] Step 2 commit pushed; its full SHA: (to fill in)
- [ ] Cache build finished; hashes in section 4.6 and in `scripts/run_phase5.py`
- [ ] Both cache datasets shared with Teammates A and B; slugs: (to fill in)
- [ ] `git diff <build-sha> phase5-frozen -- scripts/phase5_build_cache.py kaggle/neurovision_phase5_cache.ipynb
      kaggle/requirements_phase5.txt` prints nothing (plan, section 12, step 4)
- [ ] `phase5-frozen` pushed
- [ ] Pilot passed; `phase5-go` pushed on the same commit
- [ ] Zips received: sub-01 to sub-04, sub-05 to sub-07, sub-08 to sub-10
- [ ] `scripts/aggregate_phase5.py` passed; `results/phase5/` committed (`/results/` is git-ignored, so use
      `git add -f`) and tagged `phase5-results`

## Changes to this roster

| Date | Change | Reason |
|---|---|---|
| | | |
