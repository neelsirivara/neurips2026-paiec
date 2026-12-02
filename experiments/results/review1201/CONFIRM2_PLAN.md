# CONFIRM2: confirmation of the item layer on benchmarks the signal-choosing diagnostics did not use

Written 2026-12-02 before any CONFIRM2 run. Its SHA-256 and write time are recorded in `CONFIRM2_PLAN.sha256`
before the first run starts. Code: `experiments/src/review1201/confirm2.py` (run) and `confirm2_report.py`
(analysis); their SHA-256 are listed in `CONFIRM2_PLAN.sha256` as well. Nothing below may change after the first run.

## Question

Reviewer rgs8: "run the base, category-only, kernel-only and combined versions on identical draws using the shipped
acquisition policy ... which component drives the gain and at which label budgets."

## Benchmarks

Confirmation folds 2-4 of `prior_fit.json`, restricted to the benchmarks that the two diagnostics which chose the item
layer's signals (`w2_items/diag_ceiling.json`, `w2_items/diag_cheap.json`; 46 benchmarks, identical sets) did not use.
The lists are read from `experiments/results/review1201/untouched_subset.json` (`scenarios.A.bench_untouched`,
`scenarios.INV.bench_untouched`), written on 2026-12-01 from benchmark membership only.

- **SKIP-A (primary):** the 55 benchmarks of scenario A on folds 2-4 that neither diagnostic used.
- **SKIP-INV (secondary):** the 5 inventory benchmarks among them (bertaqa, cellverse, subjective_qa, tensortrust,
  workarena).

Earlier analyses that did use outcomes of these benchmarks: the oracle ceilings and level comparisons of the round-4
simulator (all folds), the LLM-rating study (all inventory benchmarks) and the original W2 confirmation (folds 2-4),
whose per-unit results on these benchmarks were reported on 2026-12-01 as a post hoc subset. None of them chose or
tuned the item layer's signals or constants; the constants stay those selected on folds 0-1 (PREREG.md).

## Draws

Round-4 simulator unchanged (`xpair_sim.py`), configuration A test sets (`make_testsets(F, folds, "A", R=300,
seed=0)`): per fold 300 test sets of 1-3 random benchmarks and 10 random pairs with at least 80 items, cap 100 items
per pair, all drawn only from the scenario's benchmarks on folds 2-4. Each pair's items are split 50/50 as in the
simulator (`pair_split`).

**Acquisition:** the shipped fresh-first rule (`Streams(..., policy="fresh")`: stage-wise round robin over the pairs of
a test set; a candidate already labelled for another subject is skipped unless the remaining candidates are needed to
fill the budget), not the random order of the original confirmation. All four arms see the same test sets, the same
acquired labels at every budget and the same evaluation items (identical draws).

## Arms

Base `xp_level_m050` (both strengths 0), category only (tau_f 0.5, share 1), kernel only (tau_k 1, q 2), combined
(the submitted W2: tau_f 0.5, share 1, tau_k 1, q 2). `w2_sim.eval_w2`, as in the original confirmation.

## Outputs

Per unit (test set, pair): Brier at budgets 0, 1, 3, 7, 15, 31 for every arm, with the unit's benchmark and fold,
stored per scenario and arm as soon as each arm finishes (`experiments/results/review1201/confirm2_<SCEN>_<arm>.npz`;
a finished file is not recomputed).

## Statistics

Unit ALC (Eq. 1 weights); contrast arm minus base per unit, mean over units; 95% percentile cluster bootstrap over
benchmarks, 2,000 resamples, RandomState(0) (`xpair_sim.cluster_boot`); the same for each budget's Brier difference.

## Gate (same form as the original pre-registered gate (a))

The combined arm passes if, on SKIP-A, the 95% CI of its ALC difference to the base lies entirely below 0. Reported
without gating: SKIP-INV, the category-only and kernel-only arms, every per-budget difference. Whatever the result, it
is reported; nothing is re-tuned and no constant changes.
