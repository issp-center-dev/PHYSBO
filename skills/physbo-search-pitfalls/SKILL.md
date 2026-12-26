---
name: physbo-search-pitfalls
description: Use when a PHYSBO Bayesian optimisation performs no better than random sampling, keeps proposing poor or clustered candidates, or behaves differently between runs — or when you see "WARNING: All actions have already searched.", NaN/inf objective values, huge penalty values for failed evaluations, results that change when another library uses np.random, or very slow bayes_search with many observations.
---

# PHYSBO search pitfalls

Each entry gives the symptom, the cause, and the fix. The measured numbers come from the benchmark in `references.md`.

## Worse than random sampling

**`interval=0` in a long single `bayes_search` call.** `interval=0` learns the GP hyperparameters only at the first Bayesian step (`physbo.search.utility.is_learning`). If that step sees only the few random initial points, the length scales can be badly off for the rest of the run. In the benchmark (Branin, 30×30 grid, 5 random + 35 Bayesian steps, EI), two of five seeds ended at rank 234 and 104 of 900. The exact median of the best rank for uniform random sampling (40 of 900 without replacement) is 15, counting from 0.
→ Use `interval=1` (re-learn every step), or call `bayes_search(max_num_probes=1, ...)` in an ask-tell loop. `physbo.api.suggest` learns on every call. With `interval=1` the same benchmark gave ranks 0–7.

**Unscaled features.** One feature in [0, 1000] and another in [0, 1] give a stationary kernel the wrong geometry.
→ Min-max scale each axis (the default in `physbo.api`).

**An objective that is oscillatory or noisy on the candidate grid.** For example, a frequency fit on a 6-point frequency grid: the GP cannot interpolate it, and BO is about as good as random. Nothing is wrong with PHYSBO.
→ Refine the grid, transform the objective (e.g. `log`), or use a local optimiser for fitting.

## Failed evaluations

**NaN or inf values.** What they do depends on the interface.
→ Discrete policies (`discrete`, `discrete_multi`, `discrete_unified`), since 3.3.0: return NaN from the simulator, or pass it to `write`. The candidate is recorded as a failed evaluation and never proposed again, and the value is left out of the training data. Before 3.3.0, NaN entered the training data and broke the GP.
→ Range policies (`range`, `range_multi`, `range_unified`): NaN raises `ValueError`, because a failed point cannot be removed from a continuous space. Return a finite penalty value of a size suitable for the problem.
→ `physbo.api` and `physbo-mcp`: a NaN value is rejected with `OBSERVATION_VALUE`. Put the candidate's index in `excluded` instead.

**The same failed candidate is proposed again and again.** With `physbo.api`, a failed candidate that is only left out of `observations` is still open, and the model has not changed.
→ Add its index to `excluded`.

**Huge penalty values (e.g. 1e12) for failures.** They dominate the GP fit and distort the surrogate everywhere.
→ In a discrete search, mark the failure as above (NaN for a `Policy`, `excluded` for `physbo.api`); this excludes the point without giving the GP an invented value. The GP then does not learn where evaluations fail, so if a whole region fails, a moderate finite penalty (e.g. the worst *valid* value seen so far) can work better. In a range search a moderate finite penalty is the only option. Keep penalised points marked as invalid in your own records.

## Reproducibility

**`Policy.set_seed` reseeds the global `np.random`.** Any other code that uses `np.random` changes PHYSBO's random choices, and PHYSBO changes theirs.
→ Save and restore `np.random.get_state()` around PHYSBO calls (`physbo.api` does this), and record the seed.

## Messages

**`WARNING: All actions have already searched.`** Every candidate has been evaluated. The returned history is complete; increase the candidate set if you need more.

## Performance

**Slow `bayes_search` with many observations.** Exact GP training scales cubically with the number of observations, and `interval=1` re-learns at every step.
→ Set `num_rand_basis` (e.g. 1000–5000), use `interval=5`–`10` for long runs, or reduce the candidate set.
