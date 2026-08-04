# paper

Vectorized (NumPy-only) implementation of the health-taste-belief agent-based
model, plus the calibration and analysis pipeline used for paper. All
scripts read empirical data from `data/finaldf.csv` (via `helper.py` /
`vector_model_feedback.py`) and write CSVs and PNAS-styled figures under
`paper_2/results/<script>_<timestamp>/`.

Pipeline order (later stages import from earlier ones):

```
vector_model_feedback.py  (model)
        |
     helper.py             (shared run/metric/plot utilities)
        |
   calibration.py           grid_sweep.py           sensitivity.py
   (beta, kappa LOGO)    (food env x social network)   (PRCC)
        \                    /
         interventions.py  resilience.py
     (kappa structural      (shock / recovery,
      uncertainty band)      beta x kappa)
```

## vector_model_feedback.py

The model itself: `LearningModel` — all `N` agents are updated as array
operations per `step()`, with no per-agent Python loops.

**Agents** are loaded from `data/finaldf.csv` (`_load_agents`): baseline
health-taste belief (`ht_belief`), education (`education`), BMI/height/weight,
and a per-agent social health signal `H_social` derived from self-reported
vegetable/fruit/wholegrain intake (or overridden uniformly via
`health_signal`).

**Food environment.** Each agent walks a personal 1-D strip of `width`
patches (`patch_grid`, one row per agent), each patch one of four types —
`HT`/`HN`/`UT`/`UN` (healthy/unhealthy x tasty/not). Patch proportions come
from `env_type`: `'education'` (default) uses a hardcoded per-education-group
mapping unless `healthy_food`/`tasty_food` override it with a flat P(H)/P(T),
or one of the fixed presets `'balanced'`/`'healthy'`/`'unhealthy'`. Agents
advance one patch per step (`x_pos`), wrapping around the strip.

**Social network.** `network_type` selects the topology: `'homophily'`
(default — preferential attachment biased by education similarity via
`h_factor`), `'random'` (Erdos-Renyi), `'small-world'` (Watts-Strogatz), or
`'scale-free'` (Barabasi-Albert). Converted to padded neighbor-index arrays
for vectorized lookup (`_build_neighbor_arrays`).

**Step logic** (`step()`):
1. Move one patch forward; accumulate observed food H/T counts.
2. Pick one random neighbor per agent; accumulate observed social H/T signals
   (an "inducted" agent, see below, counts double).
3. Compute pseudocontingency products `P_F`, `P_S` (Hamilton & Rose-style
   correlation between healthiness and tastiness cues, food and social
   respectively) and combine into `phi = 0.5 + P_F + beta * P_S`.
4. Update `ht_belief` as an exponential moving average toward `phi`, gain
   `alpha`.
5. Update `BMI` linearly from belief drift (`-4.34 * delta` from baseline).
6. **Diet-score feedback** (`diet_feedback`, i.e. kappa): an agent's own
   belief drift updates the `H_social` it projects to its neighbors next
   step, `H_social = H_social_baseline + diet_feedback * delta` — this is
   what lets influence propagate beyond one hop. `diet_feedback=0` reproduces
   static, one-hop-only baseline behavior.

**Social network interventions** (`intervention_type`, applied once at init if
`fraction > 0`), all targeting a `fraction` of low-education-eligible agents
(`_low_ed_eligible`), modeled after Valente (2012) plus Badham:
- `'alteration'` — add a cross-education social tie to a higher-education agent.
- `'segmentation'` — boost `H_social` to the high-education group's mean, for
  a random sample.
- `'individual'` — same boost as segmentation, but targeted at the
  highest-degree (opinion-leader) agents instead of random.
- `'induction'` — top-k agents by `H_social` are amplified to count as two
  neighbors in social accumulation (selection by content quality, not
  network position).

`datacollector` (`_DataCollector`) snapshots `step, id, ht, ed, BMI, H_social`
either every `collect_every` steps or, by default, once at step 200.

## helper.py

Shared utilities used by every downstream script; loads `data/finaldf.csv`
once as module-level `emp_data`.

- `run_simulation(x, num_runs=1, seed=None, network_type='homophily',
  healthy_food=None)` — builds a `LearningModel` from `x = [beta]` or
  `[beta, diet_feedback]`, runs it 200 steps, and returns the collected
  agent-vars DataFrame (or a list of them if `num_runs > 1`).
- `calculate_mean(data)` — mean `ht` belief grouped by education.
- `error(sim_data, ...)` — summed (or per-group dict) absolute difference of
  group means between simulated and empirical belief distributions (MAE-style
  fit metric).
- `_ks_stat(sim_data, ...)` — summed (or per-group dict) two-sample
  Kolmogorov-Smirnov statistic between simulated and empirical per-education
  belief distributions; the primary calibration objective used throughout.
- `held_out_ks(beta, held_out_level, num_runs=20)` — mean/std KS for one
  education group across repeated runs, for held-out validation.
- `set_pnas_style()` and the `PNAS_ONE_COL` / `PNAS_ONE_HALF_COL` /
  `PNAS_TWO_COL` / `MAX_HEIGHT` constants — shared matplotlib rcParams and
  PNAS column-width figure sizes, used by every plotting function in this
  directory.
- `plot_results`, `plot_distribution_comparison`, `save_results` — legacy PSO
  calibration plotting/export helpers (scatter of error/KS over parameter
  space, empirical-vs-simulated histograms, CSV export).

## calibration.py

Leave-one-education-group-out (LOGO) calibration of `(beta, diet_feedback)`
via a joint grid sweep, minimizing summed KS. This is where `beta = 6.0` was
found to be pinned across every fold (motivating `interventions.py`'s
diet_feedback-only follow-up).

- `_eval_params(beta, diet_feedback, num_runs, ...)` — runs the model
  `num_runs` times at one `(beta, diet_feedback)` point and returns per-group
  and summed KS/MAE (mean + std).
- `_sweep_grid(betas, diets, num_runs, ...)` — evaluates every combination on
  a `(beta, diet_feedback)` grid in parallel (`multiprocessing.Pool`).
- `run_logo_sweep(beta_min=4.0, beta_max=8.0, beta_step=1.0, diet_min=0.0,
  diet_max=0.5, diet_step=0.02, num_runs=100, ...)` — the main entry point.
  For each held-out education level, picks the grid point minimizing summed
  KS over the *other two* groups, then reports that point's fit on the
  held-out group. A single grid sweep serves all three folds. Writes
  `beta_diet_sweep_grid.csv` (every grid point) and
  `beta_diet_sweep_results.csv` (one row per fold), plus (unless
  `plot=False`) `logo_distribution_comparison.{pdf,png}` (per-group
  empirical-vs-held-out-prediction histograms) and
  `combined_sweep_logo.{pdf,png}` (heatmap + the three histograms in one
  figure).
- `replot(results_dir)` — regenerates both figures from a saved results
  directory without resimulating the grid (only the 3 cheap, seeded
  per-fold representative runs).

Run directly (`python calibration.py [results_dir]`): with no argument runs a
fresh `run_logo_sweep()`; with a directory argument, replots it.

## grid_sweep.py

2-D grid sweep crossing the food environment (`healthy_food`, a flattened
P(H) applied uniformly across education) against the social-network
intervention strength (`fraction`), at the calibrated `BETA=6`,
`DIET_FEEDBACK=0.25`. Reports mean `ht_belief` and the low-vs-high education
BMI gap at step 200.

- `_run_calibrated(n_runs=N_RUNS, ...)` — runs all 4 intervention types across
  `FRACTION_VALUES` (11 points, 0..1) on the calibrated (stratified food env,
  homophily) model; `fraction=0` rows are the true baseline.
- `_run_one(args)` — single run for one
  `(intervention_type, healthy_food, fraction, seed)` combination, used by
  the full 2-D sweep (`INTERVENTION_TYPES x HEALTHY_FOOD_VALUES x
  FRACTION_VALUES x N_RUNS`, 20 seeds each, `multiprocessing.Pool`).
- `_bmi_threshold_crossing(summary, threshold, ...)` — for each education
  group, the lowest food-only P(H) at which mean BMI first drops below
  `BMI_THRESHOLD` (25.0).
- Plotting: `_plot_bmi_vs_healthy_food` (BMI vs P(H) per education group, with
  interpolated threshold-crossing markers), `_plot_bmi_reduction_by_intervention`
  (dumbbell plot: baseline vs. each intervention's optimum BMI, including
  jointly-optimized "+ Food" columns annotated with synergy — the combined
  reduction vs. the sum of the individual reductions), and
  `_plot_combined_interventions` (appendix-only 2-panel delta-vs-baseline
  summary).
- `main()` — runs everything and writes `calibrated.csv`, `interventions.csv`,
  and all figures/CSVs to a fresh timestamped `results/grid_sweep_*/`
  directory.
- `replot(results_dir)` — regenerates all plots from an existing directory's
  CSVs, no resimulation.

Run directly (`python grid_sweep.py [results_dir]`): with a directory
argument, replots (the `main()` call at the bottom is commented out by
default — edit `__main__` to run a fresh sweep).

## interventions.py

Despite the name, this is a **structural-uncertainty analysis of
`diet_feedback`** (kappa), not a re-run of the interventions themselves.
`calibration.py`'s LOGO sweep pins `beta=6.0` consistently, but
`diet_feedback` sits in a fairly flat region of the KS fit — many values
explain the static empirical belief distribution about equally well. This
script characterizes that flat region and propagates it through
`grid_sweep.py`'s intervention analysis, so figures report **ranges**
instead of a single point estimate.

Three stages (`main()`):
1. **Refine** — `run_calibration(out_dir)`: a finer diet_feedback-only grid at
   fixed `beta=6.0` (`DIET_MIN/MAX/STEP = 0.0/0.5/0.02`, 100 runs/cell,
   reusing `calibration._sweep_grid`). `plot_flatness` draws the summed-KS
   curve with SEM band (`diet_feedback_flatness.{pdf,png}`).
2. **Select a band** — `select_band(grid, tolerance=1.05)`: all
   diet_feedback values within 5% of the best summed-KS.
   `select_representative_points` picks up to `N_BAND_POINTS=5` points
   spanning it (min, max, best, evenly-spaced intermediates).
3. **Re-sweep** — `run_multi_point_sweep(points, out_dir)`: reruns
   `grid_sweep.py`'s full calibrated + intervention grid
   (`_run_calibrated`/`_run_one`) at each representative point, and
   `band_threshold_crossing` aggregates the BMI-threshold-crossing P(H) into
   `[min, max]` per education group across the band.

Envelope plotting mirrors `grid_sweep.py`'s figures but with shaded
min-max bands / whiskers across the band instead of single lines/points:
`plot_band_bmi_vs_healthy_food`, `plot_band_bmi_reduction_by_intervention`
(and its split halves for standalone use, `plot_independent_intervention_overview`
/ `plot_synergy_intervention_overview`). It also composes cross-script summary
figures that read other scripts' saved CSVs without resimulating:
`plot_calibration_summary` (combines `calibration.py`'s LOGO heatmap/held-out
panels with this script's flatness curve) and
`plot_resilience_resistance_summary` (combines `resilience.py`'s two
scenario trajectories into one 2-panel figure).

Writes everything to `results/diet_feedback_band_<timestamp>/`:
`diet_only_grid.csv`, `diet_feedback_band.csv`, `calibrated.csv` /
`interventions.csv` (tagged with `diet_feedback`, so any plot can be
regenerated from disk), `band_bmi_threshold_crossing.csv`, and figures.

Run directly (`python interventions.py [results_dir]`): with no argument runs
all three stages fresh; with a directory argument, `replot()` regenerates
every plot from the saved CSVs.

## resilience.py

Shock/recovery analysis: how mean health-taste belief responds to a
temporary, drastic change in the food environment, and whether it recovers.

**Protocol**, per `(beta, kappa, seed)` (`_run_one_seed`): run
`N_STEPS_PRE=100` steps at `healthy_food=HEALTHY_PRE=0.5`; then swap in a
shock food environment for `N_STEPS_SHOCK=200` steps (`healthy_shock=0.1` for
the *resilience* scenario, `0.9` for *resistance*); then restore
`HEALTHY_PRE` for `N_STEPS_RECOVER=200` steps. `beta`/`kappa` stay fixed
throughout — only the food environment changes.

`BETAS = [0, 2, 4, 6, 8]` is swept and plotted as one line per beta. `KAPPAS
= [0.0, 0.26, 0.28]` is swept too (since it isn't well pinned by
calibration): each beta's line is a shaded min-max envelope across kappa
(seed-averaged first), with `KAPPA_CENTRAL=0.26` (closest to the calibrated
best fit) as the solid central line.

- `run_scenario(healthy_shock, label, out_dir, ...)` — runs every
  `(beta, kappa)` combination at `N_RUNS=20` seeds in parallel, saves seed-
  averaged trajectories to `<label>_trajectories.csv`, computes metrics
  (`compute_metrics`: belief level at end of each phase, `%` decline during
  shock, `%` of that decline recovered) to `<label>_metrics.csv`, and plots
  `<label>.{pdf,png}`.
- `SCENARIOS = [('resilience', 0.1), ('resistance', 0.9)]` — both run by
  `main()`, each producing its own trajectories/metrics/figure.
- `replot(results_dir)` — regenerates both figures from saved trajectory
  CSVs, no resimulation.

Note: `_run_one_seed` runs inside spawned (not forked) worker processes on
macOS, which re-import the module fresh — step counts/grid values are always
passed as explicit function arguments rather than read off module constants,
so a runtime override in the caller isn't silently lost in the workers.

Run directly (`python resilience.py [results_dir]`): with no argument runs
both scenarios fresh; with a directory argument, replots.

## sensitivity.py

Global sensitivity analysis via PRCC (Partial Rank Correlation Coefficient)
on mean `ht_belief` at step 200, using Latin Hypercube Sampling over 8
parameters:

- **Primary** (food environment and social signals): `healthy_food`
  `[0.10, 0.50]`, `tasty_food` `[0.50, 0.90]`, `health_signal`
  `[0.50, 0.90]`, `taste_signal` `[0.50, 0.90]`.
- **Secondary** (model structure): `beta` `[0.0, 10.0]`, `h_factor`
  `[0.0, 50.0]`, `alpha` `[0.1, 0.9]`, `diet_feedback` `[0.0, 0.5]`.

- `lhs_samples(n, params, seed=SEED)` — `scipy.stats.qmc.LatinHypercube`
  sample, scaled to each parameter's range.
- `_run_one(args)` — one model run (200 steps) at one sampled parameter
  vector; returns overall and per-education mean `ht`.
- `prcc(X, y)` — PRCC of each parameter column against the response: for each
  parameter, regresses both it and the response on all *other* ranked
  parameters, correlates the residuals, and reports the coefficient plus a
  t-distribution two-sided p-value.
- `main()` — draws `N_SAMPLES=500` samples, runs them in parallel
  (`multiprocessing.Pool`), computes PRCC against the overall-mean response,
  and writes `sensitivity_prcc.csv` plus a horizontal bar chart
  (`sensitivity_prcc.{pdf,png}`, sorted by |PRCC|, significant bars
  starred/colored) to `results/sensitivity_<timestamp>/`.

Run directly: `python sensitivity.py`.

---

Other files in this directory (`data.py`, `robustness_table.py`) are not
covered here.
