"""
Resilience / shock / recovery analysis.

Protocol
--------
Pre-shock  : beta and kappa fixed, healthy_food=HEALTHY_PRE for n_steps_pre steps.
Shock      : healthy_food -> healthy_shock (0.1 for "resilience", 0.9 for
             "resistance"). Beta/kappa stay fixed — only the food environment
             changes.
Recovery   : healthy_food returns to HEALTHY_PRE after n_steps_shock steps.

Beta is swept (BETAS) and plotted as one line per beta, same as before. Kappa
(diet_feedback) is now swept too (KAPPAS) — since it isn't well pinned down by
calibration, each beta's line becomes a shaded min-max envelope across kappa
(seed-averaged first), with the calibrated-closest kappa (KAPPA_CENTRAL)
plotted as the solid central line.

Metrics saved to CSV (per beta, per kappa):
  - ht at end of each phase
  - % decline: drop from pre-shock to end of shock, relative to pre-shock level
  - % recovery: amount of the decline recovered, as a fraction of the decline

Two scenarios are run — resilience (healthy_shock=0.1) and resistance
(healthy_shock=0.9) — each producing its own trajectories/metrics/figure, so
neither needs hand-editing a module constant to run.

Note: _run_one_seed runs inside multiprocessing worker processes (spawned,
not forked, on macOS), which re-import this module fresh — any step counts
or grid values it needs must be passed as real function arguments, not read
off module-level constants, or worker processes will silently use the
constants' file-defined values regardless of any runtime override.
"""

import os
import sys
from time import strftime
import multiprocessing as mp

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vector_model_feedback import LearningModel
from helper import set_pnas_style, PNAS_ONE_HALF_COL

# ---------------------------------------------------------------------------
# Configuration

BETAS           = [0, 2, 4, 6, 8]
KAPPAS          = [0.0, 0.26, 0.28]
KAPPA_CENTRAL   = 0.26  # closest to the calibrated best-fit
N_STEPS_PRE     = 100
N_STEPS_SHOCK   = 200
N_STEPS_RECOVER = 200
HEALTHY_PRE     = 0.5
N_RUNS          = 20
SEED_BASE       = 42
COLORS          = ['#2166ac', '#74add1', '#969696', '#f4a582', '#d6604d']
# Fixed beta -> color mapping (not positional) so a given beta keeps the same
# color whether all 5 lines are plotted or only a subset — otherwise e.g.
# beta=8 could silently pick up beta=6's color when beta=2 is dropped.
BETA_COLORS     = dict(zip(BETAS, COLORS))

SCENARIOS = [('resilience', 0.1), ('resistance', 0.9)]


# ---------------------------------------------------------------------------
# Simulation

def _run_one_seed(beta, diet_feedback, healthy_shock, seed,
                   n_steps_pre, n_steps_shock, n_steps_recover):
    """Single seeded run of the full pre-shock/shock/recovery protocol.
    Returns (steps, ht_by_step) for this one seed."""
    m = LearningModel(
        beta=beta,
        diet_feedback=diet_feedback,
        env_type='education',
        healthy_food=HEALTHY_PRE,
        collect_every=1,
        seed=SEED_BASE + seed,
    )

    for _ in range(n_steps_pre):
        m.step()

    m.healthy_food = healthy_shock
    m.patch_grid = m._build_patch_grid()

    for _ in range(n_steps_shock):
        m.step()

    m.healthy_food = HEALTHY_PRE
    m.patch_grid = m._build_patch_grid()

    for _ in range(n_steps_recover):
        m.step()

    df = m.datacollector.get_agent_vars_dataframe()
    steps_sorted = np.sort(df['step'].unique())
    ht_by_step = df.groupby('step')['ht'].mean().loc[steps_sorted].values
    return steps_sorted, ht_by_step


def run_scenario(healthy_shock, label, out_dir, betas=None, kappas=None,
                  n_runs=N_RUNS, n_jobs=None,
                  n_steps_pre=N_STEPS_PRE, n_steps_shock=N_STEPS_SHOCK,
                  n_steps_recover=N_STEPS_RECOVER):
    """Run every (beta, kappa) combination at n_runs seeds each, in parallel.
    Saves raw per-(beta, kappa, step) seed-averaged trajectories to
    '<label>_trajectories.csv' before plotting, so figures can be regenerated
    later via replot() without resimulating."""
    betas = BETAS if betas is None else betas
    kappas = KAPPAS if kappas is None else kappas
    n_jobs = n_jobs or max(1, mp.cpu_count() // 2)
    shock_at = n_steps_pre
    recover_at = n_steps_pre + n_steps_shock

    tasks = [
        (beta, kappa, healthy_shock, seed, n_steps_pre, n_steps_shock, n_steps_recover)
        for beta in betas
        for kappa in kappas
        for seed in range(n_runs)
    ]
    print(f"{label}: {len(betas)} betas x {len(kappas)} kappas x {n_runs} seeds "
          f"= {len(tasks)} simulations on {n_jobs} cores…")
    with mp.Pool(n_jobs) as pool:
        results = pool.starmap(_run_one_seed, tasks)

    steps_sorted = results[0][0]
    rows = []
    idx = 0
    for beta in betas:
        for kappa in kappas:
            seed_hts = np.array([results[idx + s][1] for s in range(n_runs)])
            idx += n_runs
            mean_ht = seed_hts.mean(axis=0)
            std_ht = seed_hts.std(axis=0)
            for step, m_ht, s_ht in zip(steps_sorted, mean_ht, std_ht):
                rows.append({'beta': beta, 'kappa': round(kappa, 4), 'step': int(step),
                             'mean_ht': m_ht, 'std_ht': s_ht})

    traj_df = pd.DataFrame(rows)
    traj_path = os.path.join(out_dir, f'{label}_trajectories.csv')
    traj_df.to_csv(traj_path, index=False)
    print(f"Saved {traj_path}")

    metrics = compute_metrics(traj_df, betas, kappas, shock_at, recover_at, n_steps_recover)
    metrics_path = os.path.join(out_dir, f'{label}_metrics.csv')
    metrics.to_csv(metrics_path, index=False)
    print(f"\n{label} metrics:\n{metrics.to_string(index=False)}")
    print(f"Saved {metrics_path}")

    plot_resilience(traj_df, betas, kappas, label, out_dir, shock_at, recover_at, n_steps_recover)
    return traj_df, metrics


# ---------------------------------------------------------------------------
# Metrics

def _phase_values(traj_df, beta, kappa, shock_at, recover_at, n_steps_recover):
    sub = traj_df[(traj_df['beta'] == beta) & (traj_df['kappa'] == round(kappa, 4))].set_index('step')
    pre_ht = sub.loc[shock_at, 'mean_ht']
    shock_ht = sub.loc[recover_at, 'mean_ht']
    rec_ht = sub.loc[recover_at + n_steps_recover, 'mean_ht']
    return pre_ht, shock_ht, rec_ht


def compute_metrics(traj_df, betas, kappas, shock_at, recover_at, n_steps_recover) -> pd.DataFrame:
    rows = []
    for beta in betas:
        for kappa in kappas:
            pre_ht, shock_ht, rec_ht = _phase_values(traj_df, beta, kappa, shock_at, recover_at, n_steps_recover)
            magnitude = abs(shock_ht - pre_ht)
            pct_shock = (shock_ht - pre_ht) / pre_ht * 100
            pct_recovery = ((rec_ht - shock_ht) / magnitude * 100) if magnitude > 1e-9 else float('nan')

            rows.append({
                'beta':            beta,
                'kappa':           round(kappa, 4),
                'ht_pre_shock':    round(pre_ht, 4),
                'ht_post_shock':   round(shock_ht, 4),
                'ht_post_recover': round(rec_ht, 4),
                'pct_shock':       round(pct_shock, 2),
                'pct_recovery':    round(pct_recovery, 2),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plotting

def _stagger_positions(anchors, gap=0.03, step=0.035):
    """anchors: list of y-values (data coords) where labels are anchored;
    labels grow upward from their anchor. When two anchors are within `gap`
    data units of each other, their text would overlap — push the higher one
    further up so each label gets its own vertical space. Mirrors
    interventions.py's _stagger_dy, in data coordinates instead of points."""
    order = sorted(range(len(anchors)), key=lambda i: anchors[i])
    dy = [0.0] * len(anchors)
    prev_y, prev_dy = None, 0.0
    for idx in order:
        y = anchors[idx]
        d = prev_dy + step if (prev_y is not None and y - prev_y < gap) else 0.0
        dy[idx] = d
        prev_y, prev_dy = y, d
    return dy


def _draw_resilience_ax(ax, traj_df, betas, kappas, shock_at, recover_at, n_steps_recover,
                         legend_fontsize=None, draw_legend=True, ylabel=True) -> None:
    """Draw one resilience/resistance trajectory panel onto an existing axis.
    `draw_legend`/`ylabel` can be turned off when this panel shares a y-axis
    and/or legend with a neighboring panel (e.g. resilience vs. resistance,
    which use the same beta -> color mapping)."""
    metrics = compute_metrics(traj_df, betas, kappas, shock_at, recover_at, n_steps_recover)

    per_beta = []
    for beta in betas:
        color = BETA_COLORS.get(beta, '#333333')
        sub = traj_df[traj_df['beta'] == beta]
        pivot = sub.pivot(index='step', columns='kappa', values='mean_ht').sort_index()
        steps = pivot.index.values
        env_min = pivot.min(axis=1).values
        env_max = pivot.max(axis=1).values
        central = pivot[KAPPA_CENTRAL].values

        ax.plot(steps, central, color=color, linewidth=1.5, label=fr'$\beta = {beta}$')
        ax.fill_between(steps, env_min, env_max, color=color, alpha=0.15)

        beta_metrics = metrics[metrics['beta'] == beta]
        central_row = beta_metrics[beta_metrics['kappa'] == KAPPA_CENTRAL].iloc[0]
        per_beta.append({
            'color': color,
            'shock_ht_central': central_row['ht_post_shock'],
            'rec_ht_central': central_row['ht_post_recover'],
            'pct_shock_central': central_row['pct_shock'],
            'pct_shock_min': beta_metrics['pct_shock'].min(),
            'pct_shock_max': beta_metrics['pct_shock'].max(),
            'pct_recovery_central': central_row['pct_recovery'],
            'pct_recovery_min': beta_metrics['pct_recovery'].min(),
            'pct_recovery_max': beta_metrics['pct_recovery'].max(),
        })

    shock_dys = _stagger_positions([b['shock_ht_central'] for b in per_beta])
    recovery_dys = _stagger_positions([b['rec_ht_central'] for b in per_beta])

    for b, shock_dy, recovery_dy in zip(per_beta, shock_dys, recovery_dys):
        ax.text(recover_at - 5, b['shock_ht_central'] + 0.012 + shock_dy,
                f"{b['pct_shock_central']:+.1f}% [{b['pct_shock_min']:+.1f}, {b['pct_shock_max']:+.1f}]",
                ha='right', va='bottom', fontsize=6, color=b['color'])
        ax.text(recover_at + n_steps_recover - 5, b['rec_ht_central'] + 0.012 + recovery_dy,
                f"{b['pct_recovery_central']:+.1f}% [{b['pct_recovery_min']:+.1f}, {b['pct_recovery_max']:+.1f}]",
                ha='right', va='bottom', fontsize=6, color=b['color'])

    for x, txt in [(shock_at, 'Shock'), (recover_at, 'Recovery')]:
        ax.axvline(x, color='black', linestyle='--', linewidth=0.9)
        ax.text(x + 2, 0.31, txt, fontsize=9, va='bottom')

    ax.set_ylim(top=1.0, bottom=0.3)
    ax.set_xlabel('Step')
    if ylabel:
        ax.set_ylabel('Mean health-taste belief')
    if draw_legend:
        ax.legend(frameon=False, loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=legend_fontsize)


def plot_resilience(traj_df, betas, kappas, label, out_dir, shock_at, recover_at, n_steps_recover) -> None:
    """Standalone save wrapper around _draw_resilience_ax."""
    set_pnas_style()
    fig, ax = plt.subplots(figsize=(PNAS_ONE_HALF_COL, 3.2))
    _draw_resilience_ax(ax, traj_df, betas, kappas, shock_at, recover_at, n_steps_recover)
    for ext in ('pdf', 'png'):
        path = os.path.join(out_dir, f'{label}.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print(f"Saved {path}")
    plt.close()


# ---------------------------------------------------------------------------
# Main

def main():
    out_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        'results', f'resilience_{strftime("%y%m%d_%H%M%S")}',
    )
    os.makedirs(out_dir, exist_ok=True)

    for label, healthy_shock in SCENARIOS:
        print(f"\n=== {label} (healthy_shock={healthy_shock}) ===")
        run_scenario(healthy_shock, label, out_dir)

    print("\nDone.")


def replot(results_dir):
    """Regenerate both scenario figures from saved trajectories — no resimulation.
    shock_at/recover_at/n_steps_recover aren't stored in the trajectories CSV,
    so this uses the current module constants (N_STEPS_PRE/SHOCK/RECOVER) —
    correct as long as results_dir was produced by this same version of the
    file; if those constants are changed later, old results directories would
    need shock_at/recover_at passed in explicitly instead."""
    for label, _ in SCENARIOS:
        path = os.path.join(results_dir, f'{label}_trajectories.csv')
        if not os.path.exists(path):
            print(f"Skipping {label}: {path} not found")
            continue
        traj_df = pd.read_csv(path)
        betas = sorted(traj_df['beta'].unique())
        kappas = sorted(traj_df['kappa'].unique())
        shock_at = N_STEPS_PRE
        recover_at = N_STEPS_PRE + N_STEPS_SHOCK
        n_steps_recover = N_STEPS_RECOVER
        plot_resilience(traj_df, betas, kappas, label, results_dir, shock_at, recover_at, n_steps_recover)
    print(f"Replotted. Results in {results_dir}/")


if __name__ == '__main__':
    if len(sys.argv) > 1:
        replot(sys.argv[1])
    else:
        main()
