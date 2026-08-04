import os
from time import strftime
from itertools import product

import numpy as np
import pandas as pd
import multiprocessing as mp
import matplotlib.pyplot as plt

from helper import (run_simulation, error, _ks_stat, set_pnas_style,
                    PNAS_TWO_COL, emp_data)

ALL_LEVELS = (1, 2, 3)
LEVEL_LABELS = {1: 'Low', 2: 'Middle', 3: 'High'}
# Fixed per-level seed so the representative held-out simulation is identical
# every time it's drawn (once for logo_distribution_comparison, again for
# combined_sweep_logo) instead of a fresh random draw each call.
_PLOT_SEED_BASE = 1000


def _eval_params(beta, diet_feedback, num_runs, network_type='homophily', healthy_food=None):
    """Run the model `num_runs` times at a fixed (beta, diet_feedback) and return
    per-group and summed fit (KS and MAE), as mean and std across runs. The
    simulation always runs on all agents; metrics are reported per education
    group, so a single evaluation can serve any choice of training/held-out
    groups."""
    sim = run_simulation([beta, diet_feedback], num_runs=num_runs,
                          network_type=network_type, healthy_food=healthy_food)
    sim_list = sim if isinstance(sim, list) else [sim]

    ks_by_group = {g: [] for g in ALL_LEVELS}
    mae_by_group = {g: [] for g in ALL_LEVELS}
    ks_total_per_run = []
    for sd in sim_list:
        ks_dict = _ks_stat(sd, return_dict=True)
        mae_dict = error(sd, return_dict=True)
        for g in ALL_LEVELS:
            ks_by_group[g].append(ks_dict[g])
            mae_by_group[g].append(mae_dict[g])
        ks_total_per_run.append(sum(ks_dict[g] for g in ALL_LEVELS))

    row = {'beta': beta, 'diet_feedback': diet_feedback,
           'network_type': network_type, 'healthy_food': healthy_food}
    for g in ALL_LEVELS:
        row[f'ks_{g}_mean'] = float(np.mean(ks_by_group[g]))
        row[f'ks_{g}_std'] = float(np.std(ks_by_group[g]))
        row[f'mae_{g}_mean'] = float(np.mean(mae_by_group[g]))
        row[f'mae_{g}_std'] = float(np.std(mae_by_group[g]))
    row['ks_total_mean'] = sum(row[f'ks_{g}_mean'] for g in ALL_LEVELS)
    row['ks_total_std'] = float(np.std(ks_total_per_run))
    row['mae_total_mean'] = sum(row[f'mae_{g}_mean'] for g in ALL_LEVELS)
    return row


def _make_grid(lo, hi, step):
    return np.round(np.arange(lo, hi + step / 2, step), 3)


def _sweep_grid(betas, diets, num_runs, network_type='homophily', healthy_food=None, n_jobs=None):
    """Evaluate every (beta, diet_feedback) combination on the grid in parallel;
    return a sorted DataFrame."""
    combos = list(product(betas, diets))
    with mp.Pool(n_jobs or mp.cpu_count()) as pool:
        rows = pool.starmap(_eval_params,
            [(float(b), float(d), num_runs, network_type, healthy_food) for b, d in combos])
    return pd.DataFrame(rows).sort_values(['beta', 'diet_feedback']).reset_index(drop=True)


def _draw_heatmap_ax(ax, df, best, betas, diets, cmap='viridis_r'):
    """Heatmap of summed KS over the (beta, diet_feedback) grid."""
    pivot = df.pivot(index='diet_feedback', columns='beta', values='ks_total_mean')
    pivot = pivot.reindex(index=diets, columns=betas)
    im = ax.imshow(pivot.values, origin='lower', aspect='auto', cmap=cmap,
                    extent=[betas[0], betas[-1], diets[0], diets[-1]])
    ax.set_xlabel(r'$\beta$')
    ax.set_ylabel(r'$\kappa$')
    return im


def run_logo_sweep(beta_min=4.0, beta_max=8.0, beta_step=1.0,
                    diet_min=0.0, diet_max=0.5, diet_step=0.02,
                    num_runs=100, network_type='homophily', healthy_food=None,
                    plot=True, results_dir=None, n_jobs=None):
    """
    diet_min/diet_max/diet_step/num_runs default to the same grid/fidelity as
    paper_2/interventions.py's Stage 1 refined calibration (DIET_MIN,
    DIET_MAX, DIET_STEP, CALIBRATION_NUM_RUNS) — kept in sync intentionally so
    combined_sweep_logo (this file) and the band analysis are calibrated
    consistently.

    Leave-one-group-out validation using a joint (beta, diet_feedback) grid sweep.
    For each held-out education level, calibrate beta and diet_feedback together
    on the two training groups by minimising their summed KS, then read off the
    held-out group's fit at that point.

    A single grid evaluation serves all three folds: every (beta, diet_feedback)
    combination is scored on all agents and reported per group, so each fold only
    differs in which groups it minimises over. The held-out group stays in the
    simulation throughout; it is excluded only from the calibration objective.
    A per-group distribution plot of each held-out prediction against the
    empirical data is also written, unless plot=False.

    Returns (out_df, best_overall, results_dir).
    """
    betas = _make_grid(beta_min, beta_max, beta_step)
    diets = _make_grid(diet_min, diet_max, diet_step)
    if results_dir is None:
        results_dir = f'paper_2/results/beta_diet_sweep_{strftime("%y%m%d_%H%M%S")}'
    os.makedirs(results_dir, exist_ok=True)

    print(f"LOGO via joint grid sweep, beta {betas[0]}..{betas[-1]} (step {beta_step}), "
          f"diet_feedback {diets[0]}..{diets[-1]} (step {diet_step}), {num_runs} runs each "
          f"({len(betas) * len(diets)} combinations), network_type={network_type}, "
          f"healthy_food={healthy_food}")

    grid = _sweep_grid(betas, diets, num_runs, network_type=network_type, healthy_food=healthy_food,
                       n_jobs=n_jobs)
    grid.to_csv(f'{results_dir}/beta_diet_sweep_grid.csv', index=False)

    rows = []
    for held_out in ALL_LEVELS:
        train_levels = tuple(g for g in ALL_LEVELS if g != held_out)

        train_ks_curve = grid[[f'ks_{g}_mean' for g in train_levels]].sum(axis=1)
        best = grid.loc[train_ks_curve.idxmin()]
        beta = float(best['beta'])
        diet_feedback = float(best['diet_feedback'])

        n = len(train_levels)
        train_ks = float(sum(best[f'ks_{g}_mean'] for g in train_levels) / n)
        train_mae = float(sum(best[f'mae_{g}_mean'] for g in train_levels) / n)
        ho_ks = float(best[f'ks_{held_out}_mean'])
        ho_ks_std = float(best[f'ks_{held_out}_std'])
        ho_mae = float(best[f'mae_{held_out}_mean'])
        ho_mae_std = float(best[f'mae_{held_out}_std'])

        print(f"hold out {held_out}: beta={beta:.2f}, diet_feedback={diet_feedback:.2f} | "
              f"held-out KS={ho_ks:.3f} +/- {ho_ks_std:.3f} | "
              f"held-out MAE={ho_mae:.3f} +/- {ho_mae_std:.3f} | "
              f"train KS/group={train_ks:.3f} | train MAE/group={train_mae:.3f}")

        rows.append({
            'held_out_level': held_out,
            'train_levels': '+'.join(map(str, train_levels)),
            'beta': beta,
            'diet_feedback': diet_feedback,
            'train_ks_per_group': train_ks,
            'held_out_ks_mean': ho_ks,
            'held_out_ks_std': ho_ks_std,
            'train_mae_per_group': train_mae,
            'held_out_mae_mean': ho_mae,
            'held_out_mae_std': ho_mae_std,
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(f'{results_dir}/beta_diet_sweep_results.csv', index=False)

    best_overall = grid.loc[grid['ks_total_mean'].idxmin()]
    if plot:
        _plot_logo_comparison(rows, results_dir, network_type=network_type, healthy_food=healthy_food)
        _plot_combined(grid, best_overall, rows, betas, diets, results_dir,
                       network_type=network_type, healthy_food=healthy_food)

    print(f"\nSaved beta/diet_feedback LOGO sweep results{' and figure' if plot else ''} to {results_dir}/")
    print(out_df.to_string(index=False))
    return out_df, best_overall, results_dir


def _draw_logo_ax(ax, fold, network_type='homophily', healthy_food=None, annotate_frameon=True):
    """Draw one held-out fold onto an existing axis; returns (handles, labels)."""
    g = fold['held_out_level']
    beta = fold['beta']
    diet_feedback = fold['diet_feedback']

    sim = run_simulation([beta, diet_feedback], num_runs=1, seed=_PLOT_SEED_BASE + g,
                          network_type=network_type, healthy_food=healthy_food)
    sim = sim[0] if isinstance(sim, list) else sim
    sim_g = sim[sim['ed'] == g]['ht']
    emp_g = emp_data[emp_data['ed'] == g]['ht']

    bins = np.linspace(min(emp_g.min(), sim_g.min()),
                       max(emp_g.max(), sim_g.max()), 6)
    ax.hist(emp_g, bins=bins, alpha=0.6, color='#1f77b4', label='Empirical')
    ax.hist(sim_g, bins=bins, alpha=0.6, color='#d62728', label='Held-out prediction')
    ax.axvline(emp_g.mean(), color='#1f77b4', linestyle='dashed', linewidth=1.5)
    ax.axvline(sim_g.mean(), color='#d62728', linestyle='dashed', linewidth=1.5)

    bbox = dict(boxstyle='round', facecolor='white', alpha=0.8) if annotate_frameon else None
    ax.text(0.05, 0.95,
            f"KS={fold['held_out_ks_mean']:.2f}\nMAE={fold['held_out_mae_mean']:.2f}",
            transform=ax.transAxes, verticalalignment='top',
            bbox=bbox)
    ax.set_title(f'{LEVEL_LABELS[g]} education')
    ax.set_xlabel('Health-taste belief')
    return ax.get_legend_handles_labels()


def _plot_logo_comparison(folds, results_dir, network_type='homophily', healthy_food=None):
    """Per-group held-out validation figure: each panel overlays the empirical
    belief distribution for a group against the simulated distribution predicted
    at that fold's calibrated (beta, diet_feedback) (one representative run; the
    KS/MAE annotation is the reported mean over runs)."""
    set_pnas_style()
    folds = sorted(folds, key=lambda r: r['held_out_level'])
    fig, axes = plt.subplots(1, len(folds), figsize=(PNAS_TWO_COL, 3.5))
    if len(folds) == 1:
        axes = [axes]

    handles, labels = None, None
    for ax, fold in zip(axes, folds):
        handles, labels = _draw_logo_ax(ax, fold, network_type=network_type, healthy_food=healthy_food)

    axes[0].set_ylabel('Frequency')
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0))
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    plt.savefig(f'{results_dir}/logo_distribution_comparison.pdf', bbox_inches='tight')
    plt.savefig(f'{results_dir}/logo_distribution_comparison.png', dpi=300,
                bbox_inches='tight')
    plt.close()


def _plot_combined(df, best, folds, betas, diets, results_dir, network_type='homophily', healthy_food=None):
    """4-panel figure: (beta, diet_feedback) heatmap (left) + one held-out panel
    per education group. Uses a nested gridspec so the heatmap keeps room for
    its colorbar/labels while the three distribution panels sit closer
    together than the default uniform spacing would allow."""
    set_pnas_style()
    folds = sorted(folds, key=lambda r: r['held_out_level'])

    fig = plt.figure(figsize=(PNAS_TWO_COL * 1.4, 2.6))
    outer = fig.add_gridspec(1, 2, width_ratios=[1, 3], wspace=0.45)
    ax_heat = fig.add_subplot(outer[0])
    inner = outer[1].subgridspec(1, 3, wspace=0.25)
    dist_axes = [fig.add_subplot(inner[i]) for i in range(3)]
    axes = [ax_heat] + dist_axes

    im = _draw_heatmap_ax(axes[0], df, best, betas, diets)
    fig.colorbar(im, ax=axes[0], label='Summed KS', fraction=0.046, pad=0.04)

    handles, labels = None, None
    for ax, fold in zip(axes[1:], folds):
        handles, labels = _draw_logo_ax(ax, fold, network_type=network_type, healthy_food=healthy_food)
        ax.set_ylabel('')

    axes[1].set_ylabel('Frequency')
    fig.subplots_adjust(left=0.07, right=0.98, top=0.85, bottom=0.3)
    # Center the legend under the middle distribution panel (Middle education)
    # rather than under the whole figure, now that layout is finalized.
    mid_pos = dist_axes[1].get_position()
    mid_x = (mid_pos.x0 + mid_pos.x1) / 2
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False,
               bbox_to_anchor=(mid_x, 0))
    plt.savefig(f'{results_dir}/combined_sweep_logo.pdf', bbox_inches='tight', pad_inches=0.15)
    plt.savefig(f'{results_dir}/combined_sweep_logo.png', dpi=300, bbox_inches='tight', pad_inches=0.15)
    plt.close()


def replot(results_dir):
    """Regenerate combined_sweep_logo/logo_distribution_comparison from an
    existing results directory — no grid resimulation (only the 3 cheap
    per-fold representative runs inside _draw_logo_ax, which are seeded and
    deterministic). network_type/healthy_food are read back from the saved
    grid CSV so a non-default combination (e.g. from robustness_table.py)
    replots with the topology/food-env it was actually run with."""
    grid = pd.read_csv(f'{results_dir}/beta_diet_sweep_grid.csv')
    out_df = pd.read_csv(f'{results_dir}/beta_diet_sweep_results.csv')
    rows = out_df.to_dict('records')
    betas = sorted(grid['beta'].unique())
    diets = sorted(grid['diet_feedback'].unique())
    best_overall = grid.loc[grid['ks_total_mean'].idxmin()]

    network_type = grid['network_type'].iloc[0] if 'network_type' in grid.columns else 'homophily'
    healthy_food = grid['healthy_food'].iloc[0] if 'healthy_food' in grid.columns else None
    healthy_food = None if pd.isna(healthy_food) else float(healthy_food)

    _plot_logo_comparison(rows, results_dir, network_type=network_type, healthy_food=healthy_food)
    _plot_combined(grid, best_overall, rows, betas, diets, results_dir,
                   network_type=network_type, healthy_food=healthy_food)
    print(f"Replotted. Results in {results_dir}/")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        replot(sys.argv[1])
    else:
        run_logo_sweep()
