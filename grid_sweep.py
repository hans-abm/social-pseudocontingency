"""
2-D grid sweep: food environment (healthy_food) x social network (fraction)

Axes
----
healthy_food : P(H patch) applied uniformly across all education groups,
               removing the stratified food environment gradient.
fraction     : fraction of eligible low-ed agents targeted by the social
               network intervention (ignored when intervention_type='none').

Output: mean ht_belief and BMI gap at step 200.

File structure
--------------
calibrated.csv   : N runs of the calibrated model (stratified food env, homophily,
                   no intervention) → baseline_ht and baseline_gap.
interventions.csv: 4 types x 11 hf x 11 fr x N runs → all intervention data.
"""

import multiprocessing as mp
import os
from time import strftime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from vector_model_feedback import LearningModel
from helper import set_pnas_style, PNAS_TWO_COL

# ---------------------------------------------------------------------------
# Configuration

N_STEPS   = 200
N_RUNS    = 20
SEED_BASE = 0
BETA           = 6
DIET_FEEDBACK  = 0.25  # calibrated jointly with BETA via beta_diet_sweep.py

HEALTHY_FOOD_VALUES = list(np.round(np.linspace(0.0, 1.0, 11), 2))
FRACTION_VALUES     = list(np.round(np.linspace(0.0, 1.0, 11), 2))
INTERVENTION_TYPES  = ['alteration', 'segmentation', 'individual', 'induction']
INTERVENTION_LABELS = ['Alteration', 'Segmentation', 'Individual', 'Induction']

BMI_THRESHOLD = 25.0  # BMI cutoff used to find the P(H) crossing point per education group

# ---------------------------------------------------------------------------
# Data collection

def _run_calibrated(n_runs=N_RUNS, beta=BETA, diet_feedback=DIET_FEEDBACK):
    """Run social network interventions on the calibrated model (stratified food env,
    homophily). Covers all intervention types × all fraction values. fraction=0 rows
    are the true baseline; fraction>0 rows give the isolated social network effect."""
    rows = []
    for itype in INTERVENTION_TYPES:
        for fr in FRACTION_VALUES:
            for seed in range(n_runs):
                m = LearningModel(
                    beta=beta,
                    diet_feedback=diet_feedback,
                    env_type='education',
                    intervention_type=itype,
                    fraction=float(fr),
                    seed=seed,
                )
                for _ in range(N_STEPS):
                    m.step()
                m.datacollector.collect()
                df = m.datacollector.get_agent_vars_dataframe()
                bmi_by_ed = df.groupby('ed')['BMI'].mean()
                rows.append({
                    'intervention_type': itype,
                    'fraction': float(fr),
                    'run_id': seed,
                    'diet_feedback': diet_feedback,
                    'ht_mean': float(df['ht'].mean()),
                    'bmi_low': float(bmi_by_ed[1]),
                    'bmi_mid': float(bmi_by_ed[2]),
                    'bmi_high': float(bmi_by_ed[3]),
                    'bmi_gap': float(bmi_by_ed[1] - bmi_by_ed[3]),
                })
    return pd.DataFrame(rows)


def _run_one(args):
    """Single intervention run for the 2-D grid sweep."""
    intervention_type, healthy_food, fraction, seed, beta, diet_feedback = args
    m = LearningModel(
        beta=beta,
        diet_feedback=diet_feedback,
        env_type='education',
        healthy_food=float(healthy_food),
        intervention_type=intervention_type,
        fraction=float(fraction),
        seed=seed,
    )
    for _ in range(N_STEPS):
        m.step()
    m.datacollector.collect()
    df = m.datacollector.get_agent_vars_dataframe()
    bmi_by_ed = df.groupby('ed')['BMI'].mean()
    return {
        'intervention_type': intervention_type,
        'healthy_food': float(healthy_food),
        'fraction': float(fraction),
        'run_id': seed,
        'diet_feedback': diet_feedback,
        'ht_mean': float(df['ht'].mean()),
        'bmi_low': float(bmi_by_ed[1]),
        'bmi_mid': float(bmi_by_ed[2]),
        'bmi_high': float(bmi_by_ed[3]),
        'bmi_gap': float(bmi_by_ed[1] - bmi_by_ed[3]),
    }


# ---------------------------------------------------------------------------
# Plotting

def _plot_combined_interventions(summary, cal, baseline_ht, baseline_gap, out_dir):
    set_pnas_style()
    colors = [plt.cm.coolwarm(v) for v in [0.1, 0.35, 0.65, 0.9]]

    food_env = (summary[summary['fraction'] == 0.0]
                .groupby('healthy_food')[['ht_mean', 'bmi_gap']].mean()
                .reset_index()
                .sort_values('healthy_food'))

    cal_summary = (cal.groupby(['intervention_type', 'fraction'])[['ht_mean', 'bmi_gap']]
                   .mean().reset_index())

    fig, axes = plt.subplots(1, 2, figsize=(PNAS_TWO_COL, 2.4), constrained_layout=True)

    # Left: health-taste belief (delta from calibrated model)
    axes[0].plot(food_env['healthy_food'], food_env['ht_mean'] - baseline_ht,
                 color='#888888', linewidth=1.5, label='Food environment')
    for itype, label, color in zip(INTERVENTION_TYPES, INTERVENTION_LABELS, colors):
        sn = cal_summary[cal_summary['intervention_type'] == itype].sort_values('fraction')
        axes[0].plot(sn['fraction'], sn['ht_mean'] - baseline_ht,
                     color=color, linewidth=1.5, label=label)
    axes[0].set_xlabel('Intervention strength')
    axes[0].set_ylabel(r'$\Delta$ health-taste belief')
    axes[0].set_ylim(-0.15, 0.3)

    # Right: BMI gap
    axes[1].plot(food_env['healthy_food'], food_env['bmi_gap'] - baseline_gap,
                 color='#888888', linewidth=1.5, label='Food environment')
    for itype, label, color in zip(INTERVENTION_TYPES, INTERVENTION_LABELS, colors):
        sn = cal_summary[cal_summary['intervention_type'] == itype].sort_values('fraction')
        axes[1].plot(sn['fraction'], sn['bmi_gap'] - baseline_gap,
                     color=color, linewidth=1.5, label=label)
    axes[1].set_xlabel('Intervention strength')
    axes[1].set_ylabel(r'$\Delta$ BMI gap')
    axes[1].set_ylim(-0.3, 0.1)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc='center left',
               bbox_to_anchor=(1.0, 0.5), fontsize=12)

    for ext in ('pdf', 'png'):
        path = os.path.join(out_dir, f'grid_sweep_combined.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print(f"Saved {path}")
    plt.close()


# ---------------------------------------------------------------------------
# Threshold analysis

def _bmi_threshold_crossing(summary, threshold, out_dir, save=True):
    """For each education group, find the lowest food-environment level P(H)
    (fraction=0, i.e. no social network intervention) at which mean BMI first
    drops below `threshold`."""
    food_only = (summary[summary['fraction'] == 0.0]
                 .groupby('healthy_food')[['bmi_low', 'bmi_mid', 'bmi_high']]
                 .mean()
                 .sort_index())

    print(f"\n=== BMI by education group vs P(H) food environment (threshold={threshold}) ===")
    print(food_only)

    rows = []
    for ed_label, col in [('low', 'bmi_low'), ('mid', 'bmi_mid'), ('high', 'bmi_high')]:
        below = food_only[food_only[col] < threshold]
        hf_cross = float(below.index.min()) if not below.empty else None
        rows.append({'ed': ed_label, 'threshold': threshold, 'healthy_food_crossing': hf_cross})
        print(f"{ed_label:>5}: BMI drops below {threshold} at P(H) >= {hf_cross}")

    out = pd.DataFrame(rows)
    if save:
        out.to_csv(os.path.join(out_dir, 'bmi_threshold_crossing.csv'), index=False)
    return out


def _plot_bmi_vs_healthy_food(summary, threshold, out_dir):
    """Single-panel line plot: mean BMI vs P_H^F for low/mid/high education,
    isolating the pure food-environment effect. Recomputed directly from the
    fraction=0 rows only (no social-network intervention) — independent of
    `_bmi_threshold_crossing`'s CSV output."""
    set_pnas_style()

    food_only = (summary[summary['fraction'] == 0.0]
                 .groupby('healthy_food')[['bmi_low', 'bmi_mid', 'bmi_high']]
                 .mean()
                 .sort_index())

    ed_groups = [('low', 'bmi_low', 'Low'),
                 ('mid', 'bmi_mid', 'Middle'),
                 ('high', 'bmi_high', 'High')]
    colors = [plt.cm.coolwarm(0.85), '#555555', plt.cm.coolwarm(0.15)]

    # Linearly interpolate the exact P_H^F where the curve crosses `threshold`
    # (rather than snapping to the nearest sampled healthy_food grid point).
    crossing = {}
    for ed_label, col, _ in ed_groups:
        hf_arr, bmi_arr = food_only.index.values, food_only[col].values
        if bmi_arr.min() < threshold < bmi_arr.max():
            order = np.argsort(bmi_arr)
            crossing[ed_label] = float(np.interp(threshold, bmi_arr[order], hf_arr[order]))
        else:
            crossing[ed_label] = None

    label_offsets = {'mid': (-15, 10), 'high': (-15, -17)}

    fig, ax = plt.subplots(figsize=(PNAS_TWO_COL * 0.6, 2.8), constrained_layout=True)
    for (ed_label, col, legend_label), color in zip(ed_groups, colors):
        ax.plot(food_only.index, food_only[col], color=color, linewidth=1.5,
                label=legend_label)
        hf_cross = crossing[ed_label]
        if ed_label != 'low' and hf_cross is not None:
            ax.plot(hf_cross, threshold, 'o', color=color, markersize=4,
                    markeredgecolor='black', markeredgewidth=0.6)
            ax.annotate(f'$P^F_H$={hf_cross:.2f}', xy=(hf_cross, threshold),
                        xytext=label_offsets[ed_label], textcoords='offset points',
                        color='black', fontsize=9)

    ax.axhline(threshold, color='k', linewidth=0.8, linestyle='--')
    ax.set_xlabel(r'$P^F_H$')
    ax.set_ylabel('BMI')
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.legend(frameon=False, loc='center left', bbox_to_anchor=(1.0, 0.5))

    for ext in ('pdf', 'png'):
        path = os.path.join(out_dir, f'grid_sweep_bmi_vs_healthy_food.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print(f"Saved {path}")
    plt.close()


def _plot_bmi_reduction_by_intervention(cal, summary, out_dir):
    """Dumbbell plot: BMI at fraction=0 / calibrated food environment (open
    circle) vs at each intervention's optimum (filled circle). Social-network
    columns use the calibrated model; the food-environment column uses the
    grid sweep's fraction=0 slice (network unchanged, only P_H^F varied);
    the combined "+ Food" columns jointly optimize P_H^F and fraction
    together (grid sweep), and are annotated with the synergy — the combined
    reduction minus the sum of the two individual reductions. Negative
    synergy means the combination beats the sum of its parts; positive means
    the effects partly cancel."""
    set_pnas_style()

    cal_summary = (cal.groupby(['intervention_type', 'fraction'])
                   [['bmi_low', 'bmi_mid', 'bmi_high']].mean().reset_index())
    food_only = (summary[summary['fraction'] == 0.0]
                 .groupby('healthy_food')[['bmi_low', 'bmi_mid', 'bmi_high']]
                 .mean().sort_index())
    baseline = cal_summary[cal_summary['fraction'] == 0.0].iloc[0]

    categories = (INTERVENTION_LABELS + ['Food environment']
                  + [f'{lbl} + Food' for lbl in INTERVENTION_LABELS])
    ed_groups = [('low', 'bmi_low', 'Low'),
                 ('mid', 'bmi_mid', 'Middle'),
                 ('high', 'bmi_high', 'High')]
    colors = [plt.cm.coolwarm(0.85), '#555555', plt.cm.coolwarm(0.15)]
    x_offsets = [-0.2, 0.0, 0.2]

    fig, ax = plt.subplots(figsize=(PNAS_TWO_COL * 1.5, 3.0), constrained_layout=True)

    def _dumbbell(x, baseline_bmi, opt_bmi, color, legend_label=None, label_dy=0):
        ax.plot([x, x], [baseline_bmi, opt_bmi], color=color, linewidth=1.2, zorder=1)
        ax.plot(x, baseline_bmi, 'o', markerfacecolor='white',
                markeredgecolor=color, markeredgewidth=1.2, markersize=5, zorder=2)
        ax.plot(x, opt_bmi, 'o', color=color, markersize=5, zorder=2, label=legend_label)
        ax.annotate(f'{opt_bmi - baseline_bmi:+.2f}', xy=(x, opt_bmi),
                    xytext=(0, -9 - label_dy), textcoords='offset points', ha='center',
                    va='top', fontsize=7, color=color)

    network_reduction = {}
    for i, itype in enumerate(INTERVENTION_TYPES):
        sub = cal_summary[cal_summary['intervention_type'] == itype].sort_values('fraction')
        for (_, col, legend_label), color, off in zip(ed_groups, colors, x_offsets):
            baseline_bmi = baseline[col]
            opt_bmi = sub[col].min()
            network_reduction[itype, col] = opt_bmi - baseline_bmi
            _dumbbell(i + off, baseline_bmi, opt_bmi, color, legend_label if i == 0 else None)

    # Food-environment column: same calibrated baseline (fraction=0), but the
    # "optimum" endpoint comes from varying P_H^F alone (network unchanged).
    i = len(INTERVENTION_TYPES)
    food_reduction = {}
    for (_, col, _), color, off in zip(ed_groups, colors, x_offsets):
        baseline_bmi = baseline[col]
        opt_bmi = food_only[col].min()
        food_reduction[col] = opt_bmi - baseline_bmi
        _dumbbell(i + off, baseline_bmi, opt_bmi, color)

    # Combined "+ Food" columns: jointly optimize P_H^F and fraction together
    # (grid sweep), annotated with the synergy vs. the additive sum.
    for j, itype in enumerate(INTERVENTION_TYPES):
        i = len(INTERVENTION_TYPES) + 1 + j
        grid_sub = summary[summary['intervention_type'] == itype]
        for k, ((_, col, _), color, off) in enumerate(zip(ed_groups, colors, x_offsets)):
            x = i + off
            baseline_bmi = baseline[col]
            opt_bmi = grid_sub[col].min()
            label_dy = 5 if (col == 'bmi_mid' and itype in ('segmentation', 'individual')) else 0
            _dumbbell(x, baseline_bmi, opt_bmi, color, label_dy=label_dy)
            synergy = (opt_bmi - baseline_bmi) - (network_reduction[itype, col] + food_reduction[col])
            # Stack the 3 synergy labels above the shared baseline point, out
            # of the way of the dumbbells and the reduction annotations.
            ax.annotate(f'syn {synergy:+.2f}', xy=(i, baseline['bmi_low']),
                        xytext=(0, 10 + 9 * k), textcoords='offset points',
                        ha='center', fontsize=8, color=color)

    ax.axvline(len(INTERVENTION_TYPES) + 0.5, color='#cccccc', linewidth=0.8, linestyle=':')
    ax.set_xticks(range(len(categories)))
    ax.set_xticklabels(categories, rotation=20, ha='right')
    ax.set_xlim(-0.6, len(categories) - 0.4)
    ymin, _ = ax.get_ylim()
    ax.set_ylim(ymin - 0.6, baseline['bmi_low'] + 1.0)
    ax.set_ylabel('BMI')

    marker_handles = [
        Line2D([0], [0], marker='o', linestyle='', markerfacecolor='white',
               markeredgecolor='black', markeredgewidth=1.2, markersize=5,
               label='Baseline'),
        Line2D([0], [0], marker='o', linestyle='', color='black', markersize=5,
               label='Optimum fraction'),
    ]
    ed_handles, ed_labels = ax.get_legend_handles_labels()
    ax.legend(handles=ed_handles + marker_handles, labels=ed_labels + ['Baseline', 'Intervention'],
              frameon=False, loc='center left', bbox_to_anchor=(1.0, 0.5))

    for ext in ('pdf', 'png'):
        path = os.path.join(out_dir, f'grid_sweep_bmi_reduction_by_intervention.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print(f"Saved {path}")
    plt.close()


# ---------------------------------------------------------------------------
# Main

def main():
    out_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        'results', f'grid_sweep_{strftime("%y%m%d_%H%M%S")}',
    )
    os.makedirs(out_dir, exist_ok=True)

    print("Running calibrated model…")
    cal = _run_calibrated()
    cal.to_csv(os.path.join(out_dir, 'calibrated.csv'), index=False)
    base = cal[cal['fraction'] == 0.0]
    baseline_ht  = float(base['ht_mean'].mean())
    baseline_gap = float(base['bmi_gap'].mean())

    tasks = [
        (itype, hf, fr, SEED_BASE + run_id, BETA, DIET_FEEDBACK)
        for itype in INTERVENTION_TYPES
        for hf in HEALTHY_FOOD_VALUES
        for fr in FRACTION_VALUES
        for run_id in range(N_RUNS)
    ]
    print(f"Running {len(tasks)} intervention evaluations…")
    with mp.Pool() as pool:
        rows = pool.map(_run_one, tasks)

    raw = pd.DataFrame(rows)
    raw.to_csv(os.path.join(out_dir, 'interventions.csv'), index=False)

    summary = (
        raw.groupby(['intervention_type', 'healthy_food', 'fraction'])
        [['ht_mean', 'bmi_low', 'bmi_mid', 'bmi_high', 'bmi_gap']]
        .mean()
        .reset_index()
    )
    print(f"Saved CSVs to {out_dir}")

    _bmi_threshold_crossing(summary, BMI_THRESHOLD, out_dir)
    _plot_bmi_vs_healthy_food(summary, BMI_THRESHOLD, out_dir)
    _plot_bmi_reduction_by_intervention(cal, summary, out_dir)
    _plot_combined_interventions(summary, cal, baseline_ht, baseline_gap, out_dir)  # appendix only


def replot(results_dir):
    """Regenerate plots from an existing results directory."""
    cal = pd.read_csv(os.path.join(results_dir, 'calibrated.csv'))
    base = cal[cal['fraction'] == 0.0]
    baseline_ht  = float(base['ht_mean'].mean())
    baseline_gap = float(base['bmi_gap'].mean())

    raw = pd.read_csv(os.path.join(results_dir, 'interventions.csv'))
    summary = (
        raw.groupby(['intervention_type', 'healthy_food', 'fraction'])
        [['ht_mean', 'bmi_low', 'bmi_mid', 'bmi_high', 'bmi_gap']]
        .mean()
        .reset_index()
    )

    _bmi_threshold_crossing(summary, BMI_THRESHOLD, results_dir)
    _plot_bmi_vs_healthy_food(summary, BMI_THRESHOLD, results_dir)
    _plot_combined_interventions(summary, cal, baseline_ht, baseline_gap, results_dir)  # appendix only
    _plot_bmi_reduction_by_intervention(cal, summary, results_dir)


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        replot(sys.argv[1])
    else:
        #main()
        replot('/Users/jiri/Code/ABM/health-taste-belief/paper_2/results/grid_sweep_260731_174422')