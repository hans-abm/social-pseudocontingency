"""
Structural-uncertainty analysis of `diet_feedback`.

paper_2/beta_diet_sweep.py found beta pinned to 6.0 across every calibration
run, but diet_feedback sits in a fairly flat region of the fit (many values
explain the static empirical belief distribution about equally well). This
script:

1. Refines the diet_feedback-only calibration at fixed beta=6.0 (finer grid,
   more runs/cell) to characterize that flat region properly.
2. Selects a "low KS" band — diet_feedback values within a relative tolerance
   of the best summed-KS fit.
3. Reruns paper_2/grid_sweep.py's full intervention analysis at several
   representative points spanning that band, and reports/plots RANGES
   (min-max) of intervention effect sizes and P_H^F threshold-crossings,
   instead of a single point estimate — showing how much the paper's
   intervention conclusions actually depend on the unresolved feedback
   strength.
"""

import os
from time import strftime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import multiprocessing as mp

from calibration import _sweep_grid, _make_grid, _draw_heatmap_ax, _draw_logo_ax
from grid_sweep import (
    _run_calibrated, _run_one, _bmi_threshold_crossing,
    BETA, N_RUNS, HEALTHY_FOOD_VALUES, FRACTION_VALUES,
    INTERVENTION_TYPES, INTERVENTION_LABELS, BMI_THRESHOLD, SEED_BASE,
)
from resilience import _draw_resilience_ax, N_STEPS_PRE, N_STEPS_SHOCK, N_STEPS_RECOVER
from helper import set_pnas_style, PNAS_TWO_COL

# ---------------------------------------------------------------------------
# Configuration

DIET_MIN, DIET_MAX, DIET_STEP = 0.0, 0.5, 0.02
CALIBRATION_NUM_RUNS = 100
BAND_TOLERANCE = 1.05  # within 5% of the best summed-KS
N_BAND_POINTS = 5
SWEEP_N_RUNS = N_RUNS  # 20 — matches grid_sweep.py's existing fidelity

ED_COLS = [('low', 'bmi_low', 'Low'), ('mid', 'bmi_mid', 'Middle'), ('high', 'bmi_high', 'High')]

# ---------------------------------------------------------------------------
# Stage 1: refined diet_feedback-only calibration


def run_calibration(out_dir):
    diets = _make_grid(DIET_MIN, DIET_MAX, DIET_STEP)
    print(f"Stage 1: calibrating diet_feedback at beta={BETA}, "
          f"{diets[0]}..{diets[-1]} (step {DIET_STEP}), {CALIBRATION_NUM_RUNS} runs/cell "
          f"({len(diets)} points)")
    grid = _sweep_grid([float(BETA)], diets, CALIBRATION_NUM_RUNS)
    grid.to_csv(os.path.join(out_dir, 'diet_only_grid.csv'), index=False)
    print(f"Saved {out_dir}/diet_only_grid.csv")
    return grid


# ---------------------------------------------------------------------------
# Stage 2: band selection


def select_band(grid, tolerance=BAND_TOLERANCE):
    best = grid.loc[grid['ks_total_mean'].idxmin()]
    band = grid[grid['ks_total_mean'] <= best['ks_total_mean'] * tolerance].sort_values('diet_feedback')
    print(f"Stage 2: best diet_feedback={best['diet_feedback']:.3f} "
          f"(ks_total_mean={best['ks_total_mean']:.4f}); band (within "
          f"{(tolerance - 1) * 100:.0f}% of best): "
          f"[{band['diet_feedback'].min():.3f}, {band['diet_feedback'].max():.3f}] ({len(band)} points)")
    return band, best


def select_representative_points(band, best, n_points=N_BAND_POINTS):
    """Pick up to n_points diet_feedback values spanning the band: min, max,
    best/argmin, plus evenly-spaced intermediates."""
    lo, hi = float(band['diet_feedback'].min()), float(band['diet_feedback'].max())
    best_val = float(best['diet_feedback'])
    points = {round(lo, 3), round(hi, 3), round(best_val, 3)}
    if n_points > len(points):
        for v in np.linspace(lo, hi, n_points):
            if len(points) >= n_points:
                break
            points.add(round(float(v), 3))
    return sorted(points)


def _draw_flatness_ax(ax, grid, band, best):
    """Draw the kappa-only summed-KS flatness curve (with SEM band and the
    selected low-KS band/best-kappa markers) onto an existing axis."""
    sem = grid['ks_total_std'] / np.sqrt(CALIBRATION_NUM_RUNS)
    ax.plot(grid['diet_feedback'], grid['ks_total_mean'], color='#1f77b4', linewidth=1.5)
    ax.fill_between(grid['diet_feedback'], grid['ks_total_mean'] - sem, grid['ks_total_mean'] + sem,
                     color='#1f77b4', alpha=0.2)
    ax.axvspan(band['diet_feedback'].min(), band['diet_feedback'].max(), color='#d62728', alpha=0.1)
    ax.axvline(best['diet_feedback'], color='#d62728', linestyle='dashed', linewidth=1.2)
    ymin, ymax = ax.get_ylim()
    ax.annotate(rf'$\kappa={best["diet_feedback"]:.2f}$',
                xy=(best['diet_feedback'], (ymin + ymax) / 2),
                xytext=(10, 0), textcoords='offset points',
                color='#d62728', fontsize=12, va='center')
    ax.set_xlabel(r'$\kappa$')
    ax.set_ylabel('Summed KS')


def plot_flatness(grid, band, best, out_dir):
    set_pnas_style()
    fig, ax = plt.subplots(figsize=(PNAS_TWO_COL * 0.6, 3.2))
    _draw_flatness_ax(ax, grid, band, best)
    for ext in ('pdf', 'png'):
        path = os.path.join(out_dir, f'diet_feedback_flatness.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print(f"Saved {path}")
    plt.close()


def plot_calibration_summary(logo_dir, band_dir, out_dir=None):
    """3-panel calibration figure combining calibration.py's LOGO sweep
    (`logo_dir`) with this script's finer kappa-only Stage 1/2 sweep
    (`band_dir`): (a) the joint (beta, kappa) heatmap and (c) the three
    held-out belief-distribution panels both come from `logo_dir`; (b) is the
    finer kappa-only flatness curve from `band_dir` that motivated selecting
    a kappa band instead of a single point. No resimulation beyond the 3
    cheap, seeded representative runs inside `_draw_logo_ax`."""
    set_pnas_style()
    out_dir = out_dir or band_dir

    logo_grid = pd.read_csv(os.path.join(logo_dir, 'beta_diet_sweep_grid.csv'))
    logo_results = pd.read_csv(os.path.join(logo_dir, 'beta_diet_sweep_results.csv'))
    folds = sorted(logo_results.to_dict('records'), key=lambda r: r['held_out_level'])
    betas = sorted(logo_grid['beta'].unique())
    diets = sorted(logo_grid['diet_feedback'].unique())
    logo_best = logo_grid.loc[logo_grid['ks_total_mean'].idxmin()]
    network_type = logo_grid['network_type'].iloc[0] if 'network_type' in logo_grid.columns else 'homophily'
    healthy_food = logo_grid['healthy_food'].iloc[0] if 'healthy_food' in logo_grid.columns else None
    healthy_food = None if pd.isna(healthy_food) else float(healthy_food)

    flat_grid = pd.read_csv(os.path.join(band_dir, 'diet_only_grid.csv'))
    flat_band = pd.read_csv(os.path.join(band_dir, 'diet_feedback_band.csv'))
    flat_best = flat_grid.loc[flat_grid['ks_total_mean'].idxmin()]

    fig = plt.figure(figsize=(PNAS_TWO_COL * 1.4, 5.4))
    outer = fig.add_gridspec(2, 1, height_ratios=[1, 1], hspace=0.55)
    top = outer[0].subgridspec(1, 2, width_ratios=[1, 1.6], wspace=0.4)
    ax_heat = fig.add_subplot(top[0])
    ax_flat = fig.add_subplot(top[1])
    bottom = outer[1].subgridspec(1, 3, wspace=0.25)
    dist_axes = [fig.add_subplot(bottom[i]) for i in range(3)]

    im = _draw_heatmap_ax(ax_heat, logo_grid, logo_best, betas, diets, cmap='coolwarm')
    fig.colorbar(im, ax=ax_heat, label='Summed KS', fraction=0.046, pad=0.04)

    _draw_flatness_ax(ax_flat, flat_grid, flat_band, flat_best)

    handles, labels = None, None
    for ax, fold in zip(dist_axes, folds):
        handles, labels = _draw_logo_ax(ax, fold, network_type=network_type, healthy_food=healthy_food,
                                         annotate_frameon=False)
        ax.set_ylabel('')
    dist_axes[0].set_ylabel('Frequency')

    fig.subplots_adjust(top=0.92, bottom=0.22)
    mid_pos = dist_axes[1].get_position()
    mid_x = (mid_pos.x0 + mid_pos.x1) / 2
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False,
               bbox_to_anchor=(mid_x, 0.06))

    label_kwargs = dict(fontsize=14, fontweight='bold', ha='left', va='bottom')
    ax_heat.text(-0.15, 1.02, 'a', transform=ax_heat.transAxes, **label_kwargs)
    ax_flat.text(-0.1, 1.02, 'b', transform=ax_flat.transAxes, **label_kwargs)
    dist_axes[0].text(-0.25, 1.02, 'c', transform=dist_axes[0].transAxes, **label_kwargs)

    for ext in ('pdf', 'png'):
        path = os.path.join(out_dir, f'calibration_summary.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print(f"Saved {path}")
    plt.close()


# ---------------------------------------------------------------------------
# Stage 3: multi-point intervention sweep


def _run_point(diet_feedback, n_runs=SWEEP_N_RUNS):
    """Run the full calibrated+intervention grid at one diet_feedback value
    (beta fixed at BETA). Mirrors grid_sweep.main()'s structure."""
    print(f"  running diet_feedback={diet_feedback:.3f} …")
    cal = _run_calibrated(n_runs=n_runs, beta=BETA, diet_feedback=diet_feedback)

    tasks = [
        (itype, hf, fr, SEED_BASE + run_id, BETA, diet_feedback)
        for itype in INTERVENTION_TYPES
        for hf in HEALTHY_FOOD_VALUES
        for fr in FRACTION_VALUES
        for run_id in range(n_runs)
    ]
    with mp.Pool() as pool:
        rows = pool.map(_run_one, tasks)
    raw = pd.DataFrame(rows)
    print(f"  done diet_feedback={diet_feedback:.3f}")
    return cal, raw


def run_multi_point_sweep(points, out_dir, n_runs=SWEEP_N_RUNS):
    print(f"Stage 3: running full intervention grid at {len(points)} points: {points}")
    cal_list, raw_list = [], []
    for dfb in points:
        cal, raw = _run_point(dfb, n_runs=n_runs)
        cal_list.append(cal)
        raw_list.append(raw)

    cal_all = pd.concat(cal_list, ignore_index=True)
    raw_all = pd.concat(raw_list, ignore_index=True)
    cal_all.to_csv(os.path.join(out_dir, 'calibrated.csv'), index=False)
    raw_all.to_csv(os.path.join(out_dir, 'interventions.csv'), index=False)
    print(f"Saved {out_dir}/calibrated.csv, {out_dir}/interventions.csv")

    summary_all = (
        raw_all.groupby(['intervention_type', 'healthy_food', 'fraction', 'diet_feedback'])
        [['ht_mean', 'bmi_low', 'bmi_mid', 'bmi_high', 'bmi_gap']]
        .mean()
        .reset_index()
    )
    return cal_all, raw_all, summary_all


def band_threshold_crossing(summary_all, points, threshold, out_dir):
    rows = []
    for dfb in points:
        summary_pt = summary_all[summary_all['diet_feedback'] == dfb]
        cross = _bmi_threshold_crossing(summary_pt, threshold, out_dir, save=False)
        cross['diet_feedback'] = dfb
        rows.append(cross)
    all_cross = pd.concat(rows, ignore_index=True)

    agg = (all_cross.groupby('ed')['healthy_food_crossing']
           .agg(['min', 'max'])
           .reset_index()
           .rename(columns={'min': 'healthy_food_crossing_min', 'max': 'healthy_food_crossing_max'}))
    out_path = os.path.join(out_dir, 'band_bmi_threshold_crossing.csv')
    agg.to_csv(out_path, index=False)
    print(f"Saved {out_path}")
    print(agg.to_string(index=False))
    return agg


# ---------------------------------------------------------------------------
# Plotting: envelopes across the band


def _interp_crossing(hf_arr, bmi_arr, threshold):
    """Linearly interpolate the exact P_H^F where the curve crosses `threshold`
    (mirrors grid_sweep._plot_bmi_vs_healthy_food), rather than snapping to the
    nearest sampled healthy_food grid point."""
    if bmi_arr.min() < threshold < bmi_arr.max():
        order = np.argsort(bmi_arr)
        return float(np.interp(threshold, bmi_arr[order], hf_arr[order]))
    return None


def _draw_band_bmi_vs_healthy_food_ax(ax, summary_all, best_diet_feedback, threshold, draw_legend=True,
                                       annotate_fontsize=8):
    """Draw the band_bmi_vs_healthy_food panel onto an existing axis: each
    education group's line is the best-point estimate with a shaded min-max
    envelope across the representative diet_feedback points, and the
    threshold-crossing marker gets a point estimate (at the best point) plus
    a [min, max] range whisker across the same points. Set `draw_legend=False`
    to skip drawing this panel's own Low/Middle/High legend, e.g. when a
    neighboring panel already shows one using the same colors."""
    food_all = (summary_all[summary_all['fraction'] == 0.0]
                .groupby(['diet_feedback', 'healthy_food'])[['bmi_low', 'bmi_mid', 'bmi_high']]
                .mean()
                .reset_index())

    best_line = (food_all[food_all['diet_feedback'] == best_diet_feedback]
                 .set_index('healthy_food')
                 .sort_index())
    envelope = food_all.groupby('healthy_food')[['bmi_low', 'bmi_mid', 'bmi_high']].agg(['min', 'max'])

    # Per-diet_feedback-point interpolated crossing, so we get both a point
    # estimate (at the best point) and a [min, max] range across the band.
    crossings = {col: {} for _, col, _ in ED_COLS}
    for dfb, grp in food_all.groupby('diet_feedback'):
        grp = grp.sort_values('healthy_food')
        for _, col, _ in ED_COLS:
            c = _interp_crossing(grp['healthy_food'].values, grp[col].values, threshold)
            if c is not None:
                crossings[col][dfb] = c

    colors = [plt.cm.coolwarm(0.85), '#555555', plt.cm.coolwarm(0.15)]
    label_offsets = {'mid': (50, 22), 'high': (18, -17)}
    label_ha = {'mid': 'right', 'high': 'right'}

    for (ed_label, col, legend_label), color in zip(ED_COLS, colors):
        ax.plot(best_line.index, best_line[col], color=color, linewidth=1.5, label=legend_label)
        ax.fill_between(envelope.index, envelope[(col, 'min')], envelope[(col, 'max')],
                         color=color, alpha=0.15)

        col_crossings = crossings[col]
        if ed_label != 'low' and best_diet_feedback in col_crossings:
            hf_best = col_crossings[best_diet_feedback]
            hf_min = min(col_crossings.values())
            hf_max = max(col_crossings.values())
            ax.plot([hf_min, hf_max], [threshold, threshold], color=color,
                     linewidth=3.0, alpha=0.35, zorder=1)
            ax.plot(hf_best, threshold, 'o', color=color, markersize=4,
                    markeredgecolor='black', markeredgewidth=0.6, zorder=2)
            ax.annotate(f'$P^F_H$={hf_best:.2f} [{hf_min:.2f}, {hf_max:.2f}]',
                        xy=(hf_best, threshold), xytext=label_offsets[ed_label],
                        textcoords='offset points', color='black', fontsize=annotate_fontsize,
                        ha=label_ha[ed_label])

    ax.axhline(threshold, color='k', linewidth=0.8, linestyle='--')
    ax.set_xlabel(r'$P^F_H$')
    ax.set_ylabel('BMI')
    ax.set_xticks([0.0, 0.5, 1.0])
    if draw_legend:
        ax.legend(frameon=False, loc='center left', bbox_to_anchor=(1.0, 0.5))


def plot_band_bmi_vs_healthy_food(summary_all, best_diet_feedback, threshold, out_dir):
    """Standalone save wrapper around _draw_band_bmi_vs_healthy_food_ax."""
    set_pnas_style()
    fig, ax = plt.subplots(figsize=(PNAS_TWO_COL * 0.6, 2.8), constrained_layout=True)
    _draw_band_bmi_vs_healthy_food_ax(ax, summary_all, best_diet_feedback, threshold)
    for ext in ('pdf', 'png'):
        path = os.path.join(out_dir, f'band_bmi_vs_healthy_food.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print(f"Saved {path}")
    plt.close()


def _draw_band_bmi_reduction_by_intervention_ax(ax, cal_all, summary_all, best_diet_feedback, points,
                                                 include_independent=True, include_combined=True,
                                                 draw_legend=True, annotate_fontsize=6.5):
    """Draw the band_bmi_reduction_by_intervention panel onto an existing
    axis: same dumbbell structure as grid_sweep._plot_bmi_reduction_by_intervention,
    but the optimum marker gets a vertical whisker spanning [min, max] of the
    optimum BMI across the representative diet_feedback points. The baseline
    stays anchored at the best point (it barely moves across the band).
    Returns (handles, labels) for this panel's Low/Middle/High + Baseline/
    Intervention legend, so a caller can reuse them elsewhere.

    `include_independent` controls the network interventions + food
    environment columns; `include_combined` controls the "+ Food" combined
    columns and their synergy annotations. Turning one off draws only the
    other half as its own standalone panel — the "independent interventions"
    half and the "combined/synergy" half are meant to be able to stand alone,
    e.g. one in the main text and one in an appendix. The synergy
    calculation always needs both halves' underlying values, so those are
    computed regardless of what's drawn. If `draw_legend` is False, the
    legend is not drawn on this axis (but is still returned), e.g. when a
    neighboring panel already shows one using the same colors."""
    cal_summary_all = (cal_all.groupby(['intervention_type', 'fraction', 'diet_feedback'])
                        [['bmi_low', 'bmi_mid', 'bmi_high']].mean().reset_index())
    food_all = (summary_all[summary_all['fraction'] == 0.0]
                .groupby(['diet_feedback', 'healthy_food'])[['bmi_low', 'bmi_mid', 'bmi_high']]
                .mean().reset_index())

    baseline_best = (cal_summary_all[(cal_summary_all['diet_feedback'] == best_diet_feedback)
                                      & (cal_summary_all['fraction'] == 0.0)].iloc[0])

    categories = []
    if include_independent:
        categories = categories + INTERVENTION_LABELS + ['Food environment']
    if include_combined:
        categories = categories + [f'{lbl} + Food' for lbl in INTERVENTION_LABELS]
    colors = [plt.cm.coolwarm(0.85), '#555555', plt.cm.coolwarm(0.15)]
    x_offsets = [-0.2, 0.0, 0.2]

    def _dumbbell(x, baseline_bmi, opt_best, opt_min, opt_max, color, legend_label=None, label_dy=0):
        ax.plot([x, x], [baseline_bmi, opt_best], color=color, linewidth=1.2, zorder=1)
        ax.plot([x, x], [opt_min, opt_max], color=color, linewidth=3.0, alpha=0.35, zorder=1)
        ax.plot(x, baseline_bmi, 'o', markerfacecolor='white',
                markeredgecolor=color, markeredgewidth=1.2, markersize=5, zorder=2)
        ax.plot(x, opt_best, 'o', color=color, markersize=5, zorder=2, label=legend_label)
        ax.annotate(f'{opt_best - baseline_bmi:+.2f}\n[{opt_min - baseline_bmi:+.2f}, {opt_max - baseline_bmi:+.2f}]',
                    xy=(x, opt_min), xytext=(0, -10 - label_dy), textcoords='offset points', ha='center',
                    va='top', fontsize=annotate_fontsize, color=color, multialignment='center')

    def _opt_stats(opt_by_dfb):
        """opt_by_dfb: {diet_feedback: optimum BMI}. Returns (best, min, max)
        where `best` is the value at the band's best/central point."""
        return opt_by_dfb[best_diet_feedback], min(opt_by_dfb.values()), max(opt_by_dfb.values())

    def _stagger_dy(opt_mins, gap=0.18, step=12):
        """Labels anchor at opt_min and grow downward. When two of the 3
        education groups' opt_min values are within `gap` BMI units of each
        other, their annotation text blocks would collide — push the lower
        one further down so each label gets its own vertical space."""
        order = sorted(range(len(opt_mins)), key=lambda idx: opt_mins[idx], reverse=True)
        dy = [0] * len(opt_mins)
        prev_y, prev_dy = None, 0
        for idx in order:
            y = opt_mins[idx]
            d = prev_dy + step if (prev_y is not None and prev_y - y < gap) else 0
            dy[idx] = d
            prev_y, prev_dy = y, d
        return dy

    # Whichever half is drawn first carries the Low/Middle/High legend labels
    # (only one half should label them, or the shared legend gets duplicates).
    label_independent = include_independent
    label_combined = include_combined and not include_independent

    # Network-only interventions (values always computed for the synergy
    # calculation below; drawn only if include_independent).
    network_reduction_range = {}
    for i, itype in enumerate(INTERVENTION_TYPES):
        stats = []
        for (_, col, legend_label), color, off in zip(ED_COLS, colors, x_offsets):
            baseline_bmi = baseline_best[col]
            opt_by_dfb = {
                dfb: cal_summary_all[(cal_summary_all['intervention_type'] == itype)
                                      & (cal_summary_all['diet_feedback'] == dfb)][col].min()
                for dfb in points
            }
            opt_best, opt_min, opt_max = _opt_stats(opt_by_dfb)
            network_reduction_range[itype, col] = (opt_min - baseline_bmi, opt_max - baseline_bmi)
            stats.append((legend_label, color, off, baseline_bmi, opt_best, opt_min, opt_max))
        if include_independent:
            dys = _stagger_dy([s[5] for s in stats])
            for k, (legend_label, color, off, baseline_bmi, opt_best, opt_min, opt_max) in enumerate(stats):
                _dumbbell(i + off, baseline_bmi, opt_best, opt_min, opt_max, color,
                          legend_label if (label_independent and i == 0) else None, label_dy=dys[k])

    # Food-environment column (same: always computed, drawn only if include_independent).
    i = len(INTERVENTION_TYPES)
    food_reduction_range = {}
    stats = []
    for (_, col, _), color, off in zip(ED_COLS, colors, x_offsets):
        baseline_bmi = baseline_best[col]
        opt_by_dfb = {dfb: food_all[food_all['diet_feedback'] == dfb][col].min() for dfb in points}
        opt_best, opt_min, opt_max = _opt_stats(opt_by_dfb)
        food_reduction_range[col] = (opt_min - baseline_bmi, opt_max - baseline_bmi)
        stats.append((color, off, baseline_bmi, opt_best, opt_min, opt_max))
    if include_independent:
        dys = _stagger_dy([s[4] for s in stats])
        for k, (color, off, baseline_bmi, opt_best, opt_min, opt_max) in enumerate(stats):
            _dumbbell(i + off, baseline_bmi, opt_best, opt_min, opt_max, color, label_dy=dys[k])

    # Combined "+ Food" columns
    if include_combined:
        combined_start = len(INTERVENTION_TYPES) + 1 if include_independent else 0
        for j, itype in enumerate(INTERVENTION_TYPES):
            i = combined_start + j
            stats = []
            for (_, col, legend_label), color, off in zip(ED_COLS, colors, x_offsets):
                baseline_bmi = baseline_best[col]
                opt_by_dfb = {
                    dfb: summary_all[(summary_all['intervention_type'] == itype)
                                      & (summary_all['diet_feedback'] == dfb)][col].min()
                    for dfb in points
                }
                opt_best, opt_min, opt_max = _opt_stats(opt_by_dfb)
                combo_min, combo_max = opt_min - baseline_bmi, opt_max - baseline_bmi
                net_min, net_max = network_reduction_range[itype, col]
                f_min, f_max = food_reduction_range[col]
                syn_lo = combo_min - (net_max + f_max)
                syn_hi = combo_max - (net_min + f_min)
                stats.append((legend_label, col, color, off, baseline_bmi, opt_best, opt_min, opt_max, syn_lo, syn_hi))
            dys = _stagger_dy([s[6] for s in stats])
            for k, (legend_label, col, color, off, baseline_bmi, opt_best, opt_min, opt_max, syn_lo, syn_hi) in enumerate(stats):
                x = i + off
                _dumbbell(x, baseline_bmi, opt_best, opt_min, opt_max, color,
                          legend_label if (label_combined and j == 0) else None, label_dy=dys[k])
                ax.annotate(f'syn [{syn_lo:+.2f}, {syn_hi:+.2f}]', xy=(i, baseline_best['bmi_low']),
                            xytext=(0, 10 + 10 * k), textcoords='offset points',
                            ha='center', fontsize=7, color=color)

        if include_independent:
            ax.axvline(len(INTERVENTION_TYPES) + 0.5, color='#cccccc', linewidth=0.8, linestyle=':')
    ax.set_xticks(range(len(categories)))
    ax.set_xticklabels(categories, rotation=20, ha='right')
    ax.set_xlim(-0.6, len(categories) - 0.4)
    ymin, _ = ax.get_ylim()
    ax.set_ylim(ymin - 0.9, baseline_best['bmi_low'] + 1.0)
    ax.set_ylabel('BMI')

    from matplotlib.lines import Line2D
    marker_handles = [
        Line2D([0], [0], marker='o', linestyle='', markerfacecolor='white',
               markeredgecolor='black', markeredgewidth=1.2, markersize=5, label='Baseline'),
        Line2D([0], [0], marker='o', linestyle='', color='black', markersize=5, label='Optimum (best point)'),
    ]
    ed_handles, ed_labels = ax.get_legend_handles_labels()
    handles = ed_handles + marker_handles
    labels = ed_labels + ['Baseline', 'Intervention']
    if draw_legend:
        ax.legend(handles=handles, labels=labels, frameon=False, loc='center left', bbox_to_anchor=(1.0, 0.5))
    return handles, labels


def plot_band_bmi_reduction_by_intervention(cal_all, summary_all, best_diet_feedback, points, out_dir):
    """Standalone save wrapper around _draw_band_bmi_reduction_by_intervention_ax."""
    set_pnas_style()
    fig, ax = plt.subplots(figsize=(PNAS_TWO_COL * 1.6, 3.4), constrained_layout=True)
    _draw_band_bmi_reduction_by_intervention_ax(ax, cal_all, summary_all, best_diet_feedback, points)
    for ext in ('pdf', 'png'):
        path = os.path.join(out_dir, f'band_bmi_reduction_by_intervention.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print(f"Saved {path}")
    plt.close()


def plot_resilience_resistance_summary(resilience_dir, out_dir=None):
    """2-panel figure: (a) resilience and (b) resistance shock/recovery
    trajectories from resilience.py (`resilience_dir`), sharing one y-axis
    and a single beta-color legend to the right of panel b (they use the
    same beta -> color mapping). No resimulation — reads
    *_trajectories.csv."""
    set_pnas_style()
    out_dir = out_dir or resilience_dir

    shock_at = N_STEPS_PRE
    recover_at = N_STEPS_PRE + N_STEPS_SHOCK

    resilience_traj = pd.read_csv(os.path.join(resilience_dir, 'resilience_trajectories.csv'))
    resistance_traj = pd.read_csv(os.path.join(resilience_dir, 'resistance_trajectories.csv'))

    fig = plt.figure(figsize=(PNAS_TWO_COL * 1.3, 3.2))
    outer = fig.add_gridspec(1, 2, wspace=0.15)
    ax_a = fig.add_subplot(outer[0])
    ax_b = fig.add_subplot(outer[1], sharey=ax_a)

    _draw_resilience_ax(ax_a, resilience_traj, sorted(resilience_traj['beta'].unique()),
                         sorted(resilience_traj['kappa'].unique()), shock_at, recover_at, N_STEPS_RECOVER,
                         draw_legend=False)
    _draw_resilience_ax(ax_b, resistance_traj, sorted(resistance_traj['beta'].unique()),
                         sorted(resistance_traj['kappa'].unique()), shock_at, recover_at, N_STEPS_RECOVER,
                         ylabel=False, legend_fontsize=10)
    ax_b.tick_params(labelleft=False)

    label_kwargs = dict(fontsize=14, fontweight='bold', ha='left', va='bottom')
    ax_a.text(-0.22, 1.02, 'a', transform=ax_a.transAxes, **label_kwargs)
    ax_b.text(-0.12, 1.02, 'b', transform=ax_b.transAxes, **label_kwargs)

    for ext in ('pdf', 'png'):
        path = os.path.join(out_dir, f'resilience_resistance_summary.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print(f"Saved {path}")
    plt.close()


def plot_independent_intervention_overview(band_dir, out_dir=None):
    """2-panel figure, one row: (a) the independent interventions only —
    network types + food environment, no "+ Food" combined columns or
    synergy annotations (those are reserved for their own combined/synergy
    figure, e.g. for an appendix) — and (b) band_bmi_vs_healthy_food.
    Structural kappa-band ranges throughout. No resimulation — reads
    band_dir's saved CSVs (diet_only_grid.csv, calibrated.csv,
    interventions.csv)."""
    set_pnas_style()
    out_dir = out_dir or band_dir

    grid = pd.read_csv(os.path.join(band_dir, 'diet_only_grid.csv'))
    best = grid.loc[grid['ks_total_mean'].idxmin()]
    best_diet_feedback = float(best['diet_feedback'])

    cal_all = pd.read_csv(os.path.join(band_dir, 'calibrated.csv'))
    raw_all = pd.read_csv(os.path.join(band_dir, 'interventions.csv'))
    summary_all = (
        raw_all.groupby(['intervention_type', 'healthy_food', 'fraction', 'diet_feedback'])
        [['ht_mean', 'bmi_low', 'bmi_mid', 'bmi_high', 'bmi_gap']]
        .mean()
        .reset_index()
    )
    points = sorted(raw_all['diet_feedback'].unique().tolist())

    fig = plt.figure(figsize=(PNAS_TWO_COL * 1.5, 3.6))
    outer = fig.add_gridspec(1, 2, width_ratios=[2.4, 1], wspace=0.18)
    ax_a = fig.add_subplot(outer[0])
    ax_b = fig.add_subplot(outer[1])

    handles, labels = _draw_band_bmi_reduction_by_intervention_ax(
        ax_a, cal_all, summary_all, best_diet_feedback, points,
        include_combined=False, draw_legend=False, annotate_fontsize=8)
    _draw_band_bmi_vs_healthy_food_ax(ax_b, summary_all, best_diet_feedback, BMI_THRESHOLD, draw_legend=False,
                                       annotate_fontsize=10)
    ax_b.legend(handles=handles, labels=labels, frameon=False, loc='center left', bbox_to_anchor=(1.0, 0.5))
    ax_b.set_ylim(ax_a.get_ylim())

    # Highlight that (b) is the "Food environment" column of (a) in full
    # detail: shade that column, bold its tick label, and give (b) a
    # matching border so the link between the two reads at a glance.
    highlight = '#1b9e77'
    food_idx = len(INTERVENTION_TYPES)
    ax_a.axvspan(food_idx - 0.5, food_idx + 0.5, color=highlight, alpha=0.12, zorder=0)
    food_tick = ax_a.get_xticklabels()[food_idx]
    food_tick.set_color(highlight)
    food_tick.set_fontweight('bold')
    for spine in ax_b.spines.values():
        spine.set_edgecolor(highlight)
        spine.set_linewidth(1.8)

    label_kwargs = dict(fontsize=14, fontweight='bold', ha='left', va='bottom')
    ax_a.text(-0.13, 1.02, 'a', transform=ax_a.transAxes, **label_kwargs)
    ax_b.text(-0.22, 1.02, 'b', transform=ax_b.transAxes, **label_kwargs)

    for ext in ('pdf', 'png'):
        path = os.path.join(out_dir, f'independent_intervention_overview.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print(f"Saved {path}")
    plt.close()


def plot_synergy_intervention_overview(band_dir, out_dir=None):
    """Standalone figure: just the "+ Food" combined-intervention columns and
    their synergy annotations — the right-hand half of
    band_bmi_reduction_by_intervention.png (split off of
    plot_independent_intervention_overview's left half), meant to stand on
    its own, e.g. in an appendix. Structural kappa-band ranges throughout.
    No resimulation — reads band_dir's saved CSVs (diet_only_grid.csv,
    calibrated.csv, interventions.csv)."""
    set_pnas_style()
    out_dir = out_dir or band_dir

    grid = pd.read_csv(os.path.join(band_dir, 'diet_only_grid.csv'))
    best = grid.loc[grid['ks_total_mean'].idxmin()]
    best_diet_feedback = float(best['diet_feedback'])

    cal_all = pd.read_csv(os.path.join(band_dir, 'calibrated.csv'))
    raw_all = pd.read_csv(os.path.join(band_dir, 'interventions.csv'))
    summary_all = (
        raw_all.groupby(['intervention_type', 'healthy_food', 'fraction', 'diet_feedback'])
        [['ht_mean', 'bmi_low', 'bmi_mid', 'bmi_high', 'bmi_gap']]
        .mean()
        .reset_index()
    )
    points = sorted(raw_all['diet_feedback'].unique().tolist())

    fig, ax = plt.subplots(figsize=(PNAS_TWO_COL * 0.9, 3.4), constrained_layout=True)
    _draw_band_bmi_reduction_by_intervention_ax(ax, cal_all, summary_all, best_diet_feedback, points,
                                                 include_independent=False, include_combined=True)

    for ext in ('pdf', 'png'):
        path = os.path.join(out_dir, f'synergy_intervention_overview.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print(f"Saved {path}")
    plt.close()


# ---------------------------------------------------------------------------
# Main


def main():
    out_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        'results', f'diet_feedback_band_{strftime("%y%m%d_%H%M%S")}',
    )
    os.makedirs(out_dir, exist_ok=True)

    grid = run_calibration(out_dir)
    band, best = select_band(grid)
    plot_flatness(grid, band, best, out_dir)
    band.to_csv(os.path.join(out_dir, 'diet_feedback_band.csv'), index=False)
    print(f"Saved {out_dir}/diet_feedback_band.csv")

    best_diet_feedback = float(best['diet_feedback'])
    points = select_representative_points(band, best)

    cal_all, raw_all, summary_all = run_multi_point_sweep(points, out_dir)
    band_threshold_crossing(summary_all, points, BMI_THRESHOLD, out_dir)
    plot_band_bmi_vs_healthy_food(summary_all, best_diet_feedback, BMI_THRESHOLD, out_dir)
    plot_band_bmi_reduction_by_intervention(cal_all, summary_all, best_diet_feedback, points, out_dir)

    print(f"\nDone. Results in {out_dir}/")


def replot(results_dir):
    """Regenerate all plots from an existing results directory — no resimulation.
    calibrated.csv/interventions.csv hold the full raw per-run data (tagged with
    diet_feedback), so every plot here is recomputed purely from disk."""
    grid = pd.read_csv(os.path.join(results_dir, 'diet_only_grid.csv'))
    band = pd.read_csv(os.path.join(results_dir, 'diet_feedback_band.csv'))
    best = grid.loc[grid['ks_total_mean'].idxmin()]
    plot_flatness(grid, band, best, results_dir)

    cal_all = pd.read_csv(os.path.join(results_dir, 'calibrated.csv'))
    raw_all = pd.read_csv(os.path.join(results_dir, 'interventions.csv'))
    summary_all = (
        raw_all.groupby(['intervention_type', 'healthy_food', 'fraction', 'diet_feedback'])
        [['ht_mean', 'bmi_low', 'bmi_mid', 'bmi_high', 'bmi_gap']]
        .mean()
        .reset_index()
    )
    points = sorted(raw_all['diet_feedback'].unique().tolist())
    best_diet_feedback = float(best['diet_feedback'])

    band_threshold_crossing(summary_all, points, BMI_THRESHOLD, results_dir)
    plot_band_bmi_vs_healthy_food(summary_all, best_diet_feedback, BMI_THRESHOLD, results_dir)
    plot_band_bmi_reduction_by_intervention(cal_all, summary_all, best_diet_feedback, points, results_dir)
    print(f"\nReplotted. Results in {results_dir}/")


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        replot(sys.argv[1])
    else:
        main()
