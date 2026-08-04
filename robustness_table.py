"""
Robustness table: (beta, kappa) calibration across network topologies and
food environments.

Redoes, jointly for (beta, diet_feedback aka kappa), what was previously a
by-hand robustness check of beta alone across 4 network topologies x 2 food
environments. For each of the 8 combinations, runs calibration.run_logo_sweep
and reports beta_hat, kappa_hat, Summed KS (at the full-population optimum),
and Mean held-out KS (averaged across the 3 leave-one-group-out folds) —
matching exactly how the original table's columns were computed.
"""

import os
from time import strftime
import multiprocessing as mp

import pandas as pd

from calibration import run_logo_sweep

NETWORKS = [('Homophily', 'homophily'), ('Scale-free', 'scale-free'),
            ('Small-world', 'small-world'), ('Random', 'random')]
FOODS = [('Stratified', None), ('Non-stratified', 0.80)]


def run_robustness_table(beta_min=0.0, beta_max=8.0, beta_step=1.0,
                          diet_min=0.0, diet_max=1.0, diet_step=0.1,
                          num_runs=20, plot=False, results_dir=None, n_jobs=None):
    results_dir = results_dir or f'paper_2/results/robustness_table_{strftime("%y%m%d_%H%M%S")}'
    os.makedirs(results_dir, exist_ok=True)
    n_jobs = n_jobs or max(1, mp.cpu_count() // 2)
    print(f"Using {n_jobs} of {mp.cpu_count()} cores")

    rows = []
    for net_label, net_type in NETWORKS:
        for food_label, healthy_food in FOODS:
            combo_dir = f'{results_dir}/{net_type}_{food_label.lower()}'
            print(f"=== {net_label} / {food_label} ===")
            out_df, best_overall, _ = run_logo_sweep(
                beta_min=beta_min, beta_max=beta_max, beta_step=beta_step,
                diet_min=diet_min, diet_max=diet_max, diet_step=diet_step,
                num_runs=num_runs, network_type=net_type, healthy_food=healthy_food,
                plot=plot, results_dir=combo_dir, n_jobs=n_jobs)
            rows.append({
                'network': net_label,
                'food_environment': food_label,
                'beta_hat': float(best_overall['beta']),
                'kappa_hat': float(best_overall['diet_feedback']),
                'summed_ks': float(best_overall['ks_total_mean']),
                'mean_held_out_ks': float(out_df['held_out_ks_mean'].mean()),
                'mean_held_out_ks_std': float(out_df['held_out_ks_mean'].std()),
                'summed_mae': float(best_overall['mae_total_mean']),
                'mean_held_out_mae': float(out_df['held_out_mae_mean'].mean()),
            })

    table_df = pd.DataFrame(rows)
    table_df.to_csv(f'{results_dir}/robustness_table.csv', index=False)
    _write_latex_table(table_df, f'{results_dir}/robustness_table.tex')
    print(f"\nSaved {results_dir}/robustness_table.csv and robustness_table.tex")
    print(table_df.to_string(index=False))
    return table_df


def _write_latex_table(df, path):
    lines = [
        r'\begin{table}[h]',
        r'\centering',
        r'\caption{Model fit across network topologies and food environments. '
        r'Summed KS is the total KS statistic across all three education groups '
        r'at the calibrated $\hat{\beta}$ and $\hat{\kappa}$; mean held-out KS is '
        r'averaged across the three leave-one-group-out folds.}',
        r'\label{tab:robustness}',
        r'\begin{tabular}{llcccc}',
        r'\toprule',
        r'Network & Food environment & $\hat{\beta}$ & $\hat{\kappa}$ & Summed KS & Mean held-out KS \\',
        r'\midrule',
    ]
    networks = list(dict.fromkeys(df['network']))  # preserve first-seen order
    for net in networks:
        group = df[df['network'] == net]
        n = len(group)
        for i, (_, r) in enumerate(group.iterrows()):
            net_cell = rf'\multirow{{{n}}}{{*}}{{{net}}}' if i == 0 else ''
            lines.append(
                f"{net_cell} & {r['food_environment']} & {r['beta_hat']:.2f} & "
                f"{r['kappa_hat']:.2f} & {r['summed_ks']:.3f} & {r['mean_held_out_ks']:.3f} \\\\"
            )
        if net != networks[-1]:
            lines.append(r'\cmidrule(lr){1-6}')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == "__main__":
    run_robustness_table()
