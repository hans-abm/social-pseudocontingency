"""
Global sensitivity analysis for LearningModel using PRCC
(Partial Rank Correlation Coefficient).

Primary parameters (food environment and social signals):
    healthy_food   [0.05, 0.45] P(H) for edu=1 in food env (education gradient preserved)
    tasty_food     [0.50, 0.95] P(T) in food env (uniform across education)
    health_signal  [0.10, 0.90] mean P(neighbor sends health signal); overrides intent scores
    taste_signal   [0.10, 0.90] mean P(neighbor sends taste signal)

Secondary parameters (model structure):
    beta           [0.0,  10.0] social signal weight
    h_factor       [0.0,  50.0] homophily strength
    alpha          [0.1,   0.9] belief update learning rate
    diet_feedback  [0.0,   0.5] belief -> own diet-score feedback gain (kappa)

Output: mean ht_belief at step 200, overall and by education group.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import qmc, t as t_dist
from multiprocessing import Pool, cpu_count

from vector_model_feedback import LearningModel
from helper import set_pnas_style, PNAS_ONE_COL

# ---------------------------------------------------------------------------
# Configuration

N_SAMPLES = 500
N_STEPS   = 200
SEED      = 42

PARAMS = {
    # primary — all probabilities, equal range [0.10, 0.90] for comparability
    'healthy_food':  (0.10, 0.50),
    'tasty_food':    (0.50, 0.90),
    'health_signal': (0.50, 0.90),
    'taste_signal':  (0.50, 0.90),
    # secondary — model structure
    'beta':          (0.0,  10.0),
    'h_factor':      (0.0,  50.0),
    'alpha':         (0.1,   0.9),
    'diet_feedback': (0.0,   0.5),
}
PARAM_NAMES = list(PARAMS.keys())
K = len(PARAM_NAMES)

# ---------------------------------------------------------------------------
# Latin Hypercube Sampling

def lhs_samples(n, params, seed=SEED):
    sampler = qmc.LatinHypercube(d=len(params), seed=seed)
    unit = sampler.random(n)
    lo = np.array([v[0] for v in params.values()])
    hi = np.array([v[1] for v in params.values()])
    return qmc.scale(unit, lo, hi)


# ---------------------------------------------------------------------------
# Single model run

def _run_one(args):
    i, row = args
    healthy_food, tasty_food, health_signal, taste_signal, beta, h_factor, alpha, diet_feedback = row
    model = LearningModel(
        healthy_food=healthy_food,
        tasty_food=tasty_food,
        health_signal=health_signal,
        taste_signal=taste_signal,
        beta=beta,
        h_factor=float(h_factor),
        alpha=alpha,
        diet_feedback=diet_feedback,
        env_type='education',
        network_type='homophily',
        seed=SEED + i,
    )
    for _ in range(N_STEPS):
        model.step()
    model.datacollector.collect()
    df = model.datacollector.get_agent_vars_dataframe()
    overall = float(df['ht'].mean())
    by_ed = df.groupby('ed')['ht'].mean().to_dict()
    return overall, by_ed


# ---------------------------------------------------------------------------
# PRCC computation

def _rank(x):
    """Return rank array (1-based, average ties)."""
    from scipy.stats import rankdata
    return rankdata(x, method='average')


def prcc(X, y):
    """
    Compute PRCC between each column of X and y.
    Returns arrays of prcc values and two-sided p-values.
    """
    n, k = X.shape
    Xr = np.column_stack([_rank(X[:, j]) for j in range(k)])
    yr = _rank(y)

    rho = np.empty(k)
    pval = np.empty(k)

    for j in range(k):
        others = [jj for jj in range(k) if jj != j]
        Xo = Xr[:, others]

        # residuals of yr ~ Xo
        Xo_aug = np.column_stack([np.ones(n), Xo])
        coef_y, *_ = np.linalg.lstsq(Xo_aug, yr, rcond=None)
        res_y = yr - Xo_aug @ coef_y

        # residuals of Xr[:,j] ~ Xo
        coef_x, *_ = np.linalg.lstsq(Xo_aug, Xr[:, j], rcond=None)
        res_x = Xr[:, j] - Xo_aug @ coef_x

        r = np.corrcoef(res_y, res_x)[0, 1]
        rho[j] = r

        # t-statistic with n-2 df
        t_stat = r * np.sqrt((n - 2) / (1 - r ** 2 + 1e-15))
        pval[j] = 2 * t_dist.sf(abs(t_stat), df=n - 2)

    return rho, pval


# ---------------------------------------------------------------------------
# Plotting

def _plot(rho, pval, ax, alpha_sig=0.05):
    labels = np.array([r'$P^F_H$', r'$P^F_T$',
                        r'$P^S_H$', r'$P^S_T$',
                        r'$\beta$', r'$H$', r'$\alpha$', r'$\kappa$'])

    # Sort by |PRCC| ascending, so barh (which draws bottom-to-top) puts the
    # most influential parameter at the top.
    order = np.argsort(np.abs(rho))
    rho, pval, labels = rho[order], pval[order], labels[order]
    colors = ['#1f77b4' if p < alpha_sig else '#bdbdbd' for p in pval]

    bars = ax.barh(labels, rho, color=colors, edgecolor='none')
    ax.axvline(0, color='k', linewidth=0.8)
    ax.set_xlim(-1, 1)
    ax.set_xlabel('PRCC')
    for bar, p in zip(bars, pval):
        if p < alpha_sig:
            x = bar.get_width()
            ax.text(x + 0.03 * np.sign(x), bar.get_y() + bar.get_height() / 2,
                    '*', va='center', ha='left' if x >= 0 else 'right')


# ---------------------------------------------------------------------------
# Main

def main():
    import os
    from datetime import datetime
    timestamp = datetime.now().strftime('%y%m%d_%H%M%S')
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', f'sensitivity_{timestamp}')
    os.makedirs(out_dir, exist_ok=True)

    samples = lhs_samples(N_SAMPLES, PARAMS)

    print(f"Running {N_SAMPLES} model evaluations on {cpu_count()} cores …")
    with Pool() as pool:
        results = pool.map(_run_one, enumerate(samples))

    y_all = np.array([r[0] for r in results])
    rho, pval = prcc(samples, y_all)

    summary = pd.DataFrame({'parameter': PARAM_NAMES, 'PRCC': rho, 'p_value': pval})
    summary.to_csv(os.path.join(out_dir, 'sensitivity_prcc.csv'), index=False)
    print(f"Saved {out_dir}/sensitivity_prcc.csv")
    print(summary.set_index('parameter').round(3).to_string())

    set_pnas_style()
    fig, ax = plt.subplots(figsize=(PNAS_ONE_COL, 2.8))
    _plot(rho, pval, ax)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        path = os.path.join(out_dir, f'sensitivity_prcc.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print(f"Saved {path}")
    plt.close()


if __name__ == '__main__':
    main()
