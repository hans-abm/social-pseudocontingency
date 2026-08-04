from vector_model_feedback import LearningModel
import pandas as pd
from scipy.stats import ks_2samp
import matplotlib.pyplot as plt
import os
from time import strftime
import numpy as np
import seaborn as sns

emp_data = pd.read_csv('data/finaldf.csv')


def calculate_mean(data):
    grouped = data.groupby('ed')
    belief_means = grouped['ht'].mean()

    return belief_means


def run_simulation(x, num_runs=1, seed=None, network_type='homophily', healthy_food=None):
    """
    Run the simulation multiple times with the same parameters.

    Parameters:
    x (list): Model parameters [beta] or [beta, diet_feedback]. diet_feedback
        defaults to the model's own default (1.0) when not given, so existing
        single-parameter callers are unaffected.
    num_runs (int): Number of times to run the simulation
    seed (int or None): Only used when num_runs == 1, to make a single
        representative run reproducible (e.g. for plotting). Ignored when
        num_runs > 1, since those runs are meant to be independent draws
        for averaging.
    network_type (str): Social network topology — 'homophily' (default),
        'random', 'small-world', or 'scale-free'.
    healthy_food (float or None): None (default) uses the hardcoded stratified
        per-education P(H) mapping; a float (e.g. 0.80) overrides to a flat,
        non-stratified P(H) uniformly across education groups.
    """
    beta = round(x[0], 2)
    kwargs = {'beta': beta, 'network_type': network_type, 'healthy_food': healthy_food}
    if len(x) > 1:
        kwargs['diet_feedback'] = round(x[1], 2)

    if num_runs == 1:
        LM = LearningModel(seed=seed, **kwargs)
        for i in range(200):
            LM.step()
        sim_data = LM.datacollector.get_agent_vars_dataframe().reset_index()
        return sim_data
    else:
        sim_data_list = []
        for _ in range(num_runs):
            LM = LearningModel(**kwargs)
            for i in range(200):
                LM.step()
            sim_data = LM.datacollector.get_agent_vars_dataframe().reset_index()
            sim_data_list.append(sim_data)
        return sim_data_list
    

def error(sim_data, return_dict=False, ed_levels=(1, 2, 3)):
    mu_sim = calculate_mean(sim_data)
    mu_emp = calculate_mean(emp_data)
    errors = {}
    for ed_level in ed_levels:
        if ed_level in mu_sim and ed_level in mu_emp:
            errors[ed_level] = abs(mu_emp[ed_level] - mu_sim[ed_level])
        else:
            errors[ed_level] = 1.0
    if return_dict:
        return errors
    return sum(errors[ed] for ed in ed_levels)


def _ks_stat(sim_data, return_dict=False, ed_levels=(1, 2, 3)):
    ks_stats = {}
    for ed_level in ed_levels:
        sim_ed = sim_data[sim_data['ed'] == ed_level]['ht']
        emp_ed = emp_data[emp_data['ed'] == ed_level]['ht']
        if not sim_ed.empty and not emp_ed.empty:
            ks, _ = ks_2samp(sim_ed, emp_ed)
            ks_stats[ed_level] = ks
        else:
            ks_stats[ed_level] = 1.0
    if return_dict:
        return ks_stats
    return sum(ks_stats[ed] for ed in ed_levels)

def held_out_ks(beta, held_out_level, num_runs=20):
    """Mean/std KS for a single held-out education level across repeated runs,
    at a fixed (already-calibrated) beta. Simulation runs on all agents;
    only the comparison is restricted to the held-out group."""
    sim = run_simulation([beta], num_runs=num_runs)
    sim_list = sim if isinstance(sim, list) else [sim]
    ks_values = [_ks_stat(sd, ed_levels=(held_out_level,)) for sd in sim_list]
    return float(np.mean(ks_values)), float(np.std(ks_values))

def set_pnas_style():
    """Set matplotlib parameters to comply with PNAS guidelines"""
    # Use standard fonts as recommended by PNAS
    plt.rcParams['font.family'] = 'Arial'
    plt.rcParams['font.size'] = 12  # Base font size
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['axes.titlesize'] = 12
    plt.rcParams['xtick.labelsize'] = 12
    plt.rcParams['ytick.labelsize'] = 12
    plt.rcParams['legend.fontsize'] = 12
    plt.rcParams['figure.titlesize'] = 12
    
    # Turn off default grid
    plt.rcParams['axes.grid'] = False
    
    # Set line widths
    plt.rcParams['axes.linewidth'] = 1.0
    plt.rcParams['lines.linewidth'] = 2.0
    
    # Set figure DPI to PNAS standards
    plt.rcParams['figure.dpi'] = 600
    plt.rcParams['savefig.dpi'] = 600
    
    # Ensure vector text is preserved in PDFs
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['ps.fonttype'] = 42

# PNAS column width options (in inches)
PNAS_ONE_COL = 3.42  # 20.5 picas
PNAS_ONE_HALF_COL = 4.5  # 27 picas
PNAS_TWO_COL = 7.0  # 42.125 picas
MAX_HEIGHT = 9.0  # 54 picas


def plot_results(bounds, all_positions, all_errors, all_ks_stats, results_dir=None):
    """
    Plot the results of the PSO algorithm.
    
    Parameters:
    bounds (list): Parameter bounds
    all_positions (list): All positions explored during optimization
    all_errors (list): Error values for all explored positions
    all_ks_stats (list): KS statistics for all explored positions
    results_dir (str): Directory to save results
    """

    set_pnas_style()
    sns.set_theme(style="white", rc={"axes.facecolor": (0, 0, 0, 0)})

    if results_dir is None:
        results_dir = f'results/pso_{strftime("%y%m%d_%H%M%S")}'
        os.makedirs(results_dir, exist_ok=True)
    

    # Create 2D scatterplots
    plt.figure(figsize=(PNAS_ONE_COL, 3.5))
    beta_values = [pos[0] for pos in all_positions]
    social_health_skew_values = [pos[1] for pos in all_positions]
    # Plot error values
    scatter = plt.scatter(beta_values, social_health_skew_values, c=all_errors, cmap='plasma_r', s=50, alpha=0.7, rasterized=True)
    plt.colorbar(scatter, label='Error Value')
    plt.xlim(bounds[0][0]-0.01, bounds[0][1]+0.01)
    plt.ylim(bounds[1][0]-0.01, bounds[1][1]+0.01)
    plt.xlabel('Beta')
    plt.ylabel('Health signal')
    plt.savefig(f'{results_dir}/pso_params_vs_error.pdf', bbox_inches="tight")
    plt.savefig(f'{results_dir}/pso_params_vs_error.png', bbox_inches="tight", dpi = 300)
    plt.close()

    # Plot KS statistics
    plt.figure(figsize=(PNAS_ONE_COL, 3.5))
    scatter = plt.scatter(beta_values, social_health_skew_values, c=all_ks_stats, cmap='plasma_r', s=50, alpha=0.7, rasterized=True)
    plt.colorbar(scatter, label='KS Statistic')
    plt.xlim(bounds[0][0]-0.01, bounds[0][1]+0.01)
    plt.ylim(bounds[1][0]-0.01, bounds[1][1]+0.01)
    plt.xlabel('Beta')
    plt.ylabel('Health signal')
    plt.savefig(f'{results_dir}/pso_params_vs_ks.pdf', bbox_inches="tight")
    plt.savefig(f'{results_dir}/pso_params_vs_ks.png', bbox_inches="tight", dpi = 300)
    plt.close()


def plot_distribution_comparison(best_params, results_dir=None):
    """
    Plot the simulated distribution of health-taste beliefs using the best parameters
    found over the empirical data for each education class (single run).
    
    Parameters:
    best_params (numpy.array): Best parameters found by PSO
    results_dir (str): Directory to save results
    """

    set_pnas_style()
    sns.set_theme(style="white", rc={"axes.facecolor": (0, 0, 0, 0)})

    if results_dir is None:
        results_dir = f'results/pso_{strftime("%y%m%d_%H%M%S")}'
        os.makedirs(results_dir, exist_ok=True)
    
    # Run single simulation with best parameters
    sim_data = run_simulation(best_params)
    
    # Create figure with three subplots (one for each education class)
    fig, axes = plt.subplots(1, 3, figsize=(PNAS_TWO_COL, 3.5))
    
    # For storing legend handles and labels
    legend_handles = []
    legend_labels = []
    
    # Plot each education class
    for i, ed_level in enumerate([1, 2, 3]):
        # Prepare data for current education level
        emp_ed = emp_data[emp_data['ed'] == ed_level]['ht']
        sim_ed = sim_data[sim_data['ed'] == ed_level]['ht']
        
        # Create bins for histogram
        bins = np.linspace(min(emp_ed.min(), sim_ed.min()), 
                          max(emp_ed.max(), sim_ed.max()), 
                          6)  # 5 bins + 1 for right edge
        
        # Plot empirical histogram
        emp_hist = axes[i].hist(emp_ed, alpha=0.6, bins=bins, color='#1f77b4', label='_nolegend_')
        
        # Plot simulation histogram
        sim_hist = axes[i].hist(sim_ed, alpha=0.6, bins=bins, color='#d62728', label='_nolegend_')
        
        # Add statistics
        sim_mean = sim_ed.mean()
        emp_mean = emp_ed.mean()
        
        # Calculate KS statistic
        ks_stat, _ = ks_2samp(sim_ed, emp_ed)
        
        emp_line = axes[i].axvline(emp_mean, color='#1f77b4', linestyle='dashed', linewidth=1.5, label='_nolegend_')
        sim_line = axes[i].axvline(sim_mean, color='#d62728', linestyle='dashed', linewidth=1.5, label='_nolegend_')
        
        axes[i].text(0.05, 0.95, 
                    f'KS stat: {ks_stat:.2f}\nEmp mean: {emp_mean:.2f}\n'
                    f'Sim mean: {sim_mean:.2f}', 
                    transform=axes[i].transAxes, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # Set titles and labels
        axes[i].set_title(f'Education Level {ed_level}')
        axes[i].set_xlabel('Health-Taste Belief')
        
        # Only store the handles from the first subplot for the legend
        if i == 0:
            legend_handles = [emp_hist[2][0], sim_hist[2][0]]
            legend_labels = ['Empirical', 'Simulated']
    
    axes[0].set_ylabel('Frequency')
    axes[1].set_ylabel('')
    axes[2].set_ylabel('')

    # Add a shared legend below the subplots
    fig.legend(legend_handles, legend_labels, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 0))

    # Adjust layout to make room for the legend
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    plt.savefig(f'{results_dir}/distribution_comparison.pdf', bbox_inches="tight")
    plt.savefig(f'{results_dir}/distribution_comparison.png', dpi=300, bbox_inches="tight")
    plt.close()

def save_results(best_params, best_ks, ks_history, parameter_history, all_positions, all_errors, all_ks_stats, results_dir=None):
    """Save PSO outputs as a single CSV summary."""
    if results_dir is None:
        results_dir = f'results/pso_{strftime("%y%m%d_%H%M%S")}'
        os.makedirs(results_dir, exist_ok=True)

    history_df = pd.DataFrame({
        'iteration': range(1, len(ks_history) + 1),
        'best_ks': ks_history,
        'beta': [p[0] for p in parameter_history],
    })

    summary_row = pd.DataFrame([
        {
            'iteration': 'best',
            'best_ks': best_ks,
            'beta': best_params[0],
        }
    ])

    output_df = pd.concat([history_df, summary_row], ignore_index=True)
    output_df.to_csv(f'{results_dir}/pso_results.csv', index=False)

    dims = len(best_params)
    if dims == 1:
        param_columns = ['beta']
    else:
        param_columns = [f'param_{i}' for i in range(1, dims + 1)]

    positions_df = pd.DataFrame(all_positions, columns=param_columns)
    positions_df['error'] = all_errors
    positions_df['ks_stat'] = all_ks_stats
    positions_df.to_csv(f'{results_dir}/pso_particles.csv', index=False)