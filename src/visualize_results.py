

import os
import numpy as np
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing import event_accumulator
import pandas as pd
from pathlib import Path


def load_tensorboard_logs(log_dir):
    """
    Load data from TensorBoard event files.

    Args:
        log_dir: Directory containing TensorBoard logs

    Returns:
        Dictionary with scalar data
    """
    ea = event_accumulator.EventAccumulator(log_dir)
    ea.Reload()

    data = {}
    for tag in ea.Tags()['scalars']:
        events = ea.Scalars(tag)
        data[tag] = {
            'steps': [e.step for e in events],
            'values': [e.value for e in events]
        }

    return data


def collect_all_trials(base_log_dir, experiment_type, algorithm, num_trials):
    """
    Collect data from all trials of an experiment.

    Args:
        base_log_dir: Base log directory
        experiment_type: Type of experiment ('baseline', 'custom', 'extension')
        algorithm: Algorithm name
        num_trials: Number of trials

    Returns:
        Dictionary with aggregated data
    """
    all_data = []

    for trial in range(1, num_trials + 1):
        log_path = os.path.join(base_log_dir, experiment_type, f"{algorithm}_trial{trial}")

        # Find the actual event file
        if os.path.exists(log_path):
            for root, dirs, files in os.walk(log_path):
                event_files = [f for f in files if f.startswith('events.out.tfevents')]
                if event_files:
                    try:
                        data = load_tensorboard_logs(root)
                        all_data.append(data)
                    except Exception as e:
                        print(f"Error loading {root}: {e}")

    return all_data


def plot_training_curves(base_log_dir='../logs', save_dir='../plots'):
    """
    Create plots comparing training curves across experiments.

    Args:
        base_log_dir: Base directory containing logs
        save_dir: Directory to save plots
    """
    os.makedirs(save_dir, exist_ok=True)

    experiments = {
        'baseline': ('DQN', 3),
        'custom': ('DQN', 3),
        'extension': ('PPO', 3)
    }

    # Metrics to plot
    metrics = ['rollout/ep_rew_mean', 'rollout/ep_len_mean', 'train/loss']

    for metric in metrics:
        plt.figure(figsize=(12, 6))

        for exp_name, (algo, num_trials) in experiments.items():
            trials_data = collect_all_trials(base_log_dir, exp_name, algo, num_trials)

            if not trials_data:
                print(f"No data found for {exp_name}")
                continue

            # Extract data for this metric
            all_steps = []
            all_values = []

            for trial_data in trials_data:
                if metric in trial_data:
                    all_steps.append(trial_data[metric]['steps'])
                    all_values.append(trial_data[metric]['values'])

            if not all_values:
                continue

            # Find common step range
            min_len = min([len(v) for v in all_values])

            # Truncate all to same length
            truncated_values = [v[:min_len] for v in all_values]
            truncated_steps = all_steps[0][:min_len]

            # Calculate mean and std
            mean_values = np.mean(truncated_values, axis=0)
            std_values = np.std(truncated_values, axis=0)

            # Plot
            plt.plot(truncated_steps, mean_values, label=f'{exp_name} ({algo})', linewidth=2)
            plt.fill_between(truncated_steps,
                           mean_values - std_values,
                           mean_values + std_values,
                           alpha=0.3)

        plt.xlabel('Training Steps', fontsize=12)
        plt.ylabel(metric.replace('/', ' - ').title(), fontsize=12)
        plt.title(f'Training Comparison: {metric}', fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        # Save plot
        safe_metric_name = metric.replace('/', '_')
        plt.savefig(os.path.join(save_dir, f'{safe_metric_name}_comparison.png'), dpi=300)
        plt.close()

        print(f"Saved plot: {safe_metric_name}_comparison.png")


def plot_evaluation_results(results_dict, save_dir='../plots'):
    """
    Create bar plots comparing evaluation results.

    Args:
        results_dict: Dictionary from evaluate_all_models()
        save_dir: Directory to save plots
    """
    os.makedirs(save_dir, exist_ok=True)

    # Aggregate results by experiment type
    exp_means = {}
    exp_stds = {}

    for exp_type, trials in results_dict.items():
        rewards = [trial['mean_reward'] for trial in trials.values()]
        exp_means[exp_type] = np.mean(rewards)
        exp_stds[exp_type] = np.std(rewards)

    # Create bar plot
    plt.figure(figsize=(10, 6))
    exp_names = list(exp_means.keys())
    means = [exp_means[name] for name in exp_names]
    stds = [exp_stds[name] for name in exp_names]

    x_pos = np.arange(len(exp_names))
    plt.bar(x_pos, means, yerr=stds, capsize=10, alpha=0.7, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    plt.xticks(x_pos, exp_names)
    plt.ylabel('Mean Episode Reward', fontsize=12)
    plt.title('Evaluation Results Comparison', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()

    plt.savefig(os.path.join(save_dir, 'evaluation_comparison.png'), dpi=300)
    plt.close()

    print("Saved plot: evaluation_comparison.png")


def create_summary_table(results_dict, save_path='../results/summary_table.csv'):
    """
    Create a summary table of all results.

    Args:
        results_dict: Dictionary from evaluate_all_models()
        save_path: Path to save CSV file
    """
    rows = []

    for exp_type, trials in results_dict.items():
        for trial_name, metrics in trials.items():
            rows.append({
                'Experiment': exp_type,
                'Trial': trial_name,
                'Mean Reward': f"{metrics['mean_reward']:.2f}",
                'Std Reward': f"{metrics['std_reward']:.2f}",
                'Mean Length': f"{metrics['mean_length']:.2f}",
                'Max Reward': f"{metrics['max_reward']:.2f}"
            })

    df = pd.DataFrame(rows)
    df.to_csv(save_path, index=False)
    print(f"Saved summary table: {save_path}")

    return df


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Visualize training and evaluation results')
    parser.add_argument('--log_dir', type=str, default='../logs', help='Base log directory')
    parser.add_argument('--save_dir', type=str, default='../plots', help='Directory to save plots')
    parser.add_argument('--eval_results', type=str, help='Path to evaluation results (if available)')

    args = parser.parse_args()

    # Create training curve plots
    print("Creating training curve plots...")
    plot_training_curves(args.log_dir, args.save_dir)

    print("\nVisualization complete!")
    print(f"Plots saved to: {args.save_dir}")

