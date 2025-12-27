
import os
import sys
from train_baseline import train_baseline
from train_custom_reward import train_custom
from train_extension import train_extension
from evaluate import evaluate_all_models
from visualize_results import plot_training_curves, create_summary_table
import time


def create_directories():
    """Create necessary directories for results and logs."""
    directories = [
        '../results/baseline',
        '../results/custom',
        '../results/extension',
        '../logs/baseline',
        '../logs/custom',
        '../logs/extension',
        '../plots'
    ]

    for directory in directories:
        os.makedirs(directory, exist_ok=True)

    print("✓ Created all necessary directories")


def run_all_experiments():
    """Run all training experiments."""

    print("\n" + "="*60)
    print("DEEP REINFORCEMENT LEARNING PROJECT")
    print("="*60)

    # Create directories
    create_directories()

    start_time = time.time()

    # Experiment 1: Baseline
    print("\n" + "="*60)
    print("EXPERIMENT 1: BASELINE (DQN with default reward)")
    print("="*60)
    try:
        train_baseline("../config/config_baseline.yaml")
        print("✓ Baseline training completed successfully")
    except Exception as e:
        print(f"✗ Error in baseline training: {e}")
        return

    # Experiment 2: Custom Reward
    print("\n" + "="*60)
    print("EXPERIMENT 2: CUSTOM REWARD (DQN with custom reward)")
    print("="*60)
    try:
        train_custom("../config/config_custom.yaml")
        print("✓ Custom reward training completed successfully")
    except Exception as e:
        print(f"✗ Error in custom reward training: {e}")
        return

    # Experiment 3: Extension
    print("\n" + "="*60)
    print("EXPERIMENT 3: EXTENSION (PPO with custom reward)")
    print("="*60)
    try:
        train_extension("../config/config_extension.yaml")
        print("✓ Extension training completed successfully")
    except Exception as e:
        print(f"✗ Error in extension training: {e}")
        return

    # Calculate total time
    total_time = time.time() - start_time
    hours = int(total_time // 3600)
    minutes = int((total_time % 3600) // 60)
    seconds = int(total_time % 60)

    print("\n" + "="*60)
    print("ALL TRAINING COMPLETED!")
    print("="*60)
    print(f"Total training time: {hours}h {minutes}m {seconds}s")
    print(f"\nModels saved to: ../results/")
    print(f"Logs saved to: ../logs/")

    return True


def run_evaluation():
    """Run evaluation on all trained models."""

    print("\n" + "="*60)
    print("EVALUATING ALL MODELS")
    print("="*60)

    try:
        results = evaluate_all_models('../results', 'CartPole-v1', episodes=100)

        # Create summary table
        if results:
            create_summary_table(results, '../results/summary_table.csv')
            print("\n✓ Evaluation completed successfully")
            print("✓ Summary table saved to: ../results/summary_table.csv")
        else:
            print("✗ No results to evaluate")

        return results
    except Exception as e:
        print(f"✗ Error in evaluation: {e}")
        return None


def run_visualization():
    """Generate visualization plots."""

    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)

    try:
        plot_training_curves('../logs', '../plots')
        print("\n✓ Visualizations completed successfully")
        print("✓ Plots saved to: ../plots/")
    except Exception as e:
        print(f"✗ Error in visualization: {e}")


def main():
    """Main function to orchestrate all experiments."""

    import argparse

    parser = argparse.ArgumentParser(description='Run all DRL experiments')
    parser.add_argument('--train', action='store_true', help='Run training experiments')
    parser.add_argument('--eval', action='store_true', help='Run evaluation')
    parser.add_argument('--visualize', action='store_true', help='Generate visualizations')
    parser.add_argument('--all', action='store_true', help='Run everything (train + eval + visualize)')

    args = parser.parse_args()

    # If no arguments provided, show help
    if not (args.train or args.eval or args.visualize or args.all):
        parser.print_help()
        print("\nExample usage:")
        print("  python run_all.py --all           # Run everything")
        print("  python run_all.py --train         # Only training")
        print("  python run_all.py --eval          # Only evaluation")
        print("  python run_all.py --visualize     # Only visualization")
        return

    overall_start = time.time()

    # Run training
    if args.train or args.all:
        success = run_all_experiments()
        if not success and args.all:
            print("\n✗ Training failed, skipping evaluation and visualization")
            return

    # Run evaluation
    if args.eval or args.all:
        run_evaluation()

    # Run visualization
    if args.visualize or args.all:
        run_visualization()

    # Final summary
    overall_time = time.time() - overall_start
    hours = int(overall_time // 3600)
    minutes = int((overall_time % 3600) // 60)
    seconds = int(overall_time % 60)

    print("\n" + "="*60)
    print("PROJECT COMPLETED!")
    print("="*60)
    print(f"Total execution time: {hours}h {minutes}m {seconds}s")
    print("\nNext steps:")
    print("1. Check TensorBoard: tensorboard --logdir ../logs")
    print("2. Review plots in: ../plots/")
    print("3. Check summary table: ../results/summary_table.csv")
    print("4. Write your report!")
    print("="*60 + "\n")


if __name__ == '__main__':
    main()

