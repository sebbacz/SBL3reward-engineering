import gymnasium as gym
from stable_baselines3 import PPO, DQN, A2C, SAC
import numpy as np
import os


def evaluate(model_path, env_id, episodes=10, deterministic=True, render=False):
    # Determine algorithm from model path
    algo_name = None
    for name in ['PPO', 'DQN', 'A2C', 'SAC']:
        if name in model_path:
            algo_name = name
            break

    if algo_name is None:
        raise ValueError("Could not determine algorithm from model path")

    # Algorithm mapping
    algo_map = {
        "PPO": PPO,
        "DQN": DQN,
        "A2C": A2C,
        "SAC": SAC
    }

    # Load model
    algo_class = algo_map[algo_name]
    model = algo_class.load(model_path)

    # Create environment
    if render:
        env = gym.make(env_id, render_mode="human")
    else:
        env = gym.make(env_id)

    # Evaluation metrics
    episode_rewards = []
    episode_lengths = []

    for episode in range(episodes):
        obs, info = env.reset()
        done = False
        truncated = False
        episode_reward = 0
        episode_length = 0

        while not (done or truncated):
            # Predict action with model (deterministic=True means no exploration)
            action, _states = model.predict(obs, deterministic=deterministic)

            # Apply action to environment
            obs, reward, done, truncated, info = env.step(action)

            episode_reward += reward
            episode_length += 1

        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)

        print(f"Episode {episode + 1}/{episodes} - Reward: {episode_reward:.2f}, Length: {episode_length}")

    env.close()

    # Calculate statistics
    metrics = {
        'mean_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards),
        'mean_length': np.mean(episode_lengths),
        'std_length': np.std(episode_lengths),
        'min_reward': np.min(episode_rewards),
        'max_reward': np.max(episode_rewards),
        'all_rewards': episode_rewards,
        'all_lengths': episode_lengths
    }

    print(f"\n{'='*50}")
    print(f"Evaluation Results ({episodes} episodes)")
    print(f"{'='*50}")
    print(f"Mean Reward: {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f}")
    print(f"Mean Length: {metrics['mean_length']:.2f} ± {metrics['std_length']:.2f}")
    print(f"Min Reward: {metrics['min_reward']:.2f}")
    print(f"Max Reward: {metrics['max_reward']:.2f}")
    print(f"{'='*50}\n")

    return metrics


def evaluate_all_models(base_path, env_id, episodes=10):
    """
    Evaluate all models in a directory structure.

    Args:
        base_path: Base path containing model directories (e.g., '../results/')
        env_id: Environment ID
        episodes: Number of episodes per evaluation

    Returns:
        Dictionary with all evaluation results
    """
    results = {}

    for experiment_type in ['baseline', 'custom', 'extension']:
        exp_path = os.path.join(base_path, experiment_type)
        if not os.path.exists(exp_path):
            continue

        results[experiment_type] = {}

        # Find all model files
        model_files = [f for f in os.listdir(exp_path) if f.endswith('.zip')]

        for model_file in model_files:
            model_path = os.path.join(exp_path, model_file.replace('.zip', ''))
            trial_name = model_file.replace('.zip', '')

            print(f"\nEvaluating {experiment_type}/{trial_name}...")

            try:
                metrics = evaluate(model_path, env_id, episodes=episodes)
                results[experiment_type][trial_name] = metrics
            except Exception as e:
                print(f"Error evaluating {model_path}: {e}")

    return results


if __name__ == '__main__':
    # Example usage
    import argparse

    parser = argparse.ArgumentParser(description='Evaluate trained RL models')
    parser.add_argument('--model_path', type=str, help='Path to model file (without .zip)')
    parser.add_argument('--env_id', type=str, default='CartPole-v1', help='Environment ID')
    parser.add_argument('--episodes', type=int, default=10, help='Number of evaluation episodes')
    parser.add_argument('--render', action='store_true', help='Render the environment')
    parser.add_argument('--eval_all', action='store_true', help='Evaluate all models in results directory')

    args = parser.parse_args()

    if args.eval_all:
        results = evaluate_all_models('../results', args.env_id, args.episodes)
    elif args.model_path:
        evaluate(args.model_path, args.env_id, args.episodes, render=args.render)
    else:
        print("Please provide either --model_path or --eval_all")
