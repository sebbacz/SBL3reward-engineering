from stable_baselines3 import PPO, DQN, A2C, SAC
import gymnasium as gym
from utils import load_config
from stable_baselines3.common.callbacks import CheckpointCallback
import os


def train_baseline(cfg_path="../config/config_baseline.yaml"):
    cfg = load_config(cfg_path)

    # Algorithm mapping
    algo_map = {
        "PPO": PPO,
        "DQN": DQN,
        "A2C": A2C,
        "SAC": SAC
    }

    # Create directories
    os.makedirs(f"../results/baseline", exist_ok=True)

    for trial in range(cfg['num_trials']):
        print(f"\n{'='*50}")
        print(f"Training Baseline - Trial {trial + 1}/{cfg['num_trials']}")
        print(f"{'='*50}\n")

        # Create environment
        env = gym.make(cfg['environment'])

        # Pick Algorithm
        algo_class = algo_map[cfg['algorithm']]

        # Create model with tensorboard logging
        model = algo_class(
            "MlpPolicy",
            env,
            verbose=1,
            tensorboard_log=f"../logs/baseline/{cfg['algorithm']}_trial{trial + 1}/"
        )

        # Create checkpoint callback
        cb = CheckpointCallback(
            save_freq=cfg["checkpoint_freq"],
            save_path=f"../logs/baseline/{cfg['algorithm']}_trial{trial + 1}/checkpoints/"
        )

        # Train the model
        model.learn(total_timesteps=cfg["timesteps"], callback=cb)

        # Save final model
        model.save(f"../results/baseline/{cfg['algorithm']}_trial{trial + 1}")

        # Close environment
        env.close()

        print(f"\nTrial {trial + 1} completed!")


if __name__ == '__main__':
    train_baseline()
