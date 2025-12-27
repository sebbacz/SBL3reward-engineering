from custom_env_wrapper import CustomRewardWrapper
from stable_baselines3 import PPO, DQN, A2C, SAC
from utils import load_config
import gymnasium as gym
from stable_baselines3.common.callbacks import CheckpointCallback
import os


def train_extension(cfg_path="../config/config_extension.yaml"):

    cfg = load_config(cfg_path)

    # Algorithm mapping
    algo_map = {
        "PPO": PPO,
        "DQN": DQN,
        "A2C": A2C,
        "SAC": SAC
    }

    # Create directories
    os.makedirs(f"../results/extension", exist_ok=True)

    # Get number of trials from config, default to 3 if not specified
    num_trials = cfg.get('num_trials', 3)

    for trial in range(num_trials):
        print(f"\n{'='*50}")
        print(f"Training Extension - Trial {trial + 1}/{num_trials}")
        print(f"{'='*50}\n")

        # Create environment with custom reward wrapper
        env = gym.make(cfg['environment'])
        env = CustomRewardWrapper(env, cfg)

        # Pick Algorithm
        algo_class = algo_map[cfg['algorithm']]

        # Create model with tensorboard logging
        model = algo_class(
            "MlpPolicy",
            env,
            verbose=1,
            tensorboard_log=f"../logs/extension/{cfg['algorithm']}_trial{trial + 1}/"
        )

        # Create checkpoint callback
        cb = CheckpointCallback(
            save_freq=cfg["checkpoint_freq"],
            save_path=f"../logs/extension/{cfg['algorithm']}_trial{trial + 1}/checkpoints/"
        )

        # Train the model
        model.learn(total_timesteps=cfg["timesteps"], callback=cb)

        # Save final model
        model.save(f"../results/extension/{cfg['algorithm']}_trial{trial + 1}")

        # Close environment
        env.close()

        print(f"\nTrial {trial + 1} completed!")


if __name__ == '__main__':
    train_extension()
