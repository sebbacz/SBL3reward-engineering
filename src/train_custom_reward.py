import os

import gymnasium as gym
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from custom_env_wrapper import CustomRewardWrapper
from utils import ensure_dir, get_algo_class, load_config, trial_seeds


def train_custom(cfg_path: str = "config/config_custom.yaml"):
    """Train an agent on a custom-shaped reward."""
    cfg = load_config(cfg_path)

    env_id = cfg.get("environment", "CartPole-v1")
    algo_name = cfg.get("algorithm", "DQN")
    timesteps = int(cfg.get("timesteps", 200_000))
    checkpoint_freq = int(cfg.get("checkpoint_freq", 10_000))
    num_trials = int(cfg.get("num_trials", 3))
    seed_base = int(cfg.get("seed_base", 1000))

    Algo = get_algo_class(algo_name)

    ensure_dir("logs/custom")
    ensure_dir("results/custom")

    for trial_idx, seed in enumerate(trial_seeds(num_trials, seed_base=seed_base), start=1):
        run_dir = ensure_dir(f"logs/custom/{algo_name}_trial{trial_idx}")
        mon_path = os.path.join(run_dir, "monitor.csv")

        env = gym.make(env_id)
        env = CustomRewardWrapper(env, cfg)
        env = Monitor(env, filename=mon_path)
        env.reset(seed=seed)

        model = Algo(
            "MlpPolicy",
            env,
            verbose=1,
            tensorboard_log=run_dir,
            seed=seed,
        )

        cb = CheckpointCallback(
            save_freq=checkpoint_freq,
            save_path=ensure_dir(os.path.join(run_dir, "checkpoints")),
            name_prefix=f"{algo_name}_trial{trial_idx}",
        )

        model.learn(total_timesteps=timesteps, callback=cb)

        out_path = os.path.join("results/custom", f"{algo_name}_trial{trial_idx}")
        model.save(out_path)
        env.close()


if __name__ == "__main__":
    train_custom()
