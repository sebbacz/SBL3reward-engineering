import os
from typing import List

import gymnasium as gym
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from custom_env_wrapper import CustomRewardWrapper
from utils import ensure_dir, get_algo_class, load_config, trial_seeds


def _parse_algorithms(cfg) -> List[str]:
    """Extension config can specify one or multiple algorithms.

    Supported keys:
    - algorithms: ["PPO", "A2C"]
    - extension_algorithm: "PPO"
    - algorithm: "DQN" (fallback)
    """
    if isinstance(cfg.get("algorithms"), list) and cfg["algorithms"]:
        return [str(a) for a in cfg["algorithms"]]
    if cfg.get("extension_algorithm"):
        return [str(cfg["extension_algorithm"])]
    return [str(cfg.get("algorithm", "PPO"))]


def train_extension(cfg_path: str = "config/config_extension.yaml"):
    """Train extension models (e.g., compare another algorithm) on the custom reward env."""
    cfg = load_config(cfg_path)

    env_id = cfg.get("environment", "CartPole-v1")
    timesteps = int(cfg.get("timesteps", 200_000))
    checkpoint_freq = int(cfg.get("checkpoint_freq", 10_000))
    num_trials = int(cfg.get("num_trials", 3))
    seed_base = int(cfg.get("seed_base", 2000))

    algorithms = _parse_algorithms(cfg)

    ensure_dir("logs/extension")
    ensure_dir("results/extension")

    for algo_name in algorithms:
        Algo = get_algo_class(algo_name)

        for trial_idx, seed in enumerate(trial_seeds(num_trials, seed_base=seed_base), start=1):
            run_dir = ensure_dir(f"logs/extension/{algo_name}_trial{trial_idx}")
            mon_path = os.path.join(run_dir, "monitor.csv")

            env = gym.make(env_id)

            if bool(cfg.get("use_custom_reward", True)):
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

            out_path = os.path.join("results/extension", f"{algo_name}_trial{trial_idx}")
            model.save(out_path)
            env.close()


if __name__ == "__main__":
    train_extension()
