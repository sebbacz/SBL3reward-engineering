import os
from typing import Dict, Type

import yaml


def load_config(path: str) -> dict:
    """Load a YAML config file."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def ensure_dir(path: str) -> str:
    """Create a directory if it doesn't exist and return the path."""
    os.makedirs(path, exist_ok=True)
    return path


def get_algo_class(name: str):
    """Map an algorithm name (e.g. 'DQN') to a Stable Baselines3 class."""
    from stable_baselines3 import PPO, DQN, A2C, SAC

    lookup = {
        "PPO": PPO,
        "DQN": DQN,
        "A2C": A2C,
        "SAC": SAC,
    }
    key = (name or "").strip().upper()
    if key not in lookup:
        raise ValueError(f"Unsupported algorithm '{name}'. Choose one of: {sorted(lookup)}")
    return lookup[key]


def trial_seeds(num_trials: int, seed_base: int = 0):
    """Deterministic seed list for multiple trials."""
    return [int(seed_base) + i for i in range(int(num_trials))]
