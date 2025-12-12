import re
from typing import List, Optional

import gymnasium as gym

from utils import get_algo_class


def _infer_algo_from_path(model_path: str) -> Optional[str]:
    """Infer algorithm name from the path, if possible."""
    upper = model_path.upper()
    for name in ("PPO", "DQN", "A2C", "SAC"):
        if name in upper:
            return name
    return None


def evaluate(
    model_path: str,
    env_id: str,
    algorithm: Optional[str] = None,
    episodes: int = 10,
    render: bool = False,
) -> List[float]:
    """Evaluate a trained SB3 model deterministically and return episode returns."""

    algo_name = (algorithm or _infer_algo_from_path(model_path) or "DQN").upper()
    Algo = get_algo_class(algo_name)
    model = Algo.load(model_path)

    env = gym.make(env_id, render_mode="human" if render else None)
    returns: List[float] = []

    for ep in range(int(episodes)):
        obs, _ = env.reset()
        terminated = truncated = False
        ep_ret = 0.0

        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_ret += float(reward)

        returns.append(ep_ret)

    env.close()
    return returns


if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("model_path")
    parser.add_argument("env_id")
    parser.add_argument("--algorithm", default=None)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()

    rets = evaluate(
        model_path=args.model_path,
        env_id=args.env_id,
        algorithm=args.algorithm,
        episodes=args.episodes,
        render=args.render,
    )
    print(f"Episode returns: {rets}")
    if rets:
        print(f"Mean return: {sum(rets)/len(rets):.2f}")
