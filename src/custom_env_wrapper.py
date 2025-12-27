import gymnasium as gym
from gymnasium import RewardWrapper
import numpy as np


class CustomRewardWrapper(RewardWrapper):

    def __init__(self, env: gym.Env, cfg: dict):
        super().__init__(env)
        self.cfg = cfg

    def reward(self, reward: float) -> float:
        # Get current state: [cart_position, cart_velocity, pole_angle, pole_angular_velocity]
        state = self.env.unwrapped.state

        if state is None:
            return reward

        cart_position, cart_velocity, pole_angle, pole_angular_velocity = state

        # Reward components:
        # 1. Base reward for staying alive
        base_reward = 1.0

        # 2. Angle penalty - encourage keeping pole upright (angle close to 0)
        # Penalize based on absolute angle
        angle_penalty = -abs(pole_angle) * 10.0

        # 3. Position penalty - encourage staying near center
        # Penalize based on distance from center
        position_penalty = -abs(cart_position) * 1.0

        # 4. Angular velocity penalty - encourage stability
        # Penalize high angular velocities
        angular_velocity_penalty = -abs(pole_angular_velocity) * 1.0


        stability_bonus = 0.0
        if abs(pole_angle) < 0.1 and abs(cart_position) < 0.5:
            stability_bonus = 2.0

        # Combine all components
        custom_reward = (
            base_reward +
            angle_penalty +
            position_penalty +
            angular_velocity_penalty +
            stability_bonus
        )

        return custom_reward
