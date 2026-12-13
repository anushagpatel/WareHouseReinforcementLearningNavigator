"""Warehouse robot navigation with tabular Q-learning on a custom Gymnasium environment."""
import gymnasium as gym

from .env import WarehouseGridEnv, ACTION_NAMES, ACTION_ARROWS, DEFAULT_OBSTACLES
from .agent import QLearningAgent
from .training import (train, evaluate, run_episode, run_random_agent, moving_average,
                       shortest_path_length, optimal_return, convergence_episode)

ENV_ID = "WarehouseGrid-v0"
MAX_EPISODE_STEPS = 50

if ENV_ID not in gym.registry:
    gym.register(id=ENV_ID, entry_point="gridworld.env:WarehouseGridEnv",
                 max_episode_steps=MAX_EPISODE_STEPS)

__all__ = ["WarehouseGridEnv", "QLearningAgent", "ENV_ID", "MAX_EPISODE_STEPS",
           "ACTION_NAMES", "ACTION_ARROWS", "DEFAULT_OBSTACLES",
           "train", "evaluate", "run_episode", "run_random_agent", "moving_average",
           "shortest_path_length", "optimal_return", "convergence_episode"]
