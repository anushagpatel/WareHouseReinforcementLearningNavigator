"""Tabular Q-learning agent, carried over from Assignment 1 with save/load and policy helpers added."""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np


class QLearningAgent:
    """Epsilon-greedy tabular Q-learning.

    Works with any environment that has a Discrete action space and hashable
    observations. The epsilon schedule decays linearly once per episode.
    """

    def __init__(self, env, learning_rate=0.1, discount_factor=0.95,
                 initial_epsilon=1.0, epsilon_decay=0.001, final_epsilon=0.05, seed=42):
        self.env = env
        self.n_actions = env.action_space.n
        self.q_values = defaultdict(lambda: np.zeros(self.n_actions))
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = initial_epsilon
        self.epsilon_decay = epsilon_decay
        self.final_epsilon = final_epsilon
        self.rng = np.random.default_rng(seed)
        self.training_error = []

    def get_action(self, obs, greedy=False):
        """Epsilon-greedy action. With greedy=True there is no exploration (used for evaluation)."""
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        q = self.q_values[obs]
        return int(self.rng.choice(np.flatnonzero(q == q.max())))

    def update(self, obs, action, reward, terminated, next_obs):
        """One temporal-difference update. Only true termination zeroes the future value."""
        future_q = 0.0 if terminated else np.max(self.q_values[next_obs])
        td_target = reward + self.gamma * future_q
        td_error = td_target - self.q_values[obs][action]
        self.q_values[obs][action] += self.lr * td_error
        self.training_error.append(td_error)

    def decay_epsilon(self):
        self.epsilon = max(self.final_epsilon, self.epsilon - self.epsilon_decay)

    # ---------------------------------------------------------------- helpers
    def q_table(self, n_states: int) -> np.ndarray:
        """Dense (n_states, n_actions) copy of the Q-table."""
        return np.array([self.q_values[s] if s in self.q_values else np.zeros(self.n_actions)
                         for s in range(n_states)])

    def greedy_policy(self, n_states: int) -> np.ndarray:
        """Best action per state (argmax; ties resolve to the lowest index)."""
        return self.q_table(n_states).argmax(axis=1)

    def save(self, path: str):
        data = {"q_values": {str(k): v.tolist() for k, v in self.q_values.items()},
                "lr": self.lr, "gamma": self.gamma, "epsilon": self.epsilon}
        with open(path, "w") as f:
            json.dump(data, f)

    def load(self, path: str):
        with open(path) as f:
            data = json.load(f)
        self.q_values.clear()
        for k, v in data["q_values"].items():
            self.q_values[int(k)] = np.array(v)
        self.epsilon = data.get("epsilon", self.final_epsilon)
