"""Warehouse GridWorld: a custom Gymnasium environment.

A mobile robot starts at a charging dock and has to reach a picking station
while avoiding shelving units. The defaults follow the assignment spec:

* 5 x 5 grid, start (0, 0), goal (4, 4), three obstacles
* 4 actions: Up, Down, Left, Right
* rewards: +10 goal, -1 valid move, -5 obstacle hit, -5 move off the grid
* an episode ends at the goal (terminated) or after 50 steps (truncated by
  the TimeLimit wrapper that ``gym.make("WarehouseGrid-v0")`` adds)

Optional extension (off by default, so the spec is unchanged): ``slip_prob``
makes a move drift sideways with that probability, like wheel slip on a dusty
warehouse floor.

If the robot hits an obstacle or the wall it stays where it is, and the move
still counts as a step.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import gymnasium as gym
from gymnasium import spaces

UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
ACTION_NAMES = {UP: "Up", DOWN: "Down", LEFT: "Left", RIGHT: "Right"}
ACTION_ARROWS = {UP: "↑", DOWN: "↓", LEFT: "←", RIGHT: "→"}
_MOVES = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1)}

DEFAULT_OBSTACLES = ((1, 1), (2, 3), (3, 1))


class WarehouseGridEnv(gym.Env):
    """Grid navigation with obstacles. Observation is the cell index ``row * size + col``."""

    metadata = {"render_modes": ["ansi", "rgb_array"], "render_fps": 4}

    def __init__(
        self,
        size: int = 5,
        start: tuple[int, int] = (0, 0),
        goal: tuple[int, int] = (4, 4),
        obstacles: Iterable[tuple[int, int]] = DEFAULT_OBSTACLES,
        goal_reward: float = 10.0,
        step_reward: float = -1.0,
        obstacle_reward: float = -5.0,
        wall_reward: float = -5.0,
        slip_prob: float = 0.0,
        render_mode: str | None = None,
    ):
        self.size = int(size)
        self.start = tuple(start)
        self.goal = tuple(goal)
        self.obstacles = frozenset(tuple(o) for o in obstacles)
        self.goal_reward = goal_reward
        self.step_reward = step_reward
        self.obstacle_reward = obstacle_reward
        self.wall_reward = wall_reward
        if not 0.0 <= slip_prob < 1.0:
            raise ValueError("slip_prob must be in [0, 1)")
        self.slip_prob = float(slip_prob)
        self._validate()

        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Discrete(self.size * self.size)
        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode
        self.pos = self.start

    # ------------------------------------------------------------------ helpers
    def _validate(self):
        cells = [self.start, self.goal, *self.obstacles]
        for r, c in cells:
            if not (0 <= r < self.size and 0 <= c < self.size):
                raise ValueError(f"cell {(r, c)} is outside the {self.size}x{self.size} grid")
        if self.start in self.obstacles or self.goal in self.obstacles:
            raise ValueError("start and goal must not be obstacles")
        if self.start == self.goal:
            raise ValueError("start and goal must differ")

    def to_state(self, pos: tuple[int, int]) -> int:
        return pos[0] * self.size + pos[1]

    def to_pos(self, state: int) -> tuple[int, int]:
        return divmod(int(state), self.size)

    def _info(self, event: str = "reset") -> dict:
        return {"position": self.pos, "event": event, "is_success": self.pos == self.goal}

    # ---------------------------------------------------------------- core API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.pos = self.start
        return self.to_state(self.pos), self._info()

    def step(self, action: int):
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action {action!r}")
        action = int(action)
        slipped = False
        if self.slip_prob > 0 and self.np_random.random() < self.slip_prob:
            # wheel slip: the robot drifts sideways (perpendicular to the command)
            action = int(self.np_random.choice([LEFT, RIGHT] if action in (UP, DOWN) else [UP, DOWN]))
            slipped = True
        dr, dc = _MOVES[action]
        r, c = self.pos[0] + dr, self.pos[1] + dc

        if not (0 <= r < self.size and 0 <= c < self.size):
            reward, event = self.wall_reward, "wall"          # stays in place
        elif (r, c) in self.obstacles:
            reward, event = self.obstacle_reward, "obstacle"  # stays in place
        else:
            self.pos = (r, c)
            if self.pos == self.goal:
                reward, event = self.goal_reward, "goal"
            else:
                reward, event = self.step_reward, "move"

        terminated = self.pos == self.goal
        info = self._info(event)
        info["slipped"] = slipped
        return self.to_state(self.pos), float(reward), terminated, False, info

    # ---------------------------------------------------------------- rendering
    def render(self):
        if self.render_mode == "ansi":
            return self._render_ansi()
        if self.render_mode == "rgb_array":
            return self._render_rgb()
        return None

    def _render_ansi(self) -> str:
        rows = []
        for r in range(self.size):
            row = []
            for c in range(self.size):
                cell = (r, c)
                if cell == self.pos:
                    row.append("R")
                elif cell == self.goal:
                    row.append("G")
                elif cell in self.obstacles:
                    row.append("#")
                elif cell == self.start:
                    row.append("S")
                else:
                    row.append(".")
            rows.append(" ".join(row))
        return "\n".join(rows)

    def _render_rgb(self, cell_px: int = 40) -> np.ndarray:
        colors = {"empty": (240, 244, 248), "obstacle": (61, 64, 91),
                  "goal": (42, 157, 143), "start": (152, 193, 217), "robot": (224, 122, 63)}
        img = np.zeros((self.size * cell_px, self.size * cell_px, 3), dtype=np.uint8)
        for r in range(self.size):
            for c in range(self.size):
                cell = (r, c)
                key = ("robot" if cell == self.pos else "goal" if cell == self.goal
                       else "obstacle" if cell in self.obstacles
                       else "start" if cell == self.start else "empty")
                img[r * cell_px + 1:(r + 1) * cell_px - 1, c * cell_px + 1:(c + 1) * cell_px - 1] = colors[key]
        return img
