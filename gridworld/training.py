"""Training and evaluation loops (extended from Assignment 1) plus analysis helpers."""
from __future__ import annotations

import time
from collections import deque

import numpy as np

from .env import _MOVES


def run_episode(agent, env, seed=None, greedy=False, learn=True):
    """Play one episode. Returns (total_reward, steps, success, path_of_positions)."""
    obs, info = env.reset(seed=seed)
    path = [info["position"]]
    total, steps, done = 0.0, 0, False
    while not done:
        action = agent.get_action(obs, greedy=greedy)
        next_obs, reward, terminated, truncated, info = env.step(action)
        if learn:
            agent.update(obs, action, reward, terminated, next_obs)
        obs = next_obs
        total += reward
        steps += 1
        path.append(info["position"])
        done = terminated or truncated
    return total, steps, bool(info.get("is_success", False)), path


def train(agent, env, n_episodes, seed=42, eval_every=None, eval_env=None):
    """Train for n_episodes.

    Returns a dict of per-episode arrays. If eval_every is set, the greedy policy is
    tested every eval_every episodes and the steps it needs to reach the goal are
    recorded (the step limit if it fails), which tracks how fast the policy improves.
    """
    rewards, steps, successes = [], [], []
    eval_points, eval_steps, eval_success = [], [], []
    t0 = time.perf_counter()
    for ep in range(n_episodes):
        r, s, ok, _ = run_episode(agent, env, seed=seed + ep, greedy=False, learn=True)
        agent.decay_epsilon()
        rewards.append(r); steps.append(s); successes.append(ok)
        if eval_every and (ep + 1) % eval_every == 0:
            _, es, eok, _ = run_episode(agent, eval_env or env, greedy=True, learn=False)
            eval_points.append(ep + 1); eval_steps.append(es); eval_success.append(eok)
    return {
        "rewards": np.array(rewards), "steps": np.array(steps),
        "successes": np.array(successes, dtype=bool),
        "eval_points": np.array(eval_points), "eval_steps": np.array(eval_steps),
        "eval_success": np.array(eval_success, dtype=bool),
        "train_time_s": time.perf_counter() - t0,
    }


def evaluate(agent, env, n_episodes=100, seed=10_000):
    """Greedy policy, no exploration and no learning."""
    rewards, steps, successes, paths = [], [], [], []
    for ep in range(n_episodes):
        r, s, ok, p = run_episode(agent, env, seed=seed + ep, greedy=True, learn=False)
        rewards.append(r); steps.append(s); successes.append(ok); paths.append(p)
    return {"rewards": np.array(rewards), "steps": np.array(steps),
            "successes": np.array(successes, dtype=bool), "paths": paths}


def run_random_agent(env, n_episodes=100, seed=42):
    """Uniform-random policy baseline."""
    env.action_space.seed(seed)
    rewards, steps, successes = [], [], []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + ep)
        done, total, n = False, 0.0, 0
        while not done:
            obs, r, term, trunc, info = env.step(env.action_space.sample())
            total += r; n += 1; done = term or trunc
        rewards.append(total); steps.append(n); successes.append(info["is_success"])
    return {"rewards": np.array(rewards), "steps": np.array(steps),
            "successes": np.array(successes, dtype=bool)}


def moving_average(x, window=100):
    """Trailing moving average (uses fewer points at the start)."""
    x = np.asarray(x, dtype=float)
    c = np.cumsum(np.insert(x, 0, 0.0))
    idx = np.arange(1, len(x) + 1)
    lo = np.maximum(0, idx - window)
    return (c[idx] - c[lo]) / (idx - lo)


def shortest_path_length(base_env):
    """Breadth-first search on the grid: the true minimum number of moves from start to goal.

    Used as ground truth to check whether the learned policy is optimal.
    Returns None if the goal can't be reached.
    """
    start, goal, n, blocked = base_env.start, base_env.goal, base_env.size, base_env.obstacles
    dist = {start: 0}
    q = deque([start])
    while q:
        cur = q.popleft()
        if cur == goal:
            return dist[cur]
        for dr, dc in _MOVES.values():
            nxt = (cur[0] + dr, cur[1] + dc)
            if 0 <= nxt[0] < n and 0 <= nxt[1] < n and nxt not in blocked and nxt not in dist:
                dist[nxt] = dist[cur] + 1
                q.append(nxt)
    return None


def optimal_return(base_env):
    """Best possible episode return: (L - 1) valid moves, then the goal move."""
    L = shortest_path_length(base_env)
    return None if L is None else (L - 1) * base_env.step_reward + base_env.goal_reward


def convergence_episode(eval_points, eval_steps, optimal_steps):
    """First checkpoint after which the greedy policy stays optimal for the rest of training."""
    ok = np.asarray(eval_steps) == optimal_steps
    for i in range(len(ok)):
        if ok[i:].all():
            return int(eval_points[i])
    return None
