"""Experiment runner: train with several episode budgets and seeds, then summarise."""
from __future__ import annotations

import numpy as np
import gymnasium as gym

from . import ENV_ID
from .agent import QLearningAgent
from .training import (train, evaluate, run_random_agent, shortest_path_length,
                       optimal_return, convergence_episode, moving_average)

DEFAULT_HPARAMS = dict(learning_rate=0.1, discount_factor=0.95,
                       initial_epsilon=1.0, final_epsilon=0.05)


def make_env(**env_kwargs):
    return gym.make(ENV_ID, **env_kwargs)


def run_config(n_episodes, seed, hparams=None, decay_fraction=0.5, eval_every=5,
               n_eval=100, env_kwargs=None):
    """Train one agent and evaluate it.

    Epsilon decays linearly from 1.0 to 0.05 over the first `decay_fraction` of the episodes,
    so each budget gets the same explore-then-exploit shape.
    """
    hp = {**DEFAULT_HPARAMS, **(hparams or {})}
    env = make_env(**(env_kwargs or {}))
    eval_env = make_env(**(env_kwargs or {}))
    decay = (hp["initial_epsilon"] - hp["final_epsilon"]) / max(1, decay_fraction * n_episodes)
    agent = QLearningAgent(env, epsilon_decay=decay, seed=seed, **hp)
    hist = train(agent, env, n_episodes, seed=seed * 100_000, eval_every=eval_every, eval_env=eval_env)
    ev = evaluate(agent, eval_env, n_episodes=n_eval)
    env.close(); eval_env.close()
    return agent, hist, ev


def run_experiments(budgets=(500, 1000, 2000), seeds=(0, 1, 2, 3, 4), env_kwargs=None, **kw):
    """Run every (budget, seed) pair. Returns (results, summary, reference)."""
    base = make_env(**(env_kwargs or {})).unwrapped
    opt_steps, opt_ret = shortest_path_length(base), optimal_return(base)
    results, summary = {}, []
    for n in budgets:
        runs = []
        for s in seeds:
            agent, hist, ev = run_config(n, s, env_kwargs=env_kwargs, **kw)
            conv = convergence_episode(hist["eval_points"], hist["eval_steps"], opt_steps)
            runs.append({"seed": s, "agent": agent, "hist": hist, "eval": ev, "converged_at": conv})
        results[n] = runs

        eval_success = np.mean([r["eval"]["successes"].mean() for r in runs])
        eval_steps = np.array([r["eval"]["steps"].mean() for r in runs])
        eval_ret = np.array([r["eval"]["rewards"].mean() for r in runs])
        last100 = np.array([r["hist"]["rewards"][-100:].mean() for r in runs])
        convs = [r["converged_at"] for r in runs]
        summary.append({
            "episodes": n,
            "eval_success_rate": float(eval_success),
            "eval_steps_mean": float(eval_steps.mean()), "eval_steps_std": float(eval_steps.std()),
            "eval_return_mean": float(eval_ret.mean()),
            "optimal_runs": int(sum(np.isclose(eval_steps, opt_steps))), "n_runs": len(runs),
            "train_reward_last100": float(last100.mean()),
            "converged_at_mean": float(np.mean([c for c in convs if c is not None])) if any(c is not None for c in convs) else None,
            "train_time_s": float(np.mean([r["hist"]["train_time_s"] for r in runs])),
        })

    rnd = run_random_agent(make_env(**(env_kwargs or {})), n_episodes=500)
    reference = {"optimal_steps": opt_steps, "optimal_return": opt_ret,
                 "random_success_rate": float(rnd["successes"].mean()),
                 "random_return_mean": float(rnd["rewards"].mean()),
                 "random_steps_mean": float(rnd["steps"].mean())}
    return results, summary, reference


def mean_curve(runs, key="rewards"):
    return np.mean([r["hist"][key] for r in runs], axis=0)


def mean_ma(runs, key="rewards", window=100):
    return np.mean([moving_average(r["hist"][key], window) for r in runs], axis=0)
