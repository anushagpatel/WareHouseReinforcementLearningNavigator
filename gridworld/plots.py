"""Plotting helpers (matplotlib)."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

from .training import moving_average
from .env import UP, DOWN, LEFT, RIGHT

COLORS = {500: "#257de0", 1000: "#f47230", 2000: "#00b894"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
OPT_COLOR = "#191919"

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlesize": 12, "font.size": 10, "legend.frameon": False,
})


def _color(n):
    return COLORS.get(n, "#6a4ce2")


def plot_episode_rewards(results, optimal_return=None, window=100):
    """Total (cumulative) reward per episode for each budget, with the 100-episode moving average."""
    budgets = list(results)
    fig, axes = plt.subplots(1, len(budgets), figsize=(5 * len(budgets), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, n in zip(axes, budgets):
        runs = results[n]
        r0 = runs[0]["hist"]["rewards"]
        mean_ma = np.mean([moving_average(r["hist"]["rewards"], window) for r in runs], axis=0)
        ax.plot(np.arange(1, n + 1), r0, color=_color(n), alpha=0.25, lw=0.8, label="episode reward (seed 0)")
        ax.plot(np.arange(1, n + 1), mean_ma, color=_color(n), lw=2, label=f"{window}-ep moving avg (mean of {len(runs)} seeds)")
        if optimal_return is not None:
            ax.axhline(optimal_return, color=OPT_COLOR, ls="--", lw=1)
            ax.text(n, optimal_return + 3, f"optimal = {optimal_return:g}", ha="right", va="bottom", color=MUTED, fontsize=9)
        ax.set(title=f"{n:,} training episodes", xlabel="Episode")
        ax.legend(loc="lower right", fontsize=8)
    axes[0].set_ylabel("Cumulative reward in episode")
    fig.suptitle("Cumulative reward per episode", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_moving_average_comparison(results, optimal_return=None, window=100):
    fig, ax = plt.subplots(figsize=(9, 4))
    for n, runs in results.items():
        mas = np.array([moving_average(r["hist"]["rewards"], window) for r in runs])
        m, s = mas.mean(0), mas.std(0)
        x = np.arange(1, n + 1)
        ax.fill_between(x, m - s, m + s, color=_color(n), alpha=0.15, lw=0)
        ax.plot(x, m, color=_color(n), lw=2, label=f"{n:,} episodes")
    if optimal_return is not None:
        ax.axhline(optimal_return, color=OPT_COLOR, ls="--", lw=1)
        ax.text(5, optimal_return - 7, f"optimal return = {optimal_return:g}", color=MUTED, fontsize=9)
    ax.set(title=f"Moving average reward ({window} episodes), mean ± 1 SD over seeds",
           xlabel="Episode", ylabel=f"{window}-episode moving avg reward")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def plot_eval_steps(results, optimal_steps, step_limit=50, zoom=300):
    """Left: greedy steps-to-goal checked during training. Right: final evaluation steps per budget."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [2, 1]})
    for n, runs in results.items():
        pts = runs[0]["hist"]["eval_points"]
        steps = np.array([r["hist"]["eval_steps"] for r in runs])
        ax1.plot(pts, steps.mean(0), color=_color(n), lw=2, label=f"{n:,} episodes")
    ax1.axhline(optimal_steps, color=OPT_COLOR, ls="--", lw=1)
    ax1.text(5, optimal_steps - 3.5, f"shortest path (BFS) = {optimal_steps}", color=MUTED, fontsize=9)
    every = int(pts[1] - pts[0]) if len(pts) > 1 else 1
    ax1.set(title=f"Greedy steps to goal during training (checked every {every} eps, first {zoom})",
            xlabel="Training episode", ylabel=f"Steps (failures count as {step_limit})",
            ylim=(0, step_limit + 2), xlim=(0, zoom))
    ax1.legend()

    budgets = list(results)
    xs = np.arange(len(budgets))
    for i, n in enumerate(budgets):
        per_seed = [r["eval"]["steps"].mean() for r in results[n]]
        ax2.bar(i, np.mean(per_seed), width=0.55, color=_color(n))
        ax2.scatter(np.full(len(per_seed), i) + np.linspace(-0.12, 0.12, len(per_seed)), per_seed,
                    color="white", edgecolor=TEXT, s=28, zorder=3)
        ax2.text(i, np.mean(per_seed) + 0.4, f"{np.mean(per_seed):.1f}", ha="center", color=TEXT, fontweight="bold")
    ax2.axhline(optimal_steps, color=OPT_COLOR, ls="--", lw=1)
    ax2.set_xticks(xs, [f"{n:,}" for n in budgets])
    ax2.set(title="Final evaluation: steps to goal", xlabel="Training episodes", ylabel="Mean steps (100 eval episodes)",
            ylim=(0, max(optimal_steps * 1.6, 1)))
    fig.tight_layout()
    return fig


def plot_eval_episode_steps(results, optimal_steps):
    """Steps needed to reach the goal in each of the 100 evaluation episodes (seed 0 agent per budget)."""
    fig, ax = plt.subplots(figsize=(9, 3.2))
    for n, runs in results.items():
        st = runs[0]["eval"]["steps"]
        ax.plot(np.arange(1, len(st) + 1), st, marker="o", ms=3, lw=1.5, color=_color(n), label=f"{n:,} episodes")
    ax.axhline(optimal_steps, color=OPT_COLOR, ls="--", lw=1)
    ax.set(title="Steps to reach the goal in each evaluation episode (seed 0)", xlabel="Evaluation episode",
           ylabel="Steps", ylim=(0, optimal_steps * 2))
    ax.legend(loc="upper right", ncol=3)
    fig.tight_layout()
    return fig


def plot_policy(agent, base_env, path=None, title="Learned policy", ax=None):
    """Grid with obstacles, greedy action arrows, a max-Q heat map and the greedy path."""
    n = base_env.size
    q = agent.q_table(n * n)
    V = q.max(1).reshape(n, n)
    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(4.6, 4.6))
    mask = np.zeros((n, n), bool)
    for o in base_env.obstacles:
        mask[o] = True
    Vm = np.ma.array(V, mask=mask)
    ax.imshow(Vm, cmap="Blues", vmin=V[~mask].min(), vmax=V[~mask].max())
    d = {UP: (0, -0.28), DOWN: (0, 0.28), LEFT: (-0.28, 0), RIGHT: (0.28, 0)}
    for r in range(n):
        for c in range(n):
            if (r, c) in base_env.obstacles:
                ax.add_patch(Rectangle((c - .5, r - .5), 1, 1, color="#3d405b"))
                ax.text(c, r, "shelf", ha="center", va="center", color="white", fontsize=8)
                continue
            if (r, c) == base_env.goal:
                ax.add_patch(Rectangle((c - .5, r - .5), 1, 1, color="#2a9d8f"))
                ax.text(c, r, "GOAL", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
                continue
            a = int(q[r * n + c].argmax())
            dx, dy = d[a]
            frac = (V[r, c] - V[~mask].min()) / max(1e-9, np.ptp(V[~mask]))
            ax.add_patch(FancyArrowPatch((c - dx, r - dy), (c + dx, r + dy), arrowstyle="-|>",
                                         mutation_scale=12, color="white" if frac > 0.55 else "#222222", lw=1.4))
    if path:
        ys, xs = zip(*path)
        ax.plot(xs, ys, color="#f47230", lw=3, alpha=0.85, zorder=4)
        ax.scatter([xs[0]], [ys[0]], s=120, color="#f47230", zorder=5, edgecolor="white", lw=2)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xlabel("column"); ax.set_ylabel("row")
    ax.grid(False)
    ax.set_title(title)
    if created:
        plt.tight_layout()
        return fig
    return ax
