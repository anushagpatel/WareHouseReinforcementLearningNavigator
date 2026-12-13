"""Train with 500 / 1,000 / 2,000 episodes over 5 seeds, then save figures and a results table.

Usage:  python scripts/run_experiments.py  [--seeds 5] [--out results]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")

from gridworld.experiments import run_experiments
from gridworld import plots


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--out", default="results")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    results, summary, ref = run_experiments(seeds=tuple(range(args.seeds)))
    figs = {
        "episode_rewards.png": plots.plot_episode_rewards(results, ref["optimal_return"]),
        "moving_average_comparison.png": plots.plot_moving_average_comparison(results, ref["optimal_return"]),
        "eval_steps.png": plots.plot_eval_steps(results, ref["optimal_steps"]),
        "eval_episode_steps.png": plots.plot_eval_episode_steps(results, ref["optimal_steps"]),
    }
    best = results[2000][0]
    figs["policy_2000.png"] = plots.plot_policy(best["agent"], best["agent"].env.unwrapped,
                                                path=best["eval"]["paths"][0], title="Learned policy (2,000 episodes)")
    for name, fig in figs.items():
        fig.savefig(os.path.join(args.out, name), dpi=160, bbox_inches="tight")
    best["agent"].save(os.path.join(args.out, "q_table_2000.json"))

    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({"reference": ref, "summary": summary}, f, indent=2)

    print(f"Shortest path: {ref['optimal_steps']} steps | optimal return: {ref['optimal_return']}")
    print(f"Random policy: success {ref['random_success_rate']:.0%}, mean return {ref['random_return_mean']:.1f}")
    print(f"{'episodes':>8} {'success':>8} {'steps':>12} {'return':>7} {'optimal':>8} {'last100':>8} {'conv@':>7} {'time':>6}")
    for s in summary:
        print(f"{s['episodes']:>8} {s['eval_success_rate']:>8.0%} {s['eval_steps_mean']:>6.1f} ± {s['eval_steps_std']:<3.1f} "
              f"{s['eval_return_mean']:>7.1f} {s['optimal_runs']:>4}/{s['n_runs']:<3} {s['train_reward_last100']:>8.2f} "
              f"{(s['converged_at_mean'] or float('nan')):>7.0f} {s['train_time_s']:>5.2f}s")


if __name__ == "__main__":
    main()
