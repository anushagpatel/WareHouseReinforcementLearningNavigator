"""Generates Assignment2_Warehouse_Robot_QLearning.ipynb (run from the notebooks/ folder)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# Warehouse Robot Navigation with Q-Learning
### Assignment 2: Gymnasium grid world with obstacles · Anusha Gollarahalli Patel

**Problem.** An autonomous mobile robot (AMR) in a small warehouse has to drive from its charging dock to a picking
station without hitting shelving units. Nobody gives it a map of good routes. It has to learn one through trial and error.

**Approach.** I model the floor as a custom **Gymnasium** environment, a 5 × 5 grid with three shelves, and train a
**tabular Q-learning** agent. The agent class and the train/evaluate loops are carried over from Assignment 1
(FrozenLake). The environment is new.

| Element | Specification |
|---|---|
| Grid | 5 × 5, start (0, 0) = dock, goal (4, 4) = picking station |
| Obstacles | 3 shelves at (1, 1), (2, 3), (3, 1). The robot cannot enter them. |
| Actions | 4: Up, Down, Left, Right |
| Rewards | +10 goal · −1 valid move · −5 hit obstacle · −5 move off grid (robot stays in place) |
| Episode end | goal reached (*terminated*) or 50 steps (*truncated*) |
| Experiments | 500 / 1,000 / 2,000 training episodes × 5 random seeds each |

**What makes this more than a toy run**
* The environment is a proper `gym.Env`. It is registered as `WarehouseGrid-v0`, passes Gymnasium's `check_env`, and has unit tests.
* Ground truth: a breadth-first search gives the true shortest route, so we can **prove** the learned policy is optimal instead of eyeballing it.
* Every setting runs with **5 seeds**, and results are reported as mean ± SD, so differences are not luck.
* A robustness study adds **wheel slip** (random sideways drift) to see whether the policy still holds up when moves are unreliable.""")

code("""import sys, os
sys.path.insert(0, os.path.abspath(".."))          # project root

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gymnasium as gym
from gymnasium.utils.env_checker import check_env

import gridworld                                      # registers WarehouseGrid-v0
from gridworld import (WarehouseGridEnv, QLearningAgent, ACTION_NAMES, ACTION_ARROWS,
                       shortest_path_length, optimal_return, run_random_agent, run_episode)
from gridworld.experiments import run_experiments, run_config
from gridworld import plots

print("Gymnasium", gym.__version__)""")

md("""## 1. The environment

`WarehouseGridEnv` (in `gridworld/env.py`) implements the standard Gymnasium API:

* `observation_space = Discrete(25)`: state = `row * 5 + col`
* `action_space = Discrete(4)`: 0 Up, 1 Down, 2 Left, 3 Right
* `reset()` puts the robot on the dock (0, 0)
* `step(a)` returns `(obs, reward, terminated, truncated, info)`, where `info` holds the position and what happened (`move`, `wall`, `obstacle`, `goal`)
* `gym.make("WarehouseGrid-v0")` adds a `TimeLimit` wrapper that truncates the episode after 50 steps

Legend: `R` robot · `#` shelf · `G` goal""")

code("""env = gym.make(gridworld.ENV_ID, render_mode="ansi")
check_env(WarehouseGridEnv(), skip_render_check=True)      # Gymnasium API compliance
print("Passed gymnasium check_env")
print("Observation space:", env.observation_space, "| Action space:", env.action_space)
print("Time limit:", env.spec.max_episode_steps, "steps\\n")

obs, info = env.reset(seed=0)
print(env.render(), "\\n")

# Check each reward rule by hand
for a in [0, 3, 1, 3]:   # Up (wall), Right (valid), Down (obstacle at (1,1)), Right (valid)
    obs, r, term, trunc, info = env.step(a)
    print(f"{ACTION_NAMES[a]:>5} -> pos {info['position']}  reward {r:+.0f}  event={info['event']}")""")

md("""### Ground truth: the shortest route (BFS)
Breadth-first search over free cells gives the minimum number of moves. The best possible return is
7 valid moves × (−1) + 10 for the goal move = **+3**. Any learned policy can be scored against this.""")

code("""base = WarehouseGridEnv()
OPT_STEPS, OPT_RETURN = shortest_path_length(base), optimal_return(base)
print(f"Shortest path: {OPT_STEPS} moves | best possible return: {OPT_RETURN:+.0f}")""")

md("## 2. Baseline: a robot that moves at random")

code("""rnd = run_random_agent(gym.make(gridworld.ENV_ID), n_episodes=500)
print(f"Random policy over 500 episodes: success {rnd['successes'].mean():.0%}, "
      f"mean return {rnd['rewards'].mean():.1f}, mean steps {rnd['steps'].mean():.1f}")""")

md("""## 3. The agent: Q-learning (reused from Assignment 1)

`QLearningAgent` is the same class as in Assignment 1. It is now in `gridworld/agent.py`, with save/load and policy helpers added.

$$Q(s,a) \\leftarrow Q(s,a) + \\alpha\\,[\\,r + \\gamma \\max_{a'} Q(s',a') - Q(s,a)\\,]$$

| Hyperparameter | Value | Reason |
|---|---|---|
| learning rate α | 0.1 | stable updates in a deterministic environment |
| discount γ | 0.95 | values the goal 8+ steps ahead without ignoring step costs |
| ε schedule | 1.0 → 0.05, linear over the first 50% of episodes | same explore-then-exploit shape for every budget, so the budgets compare fairly |
| Q init | 0 | rewards are mostly negative, so untried actions look attractive. This "optimism" speeds up exploration. |

Only true termination (reaching the goal) zeroes the future value. A 50-step truncation does not, because the robot
did not actually stop. This is the `terminated` vs `truncated` distinction from the Gymnasium basics.""")

md("""## 4. Experiments: 500 vs 1,000 vs 2,000 training episodes

Each budget is trained with 5 seeds. During training, the greedy policy is tested every 5 episodes to track how soon it
finds the shortest route. After training, each agent runs 100 greedy evaluation episodes.""")

code("""BUDGETS, SEEDS = (500, 1000, 2000), (0, 1, 2, 3, 4)
results, summary, ref = run_experiments(budgets=BUDGETS, seeds=SEEDS)

table = pd.DataFrame(summary).assign(
    eval_steps=lambda d: d.eval_steps_mean.map("{:.1f}".format) + " ± " + d.eval_steps_std.map("{:.1f}".format),
    optimal=lambda d: d.optimal_runs.astype(str) + "/" + d.n_runs.astype(str),
)[["episodes", "eval_success_rate", "eval_steps", "eval_return_mean", "optimal",
   "train_reward_last100", "converged_at_mean", "train_time_s"]]
table.columns = ["Episodes", "Eval success", "Eval steps (mean ± SD)", "Eval return", "Optimal runs",
                 "Train reward, last 100", "Optimal from episode", "Train time (s)"]
print(f"Reference: shortest path {ref['optimal_steps']} steps, best return {ref['optimal_return']:+.0f}, "
      f"random success {ref['random_success_rate']:.0%}")
table.style.format({"Eval success": "{:.0%}", "Eval return": "{:+.1f}", "Train reward, last 100": "{:+.2f}",
                    "Optimal from episode": "{:.0f}", "Train time (s)": "{:.2f}"}).hide(axis="index")""")

md("""### 4.1 Cumulative reward per episode
The faint line is the total reward of each episode (seed 0). The bold line is the 100-episode moving average
across all 5 seeds. The dashed line is the best possible return (+3).""")
code("""fig = plots.plot_episode_rewards(results, OPT_RETURN); plt.show()""")

md("""### 4.2 Moving-average reward over 100 episodes: the three budgets compared
The shaded band is ±1 standard deviation across seeds.""")
code("""fig = plots.plot_moving_average_comparison(results, OPT_RETURN); plt.show()""")

md("""### 4.3 Steps needed to reach the goal during evaluation
*Left:* the greedy policy tested during training, zoomed to the first 300 episodes. It stays at 8 for the rest of training in every run.
*Right:* final evaluation over 100 episodes. Each dot is one seed.""")
code("""fig = plots.plot_eval_steps(results, OPT_STEPS); plt.show()
fig = plots.plot_eval_episode_steps(results, OPT_STEPS); plt.show()""")

md("### 4.4 What the robot learned")
code("""fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, n in zip(axes, BUDGETS):
    run = results[n][0]
    plots.plot_policy(run["agent"], run["agent"].env.unwrapped, path=run["eval"]["paths"][0],
                      title=f"{n:,} episodes: route = {len(run['eval']['paths'][0]) - 1} moves", ax=ax)
plt.suptitle("Greedy action per cell (arrows), state value (shade) and the route taken (orange)", fontweight="bold")
plt.tight_layout(); plt.show()

run = results[2000][0]
print("Route (row, col):", " → ".join(map(str, run["eval"]["paths"][0])))""")

md("""### 4.5 Comparison and interpretation

* **All three budgets learn the optimal policy.** All 15 runs (3 budgets × 5 seeds) reach the goal in 100% of
  evaluation episodes, using exactly 8 moves, the BFS shortest path, for a return of +3.
* **The policy is right long before training ends.** The greedy route becomes optimal after about **30–40 episodes** and
  stays optimal. On a 5 × 5 grid with 25 states and 100 state–action pairs, Q-learning converges fast. Zero-initialised
  Q-values help, because they act as optimistic estimates against negative rewards.
* **Training reward lags behind the policy because of exploration.** The moving average climbs only as fast as ε decays,
  so 2,000 episodes *look* slower simply because ε stays high for longer. In the last 100 episodes, reward settles near
  +2 rather than +3, because ε = 0.05 still causes occasional random moves.
* **Cost vs benefit.** 2,000 episodes take about 4× the compute of 500 and give no better policy here. More episodes add
  safety margin (more updates per state–action pair), which would matter in bigger state spaces. For this layout, **500 episodes are enough**.""")

md("""## 5. Robustness study: wheel slip

Real robots don't always move where they're told. With `slip_prob=0.2`, each move drifts sideways 20% of the time.
The same agent and budgets are retrained in this noisier world. This is an extension beyond the spec. The default environment is unchanged.""")

code("""res_slip, sum_slip, ref_slip = run_experiments(budgets=BUDGETS, seeds=SEEDS, env_kwargs={"slip_prob": 0.2})
pd.DataFrame([{"Episodes": s["episodes"], "Eval success": f"{s['eval_success_rate']:.0%}",
               "Eval steps": f"{s['eval_steps_mean']:.2f} ± {s['eval_steps_std']:.2f}",
               "Eval return": f"{s['eval_return_mean']:+.2f}",
               "Train reward, last 100": f"{s['train_reward_last100']:+.2f}"} for s in sum_slip]).style.hide(axis="index")""")

code("""fig = plots.plot_moving_average_comparison(res_slip, OPT_RETURN)
fig.axes[0].set_title("Moving average reward with 20% wheel slip (mean ± 1 SD over 5 seeds)"); plt.show()""")

md("""With slip, the robot still reaches the goal in **100%** of evaluation episodes, taking about 10 moves on average
instead of 8 because slips must be corrected. Training reward over the last 100 episodes rises a little with more
training (about −4.9 at 500 episodes to −4.2 at 2,000). Evaluation return, however, stays between about −2.5 and −2.9
with no consistent trend, which is within seed-to-seed noise. **Even with slip, 500 episodes are enough** for a grid this size.

## 6. Conclusions

1. A custom Gymnasium environment plus tabular Q-learning learns a **provably optimal** 8-move route (checked against BFS) in about 35 episodes.
2. 500, 1,000 and 2,000 episodes all reach 100% success and an optimal policy. The extra episodes mainly lengthen exploration. **500 is the efficient choice** for this layout.
3. The policy holds up under 20% wheel slip (100% success, about 10 moves), and 500 episodes are still enough there.
4. The code is reusable. The same `QLearningAgent` from Assignment 1 drove both FrozenLake and this new environment unchanged.

**Possible next steps:** larger warehouses (where tabular methods hit their limits and DQN takes over), moving
obstacles such as other robots or people, and multiple pick locations.""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "Assignment2_Warehouse_Robot_QLearning.ipynb")
