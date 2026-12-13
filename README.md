# Warehouse Robot Navigator: Q-Learning on a Custom Gymnasium Environment

**Author:** Anusha Gollarahalli Patel

An autonomous warehouse robot learns, through trial and error alone, to drive from its charging dock to a picking
station without hitting shelving units. The floor is a custom **Gymnasium** environment (`WarehouseGrid-v0`), and the
robot is trained with **tabular Q-learning**. Its learned route is checked against the true shortest path, found by
breadth-first search.

![Learned policy](results/policy_2000.png)

## Problem setup

| Element | Specification |
|---|---|
| Grid | 5 × 5. Start (0, 0) is the dock and goal (4, 4) is the pick station |
| Obstacles | 3 shelves at (1, 1), (2, 3), (3, 1). The robot cannot pass through them |
| Actions | Up, Down, Left, Right |
| Rewards | +10 goal · −1 valid move · −5 hitting an obstacle · −5 moving off the grid (the robot stays in place) |
| Episode end | the goal is reached (`terminated`) or 50 steps pass (`truncated`, via `TimeLimit`) |
| Training budgets | 500 / 1,000 / 2,000 episodes, each run with 5 random seeds |

## Results

Shortest route (BFS): **8 moves**. Best possible return: **+3**. A random policy reaches the goal in only **22%** of
episodes, with a mean return of −118.

| Episodes | Eval success | Eval steps to goal | Eval return | Optimal runs | Route optimal from episode | Train time |
|---|---|---|---|---|---|---|
| 500 | 100% | 8.0 ± 0.0 | +3.0 | 5/5 | ~32 | 0.09 s |
| 1,000 | 100% | 8.0 ± 0.0 | +3.0 | 5/5 | ~35 | 0.17 s |
| 2,000 | 100% | 8.0 ± 0.0 | +3.0 | 5/5 | ~39 | 0.33 s |

**Key findings**
- All 15 agents learned the **provably optimal** 8-move route and reached the goal in 100% of evaluation episodes.
- The greedy route becomes optimal after about **35 episodes**. Training reward lags behind the policy because ε-greedy
  exploration keeps taking random moves. That is why the 2,000-episode curve rises more slowly.
- **500 episodes are enough** for this layout. 2,000 episodes cost about 4× the compute and give no better policy.
- **Robustness:** with 20% wheel slip (moves drift sideways), success stays at 100%, at about 10 moves per route.

| Cumulative reward per episode | Moving average (100 episodes) |
|---|---|
| ![](results/episode_rewards.png) | ![](results/moving_average_comparison.png) |

![Steps to goal during evaluation](results/eval_steps.png)

## Project structure

```
gridworld/
  env.py           WarehouseGridEnv (gymnasium.Env): rewards, obstacles, optional wheel slip, ansi/rgb rendering
  agent.py         QLearningAgent (from Assignment 1) with save/load and policy helpers
  training.py      train / evaluate loops, random baseline, BFS shortest path, convergence metric
  experiments.py   multi-budget, multi-seed experiment runner
  plots.py         all figures
scripts/run_experiments.py                         reproduce every result and figure in results/
notebooks/Assignment2_Warehouse_Robot_QLearning.ipynb   full write-up with outputs
app/index.html                                     interactive web app (runs the same rules in the browser)
tests/test_env.py                                  8 pytest tests, including Gymnasium's check_env
```

## Run it

```bash
pip install -r requirements.txt
python -m pytest tests                 # 8 tests
python scripts/run_experiments.py      # writes results/*.png, summary.json, q_table_2000.json
jupyter notebook notebooks/Assignment2_Warehouse_Robot_QLearning.ipynb
open app/index.html                    # interactive demo, no server needed
```

Use the environment anywhere:

```python
import gymnasium as gym, gridworld
env = gym.make("WarehouseGrid-v0")                    # assignment spec
env = gym.make("WarehouseGrid-v0", slip_prob=0.2)     # with wheel slip
env = gym.make("WarehouseGrid-v0", size=7, obstacles=[(1, 2), (3, 3)], goal=(6, 6))
```

## Interactive app

`app/index.html` is a self-contained web app. You can edit the warehouse floor (add or remove shelves, move the dock or
the pick station, change grid size), tune α, γ and wheel slip, train live while the charts update, watch the robot
drive its learned route, and run the 500 / 1,000 / 2,000 comparison over 5 seeds in the browser.

## Built on

Assignment 1 (the Gymnasium Basic Usage guide): the `QLearningAgent`, `train` / `evaluate` loops and moving-average
plots built for FrozenLake are reused here unchanged in design. The only new piece needed was the environment.
