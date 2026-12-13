import gymnasium as gym
from gymnasium.utils.env_checker import check_env

import gridworld  # registers WarehouseGrid-v0
from gridworld import WarehouseGridEnv, QLearningAgent, train, evaluate, shortest_path_length
from gridworld.env import UP, DOWN, LEFT, RIGHT


def test_passes_gymnasium_checker():
    check_env(WarehouseGridEnv(), skip_render_check=True)


def test_reset_starts_at_origin():
    env = WarehouseGridEnv()
    obs, info = env.reset(seed=0)
    assert obs == 0 and info["position"] == (0, 0)


def test_wall_penalty_and_stay():
    env = WarehouseGridEnv()
    env.reset()
    obs, r, term, trunc, info = env.step(UP)
    assert r == -5 and info["position"] == (0, 0) and info["event"] == "wall"


def test_obstacle_penalty_and_stay():
    env = WarehouseGridEnv(obstacles=[(0, 1)])
    env.reset()
    obs, r, term, trunc, info = env.step(RIGHT)
    assert r == -5 and info["position"] == (0, 0) and info["event"] == "obstacle"


def test_valid_move_and_goal():
    env = WarehouseGridEnv(size=2, goal=(1, 1), obstacles=[])
    env.reset()
    _, r1, t1, _, _ = env.step(RIGHT)
    _, r2, t2, _, info = env.step(DOWN)
    assert (r1, t1) == (-1, False) and (r2, t2) == (10, True) and info["is_success"]


def test_time_limit_is_50_steps():
    env = gym.make(gridworld.ENV_ID)
    env.reset(seed=0)
    for i in range(50):
        _, _, term, trunc, _ = env.step(LEFT)  # keep bumping into the wall
    assert trunc and not term


def test_bfs_shortest_path():
    assert shortest_path_length(WarehouseGridEnv()) == 8
    blocked = WarehouseGridEnv(obstacles=[(0, 1), (1, 0)])
    assert shortest_path_length(blocked) is None


def test_agent_learns_optimal_path():
    env = gym.make(gridworld.ENV_ID)
    agent = QLearningAgent(env, epsilon_decay=1 / 250, seed=0)
    train(agent, env, 500)
    res = evaluate(agent, env, n_episodes=5)
    assert res["successes"].all() and (res["steps"] == 8).all()
