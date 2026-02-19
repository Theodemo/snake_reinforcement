import main
import numpy as np


def test_get_state_returns_valid_tuple():
    agent = main.QLearningAgent()
    snake = main.Snake()
    env = main.Environment()
    env.apple = (10, 10)
    state = agent.get_state(snake, env)
    assert isinstance(state, tuple)
    assert len(state) == 6
    assert state[0] in (0, 1)   # danger_straight
    assert state[1] in (0, 1)   # danger_right
    assert state[2] in (0, 1)   # danger_left
    assert 0 <= state[3] <= 3   # direction
    assert 0 <= state[4] <= 2   # food_dx
    assert 0 <= state[5] <= 2   # food_dy


def test_choose_action_exploitation():
    agent = main.QLearningAgent()
    agent.epsilon = 0.0
    state = (0, 0, 0, 1, 2, 1)
    agent.q_table[state + (0,)] = 1.0
    agent.q_table[state + (1,)] = 5.0
    agent.q_table[state + (2,)] = 2.0
    assert agent.choose_action(state) == 1


def test_update_q_table_non_terminal():
    agent = main.QLearningAgent(alpha=1.0, gamma=0.9)
    state = (0, 0, 0, 1, 1, 1)
    next_state = (0, 0, 0, 1, 2, 1)
    action = 0
    reward = 5.0
    agent.update(state, action, reward, next_state, done=False)
    expected = reward + 0.9 * np.max(agent.q_table[next_state])
    assert abs(agent.q_table[state + (action,)] - expected) < 1e-8


def test_update_q_table_terminal():
    agent = main.QLearningAgent(alpha=1.0)
    state = (1, 0, 0, 0, 1, 1)
    action = 0
    reward = -10.0
    agent.update(state, action, reward, state, done=True)
    assert abs(agent.q_table[state + (action,)] - reward) < 1e-8


def test_epsilon_decay():
    agent = main.QLearningAgent(epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.5)
    agent.decay_epsilon()
    assert abs(agent.epsilon - 0.5) < 1e-8
    agent.decay_epsilon()
    assert abs(agent.epsilon - 0.25) < 1e-8


def test_epsilon_decay_respects_minimum():
    agent = main.QLearningAgent(epsilon=0.02, epsilon_min=0.01, epsilon_decay=0.1)
    agent.decay_epsilon()
    assert agent.epsilon == 0.01
