from __future__ import annotations
import random

from .rescue_grid import RescueGridMDP, TERMINAL_STATE


class RescueEnvironment:
    def __init__(self, mdp: RescueGridMDP, seed: int | None = None):
        self.mdp = mdp
        self.random = random.Random(seed)
        self.state = mdp.get_start_state()
        self.last_outcome_tile = None

    def reset(self):
        self.state = self.mdp.get_start_state()
        self.last_outcome_tile = None
        return self.state

    def get_legal_actions(self, state=None):
        return self.mdp.get_possible_actions(self.state if state is None else state)

    def do_action(self, action):
        transitions = self.mdp.get_transition_states_and_probs(self.state, action)
        if not transitions:
            return self.state, 0.0, True
        roll = self.random.random()
        total = 0.0
        next_state = transitions[-1][0]
        for candidate, probability in transitions:
            total += probability
            if roll <= total:
                next_state = candidate
                break
        reward = self.mdp.get_reward(self.state, action, next_state)
        if action == "Transmit":
            self.last_outcome_tile = self.mdp.grid.tile_at(self.state)
        self.state = next_state
        return next_state, reward, self.mdp.is_terminal(next_state)


def run_learning_episode(agent, mdp: RescueGridMDP, seed: int, max_steps: int = 60):
    env = RescueEnvironment(mdp, seed=seed)
    state = env.reset()
    total_reward = 0.0
    path = [state]
    for _ in range(max_steps):
        legal = mdp.get_possible_actions(state)
        if not legal:
            break
        action = agent.get_action(state)
        if action is None:
            break
        next_state, reward, done = env.do_action(action)
        agent.update(state, action, next_state, reward)
        total_reward += reward
        state = next_state
        path.append(state)
        if done:
            break
    return {
        "reward": total_reward,
        "path": path,
        "outcome": env.last_outcome_tile,
        "terminal": mdp.is_terminal(state),
    }


def run_greedy_episode(agent, mdp: RescueGridMDP, seed: int = 0, max_steps: int = 60):
    old_epsilon = getattr(agent, "epsilon", None)
    if old_epsilon is not None:
        agent.epsilon = 0.0
    env = RescueEnvironment(mdp, seed=seed)
    state = env.reset()
    total_reward = 0.0
    actions = []
    path = [state]
    try:
        for _ in range(max_steps):
            legal = mdp.get_possible_actions(state)
            if not legal:
                break
            action = agent.get_action(state)
            if action is None:
                break
            actions.append(action)
            next_state, reward, done = env.do_action(action)
            total_reward += reward
            state = next_state
            path.append(state)
            if done:
                break
    finally:
        if old_epsilon is not None:
            agent.epsilon = old_epsilon
    return {
        "reward": total_reward,
        "path": path,
        "actions": actions,
        "outcome": env.last_outcome_tile,
        "terminal": mdp.is_terminal(state),
    }
