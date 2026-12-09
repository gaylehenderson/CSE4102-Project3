from __future__ import annotations

from rescue_core.actions import ACTIONS
from rescue_core.rescue_grid import TERMINAL_REWARDS, TERMINAL_STATE
import util


class IdentityExtractor:
    def __init__(self, mdp=None):
        self.mdp = mdp

    def get_features(self, state, action):
        features = util.Counter()
        features[(state, action)] = 1.0
        return features


class SimpleExtractor:
    def __init__(self, mdp):
        self.mdp = mdp
        self.targets = mdp.grid.positive_terminals() if mdp is not None else ()
        self.hazards = mdp.grid.negative_terminals() if mdp is not None else ()
        self.bases = tuple(
            target for target in self.targets
            if mdp.grid.tile_at(target) == "B"
        ) if mdp is not None else ()
        self.survivors = tuple(
            target for target in self.targets
            if mdp.grid.tile_at(target) == "S"
        ) if mdp is not None else ()

    def get_features(self, state, action):
        features = util.Counter()
        if state == TERMINAL_STATE:
            return features
        features["bias"] = 1.0
        if action == "Transmit":
            features["transmit"] = 1.0 if action == "Transmit" else 0.0
            if self.mdp is not None:
                tile = self.mdp.grid.tile_at(state)
                if tile in TERMINAL_REWARDS:
                    if tile == "B":
                        features["transmit_base"] = 1.0
                    elif tile == "S":
                        features["transmit_survivor"] = 1.0
                    elif tile == "X":
                        features["transmit_hazard"] = 1.0
                    features["outcome_value"] = TERMINAL_REWARDS[tile] / 10.0
            return features

        dr, dc = ACTIONS[action]
        next_state = state.moved(dr, dc)
        if (
            not self.mdp.grid.in_bounds(next_state)
            or self.mdp.grid.is_wall(next_state)
        ):
            next_state = state

        scale = max(1, self.mdp.grid.width + self.mdp.grid.height)
        targets = self.targets
        hazards = self.hazards
        bases = self.bases
        survivors = self.survivors

        if targets:
            nearest_target = min(next_state.manhattan_distance(target) for target in targets)
            features["nearest_target"] = nearest_target / scale
            features["on_target"] = 1.0 if next_state in targets else 0.0
        if bases:
            current_base = min(state.manhattan_distance(base) for base in bases)
            nearest_base = min(next_state.manhattan_distance(base) for base in bases)
            features["nearest_base"] = nearest_base / scale
            features["toward_base"] = 1.0 if nearest_base < current_base else 0.0
            features["on_base"] = 1.0 if next_state in bases else 0.0
        if survivors:
            nearest_survivor = min(next_state.manhattan_distance(survivor) for survivor in survivors)
            features["nearest_survivor"] = nearest_survivor / scale
            features["on_survivor"] = 1.0 if next_state in survivors else 0.0
        if hazards:
            nearest_hazard = min(next_state.manhattan_distance(hazard) for hazard in hazards)
            features["near_hazard"] = 1.0 / (nearest_hazard + 1.0)
            features["on_hazard"] = 1.0 if next_state in hazards else 0.0

        terrain = self.mdp.grid.tile_at(next_state)
        terrain_cost = {"m": 2.0, "r": 3.0, "w": 4.0, "g": 2.0}.get(terrain, 1.0)
        features["terrain_cost"] = terrain_cost / 4.0
        return features
