from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re

from .actions import ACTIONS, ACTION_ORDER, LEFT_RIGHT
from .location import GridLocation
from .mdp import MarkovDecisionProcess
from .parser import resolve_map_path


TERMINAL_STATE = "__TERMINAL_RESCUE_STATE__"

TERMINAL_REWARDS = {
    "S": 1.0,
    "B": 10.0,
    "X": -10.0,
}

TERRAIN_STEP_REWARDS = {
    ".": 0.0,
    "R": 0.0,
    "S": 0.0,
    "B": 0.0,
    "X": 0.0,
    "m": -0.3,
    "r": -0.6,
    "w": -0.8,
    "g": -0.2,
}

TERRAIN_NAMES = {
    ".": "clear floor",
    "R": "RescueBot start",
    "S": "near survivor station",
    "B": "triage command base",
    "X": "unstable collapse zone",
    "m": "sand",
    "r": "rubble",
    "w": "standing water",
    "g": "smoke haze",
    "#": "blocked structure",
}


@dataclass(frozen=True)
class RescueGrid:
    name: str
    grid: tuple[str, ...]
    start: GridLocation
    description: str = ""
    discount: float = 0.9
    noise: float = 0.2
    living_reward: float = 0.0

    @property
    def height(self) -> int:
        return len(self.grid)

    @property
    def width(self) -> int:
        return max((len(row) for row in self.grid), default=0)

    def in_bounds(self, loc: GridLocation) -> bool:
        return 0 <= loc.row < self.height and 0 <= loc.col < len(self.grid[loc.row])

    def tile_at(self, loc: GridLocation) -> str:
        if not self.in_bounds(loc):
            return "#"
        return self.grid[loc.row][loc.col]

    def is_wall(self, loc: GridLocation) -> bool:
        return self.tile_at(loc) == "#"

    def is_terminal_tile(self, loc: GridLocation) -> bool:
        return self.tile_at(loc) in TERMINAL_REWARDS

    def terminal_reward(self, loc: GridLocation) -> float:
        return TERMINAL_REWARDS[self.tile_at(loc)]

    @lru_cache(maxsize=32)
    def passable_locations(self) -> tuple[GridLocation, ...]:
        cells = []
        for row, line in enumerate(self.grid):
            for col, ch in enumerate(line):
                loc = GridLocation(row, col)
                if ch != "#":
                    cells.append(loc)
        return tuple(cells)

    @lru_cache(maxsize=32)
    def positive_terminals(self) -> tuple[GridLocation, ...]:
        return tuple(
            loc for loc in self.passable_locations()
            if self.is_terminal_tile(loc) and self.terminal_reward(loc) > 0
        )

    @lru_cache(maxsize=32)
    def negative_terminals(self) -> tuple[GridLocation, ...]:
        return tuple(
            loc for loc in self.passable_locations()
            if self.is_terminal_tile(loc) and self.terminal_reward(loc) < 0
        )


def load_rescue_grid(path_or_name: str | Path) -> RescueGrid:
    path = resolve_map_path(path_or_name)
    raw_lines = path.read_text(encoding="utf-8").splitlines()
    metadata: dict[str, str] = {}
    grid_lines: list[str] = []
    metadata_pattern = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*):\s*(.*)$")

    for raw in raw_lines:
        line = raw.rstrip("\n")
        stripped = line.strip()
        if not stripped or stripped.startswith("//") or stripped.startswith("# "):
            continue
        match = metadata_pattern.match(line)
        if match and not grid_lines:
            key, value = match.groups()
            metadata[key.lower()] = value.strip()
            continue
        grid_lines.append(line)

    if not grid_lines:
        raise ValueError(f"Map {path} does not contain a grid.")

    start = None
    for row, line in enumerate(grid_lines):
        for col, ch in enumerate(line):
            if ch == "R":
                if start is not None:
                    raise ValueError(f"Map {path} has more than one RescueBot start.")
                start = GridLocation(row, col)
            elif ch not in set(TERRAIN_NAMES):
                raise ValueError(f"Unknown map symbol {ch!r} at row {row}, col {col} in {path}.")

    if start is None:
        raise ValueError(f"Map {path} does not contain an R start tile.")

    return RescueGrid(
        name=metadata.get("name", path.stem),
        grid=tuple(grid_lines),
        start=start,
        description=metadata.get("description", ""),
        discount=float(metadata.get("discount", 0.9)),
        noise=float(metadata.get("noise", 0.2)),
        living_reward=float(metadata.get("living_reward", 0.0)),
    )


class RescueGridMDP(MarkovDecisionProcess):
    def __init__(
        self,
        grid: RescueGrid,
        discount: float | None = None,
        noise: float | None = None,
        living_reward: float | None = None,
    ):
        self.grid = grid
        self.discount = grid.discount if discount is None else discount
        self.noise = grid.noise if noise is None else noise
        self.living_reward = grid.living_reward if living_reward is None else living_reward
        if not 0.0 <= self.noise <= 1.0:
            raise ValueError(f"noise must be between 0 and 1, got {self.noise!r}.")
        self._states = grid.passable_locations() + (TERMINAL_STATE,)

    def get_states(self):
        return list(self._states)

    def get_start_state(self):
        return self.grid.start

    def get_possible_actions(self, state):
        if self.is_terminal(state):
            return []
        if self.grid.is_terminal_tile(state):
            return ["Transmit"]
        return list(ACTION_ORDER)

    def get_transition_states_and_probs(self, state, action):
        if self.is_terminal(state):
            return []
        if action == "Transmit":
            if not self.grid.is_terminal_tile(state):
                raise ValueError("Transmit is only legal from a rescue outcome tile.")
            return [(TERMINAL_STATE, 1.0)]
        if action not in ACTIONS:
            raise ValueError(f"Unknown action {action!r}.")

        choices = [(action, 1.0 - self.noise)]
        left, right = LEFT_RIGHT[action]
        choices.append((left, self.noise / 2.0))
        choices.append((right, self.noise / 2.0))

        totals: dict[object, float] = {}
        for actual_action, probability in choices:
            if probability <= 0:
                continue
            successor = self._move(state, actual_action)
            totals[successor] = totals.get(successor, 0.0) + probability
        def sort_key(item):
            state, _ = item
            if state == TERMINAL_STATE:
                return (1, 0, 0)
            return (0, state.row, state.col)

        return sorted(totals.items(), key=sort_key)

    def get_reward(self, state, action, next_state):
        if self.is_terminal(state):
            return 0.0
        if action == "Transmit":
            return self.grid.terminal_reward(state)
        if next_state == TERMINAL_STATE:
            return 0.0
        tile = self.grid.tile_at(next_state)
        return self.living_reward + TERRAIN_STEP_REWARDS.get(tile, 0.0)

    def is_terminal(self, state):
        return state == TERMINAL_STATE

    def _move(self, state: GridLocation, action: str):
        dr, dc = ACTIONS[action]
        candidate = state.moved(dr, dc)
        if not self.grid.in_bounds(candidate) or self.grid.is_wall(candidate):
            return state
        return candidate

    def state_label(self, state) -> str:
        if state == TERMINAL_STATE:
            return "TERMINAL"
        tile = self.grid.tile_at(state)
        return f"({state.row},{state.col}) {TERRAIN_NAMES.get(tile, tile)}"


class StaleTerrainRescueGridMDP(RescueGridMDP):
    def get_reward(self, state, action, next_state):
        if self.is_terminal(state):
            return 0.0
        if action == "Transmit":
            return self.grid.terminal_reward(state)
        if next_state == TERMINAL_STATE:
            return 0.0
        return self.living_reward
