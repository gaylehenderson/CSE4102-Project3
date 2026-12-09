from __future__ import annotations
import argparse
import random

from scenario_answers import learning_settings
from rescue_learning import FeatureRescueLearner, FieldRescueLearner
from rescue_core.actions import ARROWS
from rescue_core.environment import RescueEnvironment, run_greedy_episode, run_learning_episode
from rescue_core.parser import available_maps
from rescue_core.rescue_grid import RescueGridMDP, StaleTerrainRescueGridMDP, load_rescue_grid
from mission_planning import (
    PolicyIterationRescuePlanner,
    RoundRobinRescuePlanner,
    PrioritySweepRescuePlanner,
    RescueValuePlanner,
)


def build_mdp(args):
    grid = load_rescue_grid(args.map_name)
    mdp_class = StaleTerrainRescueGridMDP if args.stale_terrain else RescueGridMDP
    return mdp_class(
        grid,
        discount=args.discount if args.discount is not None else None,
        noise=args.noise if args.noise is not None else None,
        living_reward=args.living_reward if args.living_reward is not None else None,
    )


def print_values_and_policy(mdp, agent):
    print(f"Map: {mdp.grid.name}")
    if mdp.grid.description:
        print(mdp.grid.description)
    print("Values and greedy policy:")
    def clean_value(value):
        return 0.0 if abs(value) < 0.005 else value
    for row, line in enumerate(mdp.grid.grid):
        value_cells = []
        policy_cells = []
        for col, ch in enumerate(line):
            from rescue_core.location import GridLocation
            loc = GridLocation(row, col)
            if ch == "#":
                value_cells.append("######")
                policy_cells.append("#")
            else:
                value_cells.append(f"{clean_value(agent.get_value(loc)):6.2f}")
                policy_cells.append(ARROWS.get(agent.get_policy(loc), "."))
        print("  ".join(value_cells) + "     " + " ".join(policy_cells))


def train_q_agent(mdp, agent, episodes, seed):
    for episode in range(episodes):
        run_learning_episode(agent, mdp, seed=seed + episode)


def uses_terrain_tile(mdp, path, tile):
    from rescue_core.rescue_grid import TERMINAL_STATE
    return any(
        state != TERMINAL_STATE and mdp.grid.tile_at(state) == tile
        for state in path
    )


def map_has_terrain(grid):
    return any(ch in "mrwg" for row in grid.grid for ch in row)


def run_stale_map_comparison(args):
    grid = load_rescue_grid(args.map_name)
    mdp_kwargs = {
        "discount": args.discount if args.discount is not None else None,
        "noise": args.noise if args.noise is not None else None,
        "living_reward": args.living_reward if args.living_reward is not None else None,
    }
    true_mdp = RescueGridMDP(grid, **mdp_kwargs)
    stale_mdp = StaleTerrainRescueGridMDP(grid, **mdp_kwargs)
    terrain_present = map_has_terrain(grid)
    stale_planner = RescueValuePlanner(stale_mdp, discount=stale_mdp.discount, iterations=args.iterations)
    stale_result = run_greedy_episode(stale_planner, true_mdp, seed=args.seed, max_steps=80)

    epsilon, alpha, discount = (0.3, 0.5, true_mdp.discount)
    params = learning_settings()
    if isinstance(params, tuple) and len(params) == 3:
        epsilon, alpha, discount = params
    learner = FieldRescueLearner(
        epsilon=args.epsilon if args.epsilon is not None else epsilon,
        alpha=args.alpha if args.alpha is not None else alpha,
        discount=discount,
        get_legal_actions=true_mdp.get_possible_actions,
    )
    for episode in range(args.episodes):
        run_learning_episode(learner, true_mdp, seed=args.seed + 3000 + episode, max_steps=80)
    learned_result = run_greedy_episode(learner, true_mdp, seed=args.seed, max_steps=80)

    print(f"Map: {true_mdp.grid.name}")
    print("Stale map comparison: planning ignores terrain penalties; learning samples the true terrain rewards.")
    if not terrain_present:
        print("Note: this map has no terrain, so the stored and true models agree.")
    print(f"Stale planner actions: {' '.join(stale_result['actions'])}")
    print(f"Stale planner outcome: {stale_result['outcome']}    reward: {stale_result['reward']:.2f}    uses water: {uses_terrain_tile(true_mdp, stale_result['path'], 'w')}")
    print(f"Learned actions: {' '.join(learned_result['actions'])}")
    print(f"Learned outcome: {learned_result['outcome']}    reward: {learned_result['reward']:.2f}    uses water: {uses_terrain_tile(true_mdp, learned_result['path'], 'w')}")
    if args.graphics:
        from rescue_graphics.display import show_route_comparison
        show_route_comparison(true_mdp, stale_result, learned_result)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Rescue Robot Project 3: Markov models and reinforcement learning")
    parser.add_argument("--map", "--layout", dest="map_name", default=None)
    parser.add_argument("--agent", choices=["value", "cycle", "priority", "policy", "q", "approx"], default="value")
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--episodes", type=int, default=120)
    parser.add_argument("--discount", type=float, default=None)
    parser.add_argument("--noise", type=float, default=None)
    parser.add_argument("--living-reward", type=float, default=None)
    parser.add_argument("--epsilon", type=float, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--extractor", choices=["SimpleExtractor", "IdentityExtractor"], default="SimpleExtractor")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--graphics", action="store_true")
    parser.add_argument("--watch", action="store_true", help="Show live Q-value learning with graphics.")
    parser.add_argument("--stale-terrain", action="store_true", help="Use a stored map model that ignores terrain penalties.")
    parser.add_argument("--compare", action="store_true", help="Compare stale-map planning against learning from true terrain.")
    parser.add_argument("--list-maps", action="store_true")
    args = parser.parse_args(argv)

    if args.list_maps:
        print("Available rescue maps:")
        for name in available_maps():
            print(f"  {name}")
        return 0

    if args.compare:
        if args.map_name is None:
            args.map_name = "stale_avenue"
        return run_stale_map_comparison(args)

    if args.map_name is None:
        args.map_name = "triage_training"

    random.seed(args.seed)
    mdp = build_mdp(args)

    if args.agent in {"value", "cycle", "priority", "policy"}:
        cls = {
            "value": RescueValuePlanner,
            "cycle": RoundRobinRescuePlanner,
            "priority": PrioritySweepRescuePlanner,
            "policy": PolicyIterationRescuePlanner,
        }[args.agent]
        agent = cls(mdp, discount=mdp.discount, iterations=args.iterations)
        print_values_and_policy(mdp, agent)
        if args.graphics:
            from rescue_graphics.display import show_values
            title = "Stale stored map policy - terrain penalties ignored" if args.stale_terrain else None
            show_values(mdp, agent, title=title)
        return 0

    if args.agent == "q":
        params = learning_settings()
        epsilon, alpha, discount = params if isinstance(params, tuple) and len(params) == 3 else (0.3, 0.5, 0.9)
        agent = FieldRescueLearner(
            epsilon=args.epsilon if args.epsilon is not None else epsilon,
            alpha=args.alpha if args.alpha is not None else alpha,
            discount=discount,
            get_legal_actions=mdp.get_possible_actions,
        )
    else:
        agent = FeatureRescueLearner(
            extractor=args.extractor,
            epsilon=args.epsilon if args.epsilon is not None else 0.2,
            alpha=args.alpha if args.alpha is not None else 0.4,
            discount=mdp.discount,
            mdp=mdp,
            get_legal_actions=mdp.get_possible_actions,
        )

    if args.watch:
        from rescue_graphics.display import watch_learning
        result = watch_learning(mdp, agent, episodes=args.episodes, seed=args.seed)
    else:
        train_q_agent(mdp, agent, args.episodes, args.seed)
        result = run_greedy_episode(agent, mdp, seed=args.seed)
    print(f"Map: {mdp.grid.name}")
    print(f"Training episodes: {args.episodes}")
    print(f"Greedy actions: {' '.join(result['actions'])}")
    print(f"Outcome tile: {result['outcome']}")
    print(f"Greedy reward: {result['reward']:.2f}")
    if args.graphics:
        from rescue_graphics.display import animate_path
        animate_path(mdp, result["path"], delay=0.28)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
