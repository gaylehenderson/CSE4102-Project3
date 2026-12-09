# Project 3: Rescue Robot Markov Models and Reinforcement Learning

RescueBot is back for a third mission. Project 1 treated the disaster
site as a search problem. Project 2 added responsive hazards and game-tree
search. In Project 3, RescueBot must reason under uncertainty using Markov
decision processes and then learn from experience when the full model is
not handed to the agent.

You will first solve known rescue maps with value iteration. Then you will
tune policies for risky rescue tradeoffs, implement faster value-update
variants, and train Q-learning agents that discover good behavior from
trial and error. Later questions use features so the robot can generalize
from one rescue situation to another, and then compare planning from a
stale stored map against learning from the true post-disaster terrain.

The project is graded out of **32 points**: **26 code points** and
**6 self-reflection points**. Each question includes a 0.5-point
plain-comment self-reflection block in the submitted code.

This project uses Python 3.13 for course commands. The autograder is also
compatible with Python 3.10+ so Gradescope can fall back to `python3` if
needed. The graphical display uses pygame, but the autograder runs without
graphics.

## Files

Edit and submit only:

```text
mission_planning.py
rescue_learning.py
scenario_answers.py
```

You should read these support files, but do not submit modified versions:

- `rescue.py`: command-line entry point.
- `rescue_core/rescue_grid.py`: the rescue-map MDP.
- `rescue_core/environment.py`: sampling environment for learning.
- `learning_agents.py`: base classes for value and learning agents.
- `feature_extractors.py`: feature functions for approximate Q-learning.
- `util.py`: `Counter`, priority queue, and small utilities.
- `maps/`: rescue layouts.

## Install

```bash
python3.13 -m pip install pygame
```

The install is only needed for graphics.

## Quick Start

Run every public test:

```bash
python3.13 autograder.py
```

Run one question:

```bash
python3.13 autograder.py -q q1
```

Preview a value-iteration policy in text:

```bash
python3.13 rescue.py --map triage_training --agent value --iterations 40
```

Preview the same policy with graphics:

```bash
python3.13 rescue.py --map triage_training --agent value --iterations 40 --graphics
```

Train a Q-learning RescueBot:

```bash
python3.13 rescue.py --map gusty_depot --agent q --episodes 60
```

Watch tabular and feature-based learners on the 15x15 rescue sector:

```bash
python3.13 rescue.py --map city_sector --agent q --episodes 220 --graphics --watch
python3.13 rescue.py --map city_sector --agent approx --episodes 220 --graphics --watch
```

Compare a stale stored terrain model with learning from the true rescue site:

```bash
python3.13 rescue.py --map stale_avenue --agent value --iterations 80 --stale-terrain --graphics
python3.13 rescue.py --map stale_avenue --agent q --episodes 120 --graphics
python3.13 rescue.py --compare --graphics
```

Preview policy iteration on the larger rescue sector:

```bash
python3.13 rescue.py --map city_sector --agent policy --iterations 35
```

Try the deterministic field-training map, which includes sand, rubble,
water, and smoke terrain:

```bash
python3.13 rescue.py --map terrain_field --agent q --episodes 60 --graphics
```

## Self-Reflection Blocks

For each question, complete the plain-comment self-reflection block in the
code. Write normal Python comments after `YOUR RESPONSE:`. Do not submit a
separate reflection file.

Each reflection is worth **0.5 point**, for **6 points total** across
Q1-Q12. The autograder checks that the block is non-placeholder, at least
25 words total, clearly addresses GenAI/artificial intelligence/machine
learning/coding-assistant use or non-use for that question, explains how
you checked your answer, and includes at least one concrete project detail
such as a function name, file name, map name, test id, or command you ran.

Self-reflection locations:

| Question | Complete the block in |
|---|---|
| Q1 | `mission_planning.py` |
| Q2 | `scenario_answers.py` |
| Q3 | `scenario_answers.py` |
| Q4 | `mission_planning.py` |
| Q5 | `mission_planning.py` |
| Q6 | `rescue_learning.py` |
| Q7 | `rescue_learning.py` |
| Q8 | `scenario_answers.py` |
| Q9 | `rescue_learning.py` |
| Q10 | `rescue_learning.py` |
| Q11 | `mission_planning.py` |
| Q12 | `scenario_answers.py` |

Example:

```python
# === Q1 SELF-REFLECTION (0.5 point) ===
# Write at least 25 words below. Aim for 3-5 sentences.
# Say whether you used GenAI, artificial intelligence,
# machine learning, or a coding assistant for this question.
# If yes, name the tool and summarize or copy the prompt(s).
# If no, explain why not.
# Say how you checked your answer.
# Include at least one concrete project detail, such as a function name,
# file name, map name, test id, or command you ran.
#
# YOUR RESPONSE:
# I did not use GenAI for this question because I wanted to practice the
# Bellman update myself. I checked my answer by running python3.13
# autograder.py -q q1 and inspecting mission_planning.py on triage_training.
# === END Q1 SELF-REFLECTION ===
```

## Rescue MDP Rules

A rescue map is a grid. RescueBot starts at `R`. The robot can move North,
South, East, or West unless a wall blocks the move. Movement is stochastic:
with noise greater than zero, a command may slip sideways. Entering a
rescue outcome tile does not immediately end the episode; the robot must
take the special `Transmit` action from that tile.

| Symbol | Meaning | Reward behavior |
|---|---|---|
| `R` | RescueBot start | normal traversable tile |
| `B` | triage command base | `Transmit` gives +10 |
| `S` | near survivor station | `Transmit` gives +1 |
| `X` | unstable collapse zone | `Transmit` gives -10 |
| `#` | blocked structure | cannot enter |
| `.` | clear floor | normal traversable tile |
| `m` | sand | -0.3 extra step reward |
| `r` | rubble | -0.6 extra step reward |
| `w` | standing water | -0.8 extra step reward |
| `g` | smoke haze | -0.2 extra step reward |

Map symbols are case-sensitive: uppercase `R` is the RescueBot start, while
lowercase `r` is rubble terrain.

The MDP methods you will use most often are:

- `get_states()`
- `get_start_state()`
- `get_possible_actions(state)`
- `get_transition_states_and_probs(state, action)`
- `get_reward(state, action, next_state)`
- `is_terminal(state)`

## Common Pitfalls

- In batch value iteration, compute all new values from a fixed copy of the
  previous values.
- Keep `get_reward(state, action, next_state)` inside the transition sum,
  because terrain makes reward depend on the actual outcome tile.
- In priority sweeping, use negative Bellman-error priorities and
  `queue.update`, not `queue.push`.
- In approximate Q-learning, compute the temporal-difference correction
  once before changing any weights.

## Questions

### Q1 Value Iteration, 3.5 points (3 code + 0.5 reflection)

Implement `RescueValuePlanner` in `mission_planning.py`.

Your agent is an offline planner: it receives the MDP model and computes
values before acting. Implement:

- `run_value_iteration`
- `compute_q_value_from_values`
- `compute_action_from_values`

Use the batch version of value iteration. Every value in iteration `k`
should be computed from a fixed copy of the values from iteration `k - 1`.
If a state has no legal actions, its value should remain zero.

> **Hint:** `get_reward(state, action, next_state)` depends on the
> destination tile, so the reward term belongs inside the sum over
> transition outcomes:
> `sum(p * (reward(state, action, next_state) + discount * V(next_state)))`.

Useful checks:

```bash
python3.13 autograder.py -q q1
python3.13 rescue.py --map triage_training --agent value --iterations 40 --graphics
```

### Q2 Bridge Route Analysis, 1 point (0.5 code + 0.5 reflection)

The `aftershock_causeway` map has a safe low-reward rescue station next to the start
and a high-reward command base across a narrow unstable route. With the
default discount of `0.9` and noise of `0.2`, the optimal policy should not
try to cross the route. Change only one of those two parameters so the
optimal policy attempts the crossing.

Put your answer in `causeway_settings()` in `scenario_answers.py` as:

```python
return (discount, noise)
```

Useful check:

```bash
python3.13 autograder.py -q q2
```

### Q3 Rescue Policy Tuning, 4.5 points (4 code + 0.5 reflection)

In `triage_tradeoff`, choose `(discount, noise, living_reward)` settings that
produce each policy type below. At least one requested behavior may be
impossible because of the map geometry; for any impossible behavior, return
the string `"NOT POSSIBLE"`.

A risky direct route means the deterministic greedy path passes through a
traversable non-outcome cell adjacent to an unstable collapse tile (`X`)
after leaving the start. Avoiding collapse risk means the path reaches the
selected positive outcome without using those intermediate cells.

- `near_risky_settings`: prefer the close survivor station, taking the risky direct route
- `near_cautious_settings`: prefer the close survivor station, avoiding collapse risk
- `base_risky_settings`: prefer the distant command base, taking the risky direct route
- `base_cautious_settings`: prefer the distant command base, avoiding collapse risk
- `avoid_outcomes_settings`: avoid both positive rescue outcomes and the collapse zone

> **Hint:** Only three dials exist. A low discount makes the near station
> relatively more attractive; noise decides whether hugging the collapse
> edge is worth it; a positive living reward can make never transmitting
> the best option. Try changing one dial at a time and re-running `-q q3`
> to see which classification flips.

Useful check:

```bash
python3.13 autograder.py -q q3
```

### Q4 Round-Robin Value Planning, 2.5 points (2 code + 0.5 reflection)

Implement `RoundRobinRescuePlanner.run_value_iteration`.

Instead of updating all states in a batch, update one state per iteration,
cycling through the state list returned by the MDP. If the selected state
is terminal or has no legal actions, do not update it, but do count that as
one iteration.

> **Hint:** Cycle over `mdp.get_states()` in order and use
> `states[i % len(states)]`. A state with no legal actions is skipped for
> updating but still consumes that iteration. Do not filter it out of the
> list, or every later update falls out of step.

Useful checks:

```bash
python3.13 autograder.py -q q4
python3.13 rescue.py --map cyclic_corridor --agent cycle --iterations 31 --graphics
```

### Q5 Priority-Sweep Value Planning, 2.5 points (2 code + 0.5 reflection)

Implement `PrioritySweepRescuePlanner.run_value_iteration`.

Compute predecessors for each state, use `util.PriorityQueue`, and update
the states with the largest Bellman error first. Before the main loop,
compute each non-terminal state's Bellman error
`abs(V(s) - max_a Q(s, a))` and insert it with priority `-error` using
`queue.update`. Use `update`, not `push`: `update` only changes a state's
priority when the new error is larger. In the main loop, pop the
highest-priority state, update its value, then recompute each
predecessor's error and call `queue.update(predecessor, -error)` when
the error is greater than `theta`.

> **Hint:** `util.PriorityQueue` pops the smallest numeric priority, so a
> larger Bellman error must be stored as a more negative priority. Use
> `queue.update`, not `queue.push`, when a predecessor's error changes.

Useful check:

```bash
python3.13 autograder.py -q q5
python3.13 rescue.py --map debris_priority --agent priority --iterations 80
python3.13 rescue.py --map terrain_field --agent priority --iterations 40 --graphics
```

### Q6 Q-Learning, 3.5 points (3 code + 0.5 reflection)

Implement the core tabular Q-learning methods in `rescue_learning.py`:

- `get_q_value`
- `compute_value_from_q_values`
- `compute_action_from_q_values`
- `update`

Unseen state-action pairs have Q-value zero. When several actions tie for
the best value, choose randomly among the best actions. Use the standard
learning-rate convention `Q <- (1 - alpha) * Q + alpha * sample`, where
`sample = reward + discount * max_a Q(next_state, a)`.

> **Hint:** `alpha` weights the new sample and `1 - alpha` weights the old
> estimate. `alpha = 0.5` hides the difference, so the autograder also
> tests `alpha = 0.25`.

Useful check:

```bash
python3.13 autograder.py -q q6
```

### Q7 Exploration, 2 points (1.5 code + 0.5 reflection)

Implement `TabularRescueLearner.get_action` using epsilon-greedy action
selection. With probability `epsilon`, choose a random legal action.
Otherwise, choose the best current action. Return `None` when no legal
actions exist.

Useful check:

```bash
python3.13 autograder.py -q q7
```

### Q8 Learning Parameter Analysis, 1 point (0.5 code + 0.5 reflection)

In `scenario_answers.py`, implement `learning_settings()` by returning a tuple:

```python
return (epsilon, alpha, discount)
```

The values should allow a correct Q-learning agent to learn a reliable
route to the command base on `gusty_depot` after a moderate number of
training episodes across several random seeds. Use enough exploration to
learn, but not pure random exploration: the autograder expects
`epsilon < 0.8` and `discount >= 0.5`.

Useful check:

```bash
python3.13 autograder.py -q q8
```

### Q9 Rescue Q Agent, 3.5 points (3 code + 0.5 reflection)

`FieldRescueLearner` is a course-friendly wrapper around your Q-learning agent.
After Q6 and Q7 are correct, it should learn the `gusty_depot` map well
enough that its greedy test rollouts reach the command base.

Useful checks:

```bash
python3.13 autograder.py -q q9
python3.13 rescue.py --map gusty_depot --agent q --episodes 60 --graphics
```

### Q10 Approximate Q-Learning, 3 points (2.5 code + 0.5 reflection)

Implement `FeatureRescueLearner.get_q_value` and
`FeatureRescueLearner.update`. The Q-value is the dot product between feature
values and learned weights. The update should adjust each weight according
to the temporal-difference error.

> **Hint:** Compute the temporal-difference correction once before updating
> any weights. If you recompute it inside the feature loop, earlier weight
> changes alter the Q-value used for later weights.

This question uses `city_sector`, a 15x15 rescue map with more than 150
traversable states. The point is to share what the agent learns through
features such as target distance, terrain, hazard proximity, and transmit
outcomes instead of memorizing every state-action pair independently.

Useful checks:

```bash
python3.13 autograder.py -q q10
python3.13 rescue.py --map city_sector --agent approx --episodes 220
python3.13 rescue.py --map city_sector --agent approx --episodes 220 --graphics --watch
python3.13 rescue.py --map terrain_field --agent approx --extractor IdentityExtractor --episodes 60 --graphics
```

The optional `--extractor IdentityExtractor` flag lets you contrast
per-state/action identity features with `SimpleExtractor`'s shared rescue
features.

### Q11 Policy Iteration, 3 points (2.5 code + 0.5 reflection)

Implement `PolicyIterationRescuePlanner.run_policy_iteration` in
`mission_planning.py` (standard name: policy iteration).

Your planner should initialize a legal action for each non-terminal state,
repeatedly evaluate the current policy, then improve the policy by choosing
the best action under the evaluated values. Stop early when a full
improvement pass leaves the policy unchanged. Terminal states and states
with no legal actions should keep value zero and no policy action. Evaluate
the policy in batch: each evaluation sweep computes all new values from a
fixed copy of the previous sweep.

> **Hint:** Policy evaluation backs up the action your current policy
> already chose, not the maximum over actions. Taking the maximum turns
> this into value iteration; it can converge to the same answer, so the
> autograder also checks a short 2-improvement / 3-sweep budget where the
> two algorithms differ.

Useful checks:

```bash
python3.13 autograder.py -q q11
python3.13 rescue.py --map city_sector --agent policy --iterations 35 --graphics
```

### Q12 Stale Map: Planning vs. Learning, 2 points (1.5 code + 0.5 reflection)

`stale_avenue` uses the same walls in both models, but the stored
pre-disaster model ignores terrain penalties. The short avenue is now
water; the longer ring road is clear.

In `scenario_answers.py`, implement `stale_map_summary()` by returning a
dictionary with these keys:

```python
{
    "stale_route": "...",
    "learned_route": "...",
    "better_policy": "...",
    "why": "...",
}
```

The stale route should identify the flooded direct avenue, the learned
route should identify the longer clear route around the water, and the
explanation should name the model mismatch: planning trusts a stale terrain
model, while Q-learning samples the true rewards.

The autograder also checks the behavior. It runs your `RescueValuePlanner`
on a stale-terrain MDP, trains your `FieldRescueLearner` on the true
environment, and verifies that the learned route avoids water and earns a
higher true return.

Useful checks:

```bash
python3.13 autograder.py -q q12
python3.13 rescue.py --map stale_avenue --agent value --iterations 80 --stale-terrain --graphics
python3.13 rescue.py --map stale_avenue --agent q --episodes 120 --graphics
python3.13 rescue.py --compare --graphics
```

## Submission

Submit exactly these files to the code autograder:

```text
mission_planning.py
rescue_learning.py
scenario_answers.py
```
