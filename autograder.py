from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import random
import re
import signal
import traceback
from collections import Counter as WordCounter
from difflib import SequenceMatcher
from pathlib import Path

import util
from rescue_core.environment import run_greedy_episode, run_learning_episode
from rescue_core.location import GridLocation
from rescue_core.rescue_grid import RescueGridMDP, StaleTerrainRescueGridMDP, TERMINAL_REWARDS, TERMINAL_STATE, load_rescue_grid


TOTAL_POINTS = 32
REFLECTION_POINTS = 0.5
REFLECTION_MIN_WORDS = 25
QUESTION_TOTALS = {
    "q1": 3.5,
    "q2": 1,
    "q3": 4.5,
    "q4": 2.5,
    "q5": 2.5,
    "q6": 3.5,
    "q7": 2,
    "q8": 1,
    "q9": 3.5,
    "q10": 3,
    "q11": 3,
    "q12": 2,
}
QUESTION_POINTS = {
    question: total - REFLECTION_POINTS
    for question, total in QUESTION_TOTALS.items()
}
REFLECTION_LOCATIONS = {
    "q1": "mission_planning.py",
    "q2": "scenario_answers.py",
    "q3": "scenario_answers.py",
    "q4": "mission_planning.py",
    "q5": "mission_planning.py",
    "q6": "rescue_learning.py",
    "q7": "rescue_learning.py",
    "q8": "scenario_answers.py",
    "q9": "rescue_learning.py",
    "q10": "rescue_learning.py",
    "q11": "mission_planning.py",
    "q12": "scenario_answers.py",
}

CONCRETE_REFLECTION_TERMS = {
    "mission_planning.py", "rescue_learning.py", "scenario_answers.py", "autograder.py",
    "rescue.py", "feature_extractors.py", "rescue_grid.py",
    "RescueValuePlanner", "RoundRobinRescuePlanner",
    "PrioritySweepRescuePlanner", "PolicyIterationRescuePlanner", "TabularRescueLearner",
    "FieldRescueLearner", "FeatureRescueLearner", "SimpleExtractor",
    "StaleTerrainRescueGridMDP",
    "run_value_iteration", "run_policy_iteration", "compute_q_value_from_values",
    "compute_action_from_values", "get_q_value", "compute_value_from_q_values",
    "compute_action_from_q_values", "get_action", "get_weights",
    "causeway_settings", "near_risky_settings", "near_cautious_settings", "base_risky_settings", "base_cautious_settings",
    "avoid_outcomes_settings", "learning_settings", "triage_training", "aftershock_causeway",
    "triage_tradeoff", "cyclic_corridor", "debris_priority", "terrain_field", "city_sector",
    "gusty_depot", "stale_avenue", "stale_map_summary", "stale terrain",
    "python3.13 autograder.py", "autograder.py -q",
    "rescue.py --map", "Transmit", "command base", "survivor station",
}

GENAI_DISCLOSURE_PATTERNS = [
    r"\bgen[- ]?ai\b",
    r"\bgenerative\b",
    r"\bartificial intelligence\b",
    r"\bmachine learning\b",
    r"\bml\b",
    r"\blarge language models?\b",
    r"\bchatgpt\b",
    r"\bopenai\b",
    r"\bcopilot\b",
    r"\bclaude\b",
    r"\bgemini\b",
    r"\bcursor\b",
    r"\bperplexity\b",
    r"\bdeepseek\b",
    r"\bgrok\b",
    r"\bwindsurf\b",
    r"\bmistral\b",
    r"\bllama\b",
    r"\btabnine\b",
    r"\bcodeium\b",
    r"\bqodo\b",
    r"\bcoding assistants?\b",
    r"\bcode assistants?\b",
    r"\bprogramming assistants?\b",
    r"\bchatbots?\b",
    r"\bassistant\b",
    r"\bai\b",
    r"\ba\.\s?i\.",
    r"\bdid not\s+(?:use|rely on|ask|consult)\s+(?:any\s+)?(?:gen[- ]?ai|ai|tools?|outside help|external help|coding help|coding assistance|coding assistants?|code assistants?|programming assistants?)\b",
    r"\bdidn't\s+(?:use|rely on|ask|consult)\s+(?:any\s+)?(?:gen[- ]?ai|ai|tools?|outside help|external help|coding help|coding assistance|coding assistants?|code assistants?|programming assistants?)\b",
    r"\bwithout\s+(?:using\s+)?(?:any\s+)?(?:gen[- ]?ai|ai|tools?|outside help|external help|coding help|coding assistance|coding assistants?|code assistants?|programming assistants?|chatbots?|websites?)\b",
    r"\bno\s+(?:gen[- ]?ai|ai|tools?|outside help|external help|coding help|coding assistance|coding assistants?|code assistants?|programming assistants?)\b",
    r"\b(?:on my own|by myself|myself|independently|unaided|solo|my own work)\b",
    r"\bnobody\b.*\bhelp(?:ed)?\b",
    r"\bno\s+(?:one|-?one)\s+help(?:ed)?\b",
    r"\bno-one\s+help(?:ed)?\b",
]

VERIFICATION_PATTERNS = [
    r"\b(?:ran|run|runs|running|test(?:ed|ing|s)?|check(?:ed|ing|s)?|verify|verifies|verified|verifying|compare|compares|compared|comparing|debug(?:s|ged|ging)?|inspect(?:s|ed|ing)?|trace|traces|traced|tracing|visualize|visualizes|visualized|visualizing|confirm(?:s|ed|ing)?|validate|validates|validated|validating|evaluate|evaluates|evaluated|evaluating|review(?:s|ed|ing)?|print(?:s|ed|ing)?|prove|proves|proved|proving|cross-?reference|cross-?references|cross-?referenced|cross-?referencing)\b",
    r"\b(?:step|stepped|stepping)\s+through\b",
    r"\bautograder\.py\b",
    r"\brescue\.py\b",
]

REFLECTION_STOPWORDS = {
    "i", "me", "my", "this", "that", "the", "a", "an", "and", "or", "to",
    "for", "of", "in", "on", "with", "by", "it", "is", "was", "were",
    "be", "because", "did", "not", "use", "used", "answer", "question",
    "q", "genai", "ai",
}
PROJECT_ROOT = Path(__file__).resolve().parent


class OracleRescueValuePlanner:
    def __init__(self, mdp, discount=0.9, iterations=100):
        self.mdp = mdp
        self.discount = discount
        self.iterations = iterations
        self.values = util.Counter()
        self.run_value_iteration()

    def run_value_iteration(self):
        for _ in range(self.iterations):
            next_values = util.Counter()
            for state in self.mdp.get_states():
                actions = self.mdp.get_possible_actions(state)
                if actions:
                    next_values[state] = max(self.get_q_value_with_values(state, action, self.values) for action in actions)
                else:
                    next_values[state] = 0.0
            self.values = next_values

    def get_q_value_with_values(self, state, action, values):
        total = 0.0
        for next_state, probability in self.mdp.get_transition_states_and_probs(state, action):
            reward = self.mdp.get_reward(state, action, next_state)
            total += probability * (reward + self.discount * values[next_state])
        return total

    def get_value(self, state):
        return self.values[state]

    def get_q_value(self, state, action):
        return self.get_q_value_with_values(state, action, self.values)

    def get_policy(self, state):
        actions = self.mdp.get_possible_actions(state)
        if not actions:
            return None
        return max(actions, key=lambda action: self.get_q_value(state, action))


class OracleRoundRobinRescuePlanner(OracleRescueValuePlanner):
    def run_value_iteration(self):
        states = self.mdp.get_states()
        if not states:
            return
        for i in range(self.iterations):
            state = states[i % len(states)]
            actions = self.mdp.get_possible_actions(state)
            if actions:
                self.values[state] = max(self.get_q_value(state, action) for action in actions)


class OraclePrioritySweepRescuePlanner(OracleRoundRobinRescuePlanner):
    def __init__(self, mdp, discount=0.9, iterations=100, theta=1e-5):
        self.theta = theta
        super().__init__(mdp, discount, iterations)

    def run_value_iteration(self):
        predecessors = {state: set() for state in self.mdp.get_states()}
        for state in self.mdp.get_states():
            for action in self.mdp.get_possible_actions(state):
                for next_state, probability in self.mdp.get_transition_states_and_probs(state, action):
                    if probability > 0:
                        predecessors.setdefault(next_state, set()).add(state)

        queue = util.PriorityQueue()
        for state in self.mdp.get_states():
            actions = self.mdp.get_possible_actions(state)
            if not actions:
                continue
            best_q = max(self.get_q_value(state, action) for action in actions)
            queue.update(state, -abs(self.values[state] - best_q))

        for _ in range(self.iterations):
            if queue.is_empty():
                break
            state = queue.pop()
            actions = self.mdp.get_possible_actions(state)
            if actions:
                self.values[state] = max(self.get_q_value(state, action) for action in actions)
            for predecessor in predecessors.get(state, set()):
                actions = self.mdp.get_possible_actions(predecessor)
                if not actions:
                    continue
                best_q = max(self.get_q_value(predecessor, action) for action in actions)
                diff = abs(self.values[predecessor] - best_q)
                if diff > self.theta:
                    queue.update(predecessor, -diff)


class OraclePolicyIterationRescuePlanner(OracleRescueValuePlanner):
    def __init__(self, mdp, discount=0.9, iterations=100, eval_iterations=100, theta=1e-6):
        self.eval_iterations = eval_iterations
        self.theta = theta
        self.policy = {}
        super().__init__(mdp, discount, iterations)

    def run_value_iteration(self):
        self.run_policy_iteration()

    def run_policy_iteration(self):
        states = self.mdp.get_states()
        for state in states:
            actions = self.mdp.get_possible_actions(state)
            if actions and state not in self.policy:
                self.policy[state] = actions[0]

        for _ in range(self.iterations):
            for _ in range(self.eval_iterations):
                next_values = util.Counter()
                delta = 0.0
                for state in states:
                    action = self.policy.get(state)
                    if action is None:
                        next_values[state] = 0.0
                    else:
                        next_values[state] = self.get_q_value_with_values(state, action, self.values)
                    delta = max(delta, abs(next_values[state] - self.values[state]))
                self.values = next_values
                if delta < self.theta:
                    break

            stable = True
            for state in states:
                actions = self.mdp.get_possible_actions(state)
                if not actions:
                    continue
                old_action = self.policy.get(state)
                best_action = max(actions, key=lambda action: self.get_q_value(state, action))
                self.policy[state] = best_action
                if best_action != old_action:
                    stable = False
            if stable:
                break

    def get_policy(self, state):
        actions = self.mdp.get_possible_actions(state)
        if not actions:
            return None
        return self.policy.get(state) or max(actions, key=lambda action: self.get_q_value(state, action))


class OracleTabularRescueLearner:
    def __init__(self, epsilon=0.3, alpha=0.5, discount=0.9, get_legal_actions=None):
        self.epsilon = epsilon
        self.alpha = alpha
        self.discount = discount
        self.q_values = util.Counter()
        self._get_legal_actions = get_legal_actions or (lambda state: [])

    def get_legal_actions(self, state):
        return self._get_legal_actions(state)

    def get_q_value(self, state, action):
        return self.q_values[(state, action)]

    def compute_value_from_q_values(self, state):
        legal = self.get_legal_actions(state)
        if not legal:
            return 0.0
        return max(self.get_q_value(state, action) for action in legal)

    def compute_action_from_q_values(self, state):
        legal = self.get_legal_actions(state)
        if not legal:
            return None
        best = self.compute_value_from_q_values(state)
        choices = [action for action in legal if math.isclose(self.get_q_value(state, action), best, abs_tol=1e-12)]
        return random.choice(choices)

    def get_action(self, state):
        legal = self.get_legal_actions(state)
        if not legal:
            return None
        if random.random() < self.epsilon:
            return random.choice(legal)
        return self.compute_action_from_q_values(state)

    def update(self, state, action, next_state, reward):
        old = self.get_q_value(state, action)
        target = reward + self.discount * self.compute_value_from_q_values(next_state)
        self.q_values[(state, action)] = (1 - self.alpha) * old + self.alpha * target


def make_mdp(name, discount=None, noise=None, living_reward=None):
    grid = load_rescue_grid(name)
    return RescueGridMDP(grid, discount=discount, noise=noise, living_reward=living_reward)


def close_enough(actual, expected, tol=1e-3):
    return abs(actual - expected) <= tol


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def format_points(value):
    value = float(value)
    if value.is_integer():
        return str(int(value))
    return f"{value:.2f}".rstrip("0").rstrip(".")


class ReflectionError(AssertionError):
    pass


def _clean_comment_line(line):
    text = line.strip()
    if text.startswith("#"):
        text = text[1:].strip()
    return text


def _read_project_text(path):
    return path.read_text(encoding="utf-8", errors="replace")


def _reflection_message(qid, filename, issue, found=None):
    qlabel = qid.upper()
    found_text = f"\n\nFound:\n{found}" if found else ""
    return (
        f"Expected behavior:\n"
        f"Complete the plain-comment self-reflection block for {qlabel}.\n\n"
        f"Where to complete it:\n"
        f"{filename}, inside the block labeled:\n"
        f"=== {qlabel} SELF-REFLECTION (0.5 point) ===\n\n"
        f"What to write:\n"
        f"Write at least {REFLECTION_MIN_WORDS} words total. Aim for 3-5 sentences.\n"
        f"Say whether you used GenAI, artificial intelligence, machine learning, or a coding assistant for this question.\n"
        f"If yes, name the tool and summarize or copy the prompt(s). If no, explain why not.\n"
        f"Say how you checked your answer, and include at least one concrete project detail such as a function name, file name, map name, test id, or command.\n\n"
        f"Issue found:\n"
        f"{issue}{found_text}\n\n"
        f"Example:\n"
        f"# I did not use GenAI for this question because I wanted to practice the Bellman update myself.\n"
        f"# I checked my answer by running python3.13 autograder.py -q {qid} and inspecting {filename}."
    )


def _find_reflection_span(qid):
    qlabel = qid.upper()
    filename = REFLECTION_LOCATIONS[qid]
    path = PROJECT_ROOT / filename
    if not path.exists():
        raise ReflectionError(_reflection_message(qid, filename, f"{filename} was not found."))

    lines = _read_project_text(path).splitlines()
    start_text = f"=== {qlabel} SELF-REFLECTION"
    end_text = f"=== END {qlabel} SELF-REFLECTION ==="

    start_idx = next((i for i, line in enumerate(lines) if start_text in line), None)
    if start_idx is None:
        raise ReflectionError(_reflection_message(
            qid, filename, f"The {qlabel} self-reflection block is missing."
        ))

    end_idx = next((i for i in range(start_idx + 1, len(lines)) if end_text in lines[i]), None)
    if end_idx is None:
        raise ReflectionError(_reflection_message(
            qid, filename, f"The {qlabel} self-reflection block has no END marker."
        ))

    response_idx = next((i for i in range(start_idx + 1, end_idx) if "YOUR RESPONSE:" in lines[i]), None)
    if response_idx is None:
        raise ReflectionError(_reflection_message(
            qid, filename, "The block is present, but the YOUR RESPONSE marker is missing."
        ))
    return filename, lines, start_idx, response_idx, end_idx


def _extract_reflection_response(qid):
    filename, lines, start_idx, response_idx, end_idx = _find_reflection_span(qid)
    instruction_lines = [_clean_comment_line(line) for line in lines[start_idx + 1:response_idx]]
    instruction_lines = [
        line for line in instruction_lines
        if line and not line.startswith("===") and "YOUR RESPONSE:" not in line
    ]
    response_lines = [_clean_comment_line(line) for line in lines[response_idx + 1:end_idx]]
    response_lines = [
        line for line in response_lines
        if line and not line.startswith("===") and "YOUR RESPONSE:" not in line
    ]
    response = re.sub(r"\s+", " ", " ".join(response_lines)).strip()
    instruction_text = re.sub(r"\s+", " ", " ".join(instruction_lines)).strip()
    return filename, response, instruction_text


def has_genai_disclosure(response):
    lowered = response.lower()
    return any(re.search(pattern, lowered) for pattern in GENAI_DISCLOSURE_PATTERNS)


def has_verification_evidence(response):
    lowered = response.lower()
    return any(re.search(pattern, lowered) for pattern in VERIFICATION_PATTERNS)


def has_concrete_project_detail(response):
    lowered = response.lower()
    for term in CONCRETE_REFLECTION_TERMS:
        pattern = r"(?<![A-Za-z0-9_])" + re.escape(term.lower()) + r"(?![A-Za-z0-9_])"
        if re.search(pattern, lowered):
            return True
    if re.search(r"\bq(?:10|[1-9])(?:\.(?:r|[1-9]))?\b", lowered):
        return True
    if re.search(r"\b(?:python3(?:\.13)?|py -3\.13)\b", lowered) and (
        "autograder.py" in lowered or "rescue.py" in lowered
    ):
        return True
    return False


def _normalize_reflection_words(text):
    return [
        token.lower()
        for token in re.findall(r"[A-Za-z0-9_./-]+", text)
        if token.lower() not in REFLECTION_STOPWORDS
    ]


def has_instruction_overlap_problem(response, instruction_text):
    raw_words = re.findall(r"[A-Za-z0-9']+", response)
    response_words = _normalize_reflection_words(response)
    instruction_words = set(_normalize_reflection_words(instruction_text))
    if len(raw_words) < 12 or not response_words or not instruction_words:
        return False
    overlap = sum(1 for word in response_words if word in instruction_words)
    distinct_overlap = len(set(response_words) & instruction_words)
    return distinct_overlap >= 8 and overlap / len(response_words) >= 0.72


def has_filler_problem(response):
    lowered = response.lower()
    return bool(re.search(r"\b(?:lorem\s+ipsum|zzz|qqq|asdf|qwerty)\b", lowered))


def has_repetition_problem(response):
    tokens = _normalize_reflection_words(response)
    if len(tokens) < 12:
        return False
    token, count = WordCounter(tokens).most_common(1)[0]
    return count >= 5 and count / len(tokens) > 0.25


def has_duplicate_reflection(qid, response):
    raw_words = re.findall(r"[A-Za-z0-9']+", response)
    current = " ".join(_normalize_reflection_words(response))
    if len(raw_words) < 12 or not current:
        return None
    ordered_qids = list(REFLECTION_LOCATIONS)
    for other_qid in ordered_qids[:ordered_qids.index(qid)]:
        try:
            _, other_response, _ = _extract_reflection_response(other_qid)
        except ReflectionError:
            continue
        other_raw_words = re.findall(r"[A-Za-z0-9']+", other_response)
        other = " ".join(_normalize_reflection_words(other_response))
        if len(other_raw_words) < 12 or not other:
            continue
        if SequenceMatcher(None, current, other).ratio() >= 0.90:
            return other_qid
    return None


def check_reflection(qid):
    filename, response, instruction_text = _extract_reflection_response(qid)

    placeholders = {
        "todo", "tbd", "n/a", "na", "none", "no", "...", ".", "placeholder",
        "your response", "write your response here", "replace this text",
    }
    normalized = response.lower().strip()
    normalized = re.sub(r"[^a-z0-9\s/.-]", "", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()

    if not response:
        raise ReflectionError(_reflection_message(
            qid, filename, "The block is present, but YOUR RESPONSE is blank."
        ))
    if normalized in placeholders:
        raise ReflectionError(_reflection_message(
            qid, filename, "The response appears to be placeholder text.", found=response
        ))
    if has_filler_problem(response):
        raise ReflectionError(_reflection_message(
            qid, filename, "The response appears to contain filler text rather than a reflection.", found=response
        ))

    words = re.findall(r"[A-Za-z0-9']+", response)
    if len(words) < REFLECTION_MIN_WORDS:
        raise ReflectionError(_reflection_message(
            qid, filename,
            f"The response is too short to count as a complete reflection. It has {len(words)} words; expected at least {REFLECTION_MIN_WORDS}.",
            found=response,
        ))
    if has_instruction_overlap_problem(response, instruction_text):
        raise ReflectionError(_reflection_message(
            qid, filename,
            "The response mostly repeats the self-reflection instructions. Write your own reflection instead of copying the prompt text.",
            found=response,
        ))
    duplicate_qid = has_duplicate_reflection(qid, response)
    if duplicate_qid is not None:
        raise ReflectionError(_reflection_message(
            qid, filename,
            f"This response is almost identical to the earlier {duplicate_qid.upper()} self-reflection. Each question needs its own reflection.",
            found=response,
        ))
    if not has_genai_disclosure(response):
        raise ReflectionError(_reflection_message(
            qid, filename,
            "The response does not clearly say whether you used GenAI, artificial intelligence, machine learning, a coding assistant, or no such tool for this question.",
            found=response,
        ))
    if not has_verification_evidence(response):
        raise ReflectionError(_reflection_message(
            qid, filename,
            "The response does not explain how you checked, tested, verified, debugged, or inspected your answer.",
            found=response,
        ))
    if not has_concrete_project_detail(response):
        raise ReflectionError(_reflection_message(
            qid, filename,
            "The response is too generic. Include at least one concrete project detail such as a function name, file name, map name, test id, or command.",
            found=response,
        ))
    if has_repetition_problem(response):
        raise ReflectionError(_reflection_message(
            qid, filename,
            "The response repeats the same nontrivial word too many times and appears to be filler rather than a reflection.",
            found=response,
        ))

    return f"Completed self-reflection in {filename} ({len(words)} words)."


ORIGINAL_REQUIRE = require
ORIGINAL_CLOSE_ENOUGH = close_enough


def compare_agent_values(student, oracle, states, label):
    for state in states:
        actual = student.get_value(state)
        expected = oracle.get_value(state)
        require(close_enough(actual, expected), f"{label}: value mismatch at {state}: got {actual:.6f}, expected {expected:.6f}")
        expected_action = oracle.get_policy(state)
        actual_action = student.get_policy(state)
        require(actual_action == expected_action, f"{label}: policy mismatch at {state}: got {actual_action}, expected {expected_action}")


def import_student_modules():
    restore = restore_grading_state
    modules = {
        "mission_planning": importlib.import_module("mission_planning"),
        "rescue_learning": importlib.import_module("rescue_learning"),
        "scenario_answers": importlib.import_module("scenario_answers"),
    }
    restore(fail=True)
    return modules


def test_q1(mods):
    vi = mods["mission_planning"]
    mdp = make_mdp("triage_training")
    student = vi.RescueValuePlanner(mdp, discount=mdp.discount, iterations=8)
    oracle = OracleRescueValuePlanner(mdp, discount=mdp.discount, iterations=8)
    states = mdp.get_states()
    compare_agent_values(student, oracle, states, "Q1")
    q_actual = student.get_q_value(mdp.get_start_state(), "East")
    q_expected = oracle.get_q_value(mdp.get_start_state(), "East")
    require(close_enough(q_actual, q_expected), f"Q1: Q-value mismatch for start/East: got {q_actual:.6f}, expected {q_expected:.6f}")


def test_q2(mods):
    answer = mods["scenario_answers"].causeway_settings()
    require(isinstance(answer, tuple) and len(answer) == 2, "Q2 must return a tuple (discount, noise).")
    discount, noise = answer
    require(isinstance(discount, (int, float)) and isinstance(noise, (int, float)), "Q2 values must be numeric.")
    changed = (not close_enough(discount, 0.9)) + (not close_enough(noise, 0.2))
    require(changed == 1, "Q2 must change exactly one parameter from the defaults (0.9, 0.2).")
    mdp = make_mdp("aftershock_causeway", discount=discount, noise=noise, living_reward=0.0)
    default_mdp = make_mdp("aftershock_causeway", discount=0.9, noise=0.2, living_reward=0.0)
    default_agent = OracleRescueValuePlanner(default_mdp, discount=0.9, iterations=100)
    require(default_agent.get_policy(default_mdp.get_start_state()) == "West", "Q2 setup error: the default aftershock_causeway policy should choose the adjacent survivor station.")
    agent = OracleRescueValuePlanner(mdp, discount=discount, iterations=100)
    action = agent.get_policy(mdp.get_start_state())
    require(action == "East", f"Q2 settings should make RescueBot attempt the bridge crossing; first action was {action}.")


def deterministic_step(mdp, state, action):
    if action == "Transmit":
        return TERMINAL_STATE
    return mdp._move(state, action)


def classify_discount_policy(params):
    if params == "NOT POSSIBLE":
        return ("not_possible", [])
    require(isinstance(params, tuple) and len(params) == 3, "Q3 answers must be 3-item tuples or 'NOT POSSIBLE'.")
    discount, noise, living_reward = params
    require(all(isinstance(x, (int, float)) for x in params), "Q3 parameters must be numeric.")
    mdp = make_mdp("triage_tradeoff", discount=discount, noise=noise, living_reward=living_reward)
    agent = OracleRescueValuePlanner(mdp, discount=discount, iterations=120)
    state = mdp.get_start_state()
    path = [state]
    for _ in range(30):
        action = agent.get_policy(state)
        if action is None:
            return ("avoid_all", path)
        if action == "Transmit":
            tile = mdp.grid.tile_at(state)
            if tile == "S":
                return ("close", path)
            if tile == "B":
                return ("distant", path)
            if tile == "X":
                return ("collapse", path)
        state = deterministic_step(mdp, state, action)
        path.append(state)
        if state == TERMINAL_STATE:
            return ("avoid_all", path)
    return ("avoid_all", path)


def route_kind(path):
    if len(path) <= 2:
        return "avoid"
    mdp = make_mdp("triage_tradeoff")
    collapse_cells = [
        state for state in mdp.get_states()
        if state != TERMINAL_STATE and mdp.grid.tile_at(state) == "X"
    ]
    for loc in path[1:]:
        if loc == TERMINAL_STATE or mdp.grid.tile_at(loc) in TERMINAL_REWARDS:
            continue
        for collapse in collapse_cells:
            if loc.manhattan_distance(collapse) == 1:
                return "risk"
    return "avoid"


def test_q3(mods):
    analysis = mods["scenario_answers"]
    expected = {
        "near_risky_settings": ("not_possible", None),
        "near_cautious_settings": ("close", "avoid"),
        "base_risky_settings": ("distant", "risk"),
        "base_cautious_settings": ("distant", "avoid"),
        "avoid_outcomes_settings": ("avoid_all", None),
    }
    for name, (target, route) in expected.items():
        result, path = classify_discount_policy(getattr(analysis, name)())
        require(result == target, f"{name} produced {result}, expected {target}. Path: {path}")
        if route is not None:
            actual_route = route_kind(path)
            require(actual_route == route, f"{name} used {actual_route} route, expected {route}. Path: {path}")


def test_q4(mods):
    vi = mods["mission_planning"]
    mdp = make_mdp("cyclic_corridor")
    states = mdp.get_states()
    for iterations in (23, 31):
        student = vi.RoundRobinRescuePlanner(mdp, discount=mdp.discount, iterations=iterations)
        oracle = OracleRoundRobinRescuePlanner(mdp, discount=mdp.discount, iterations=iterations)
        compare_agent_values(student, oracle, states, f"Q4 iterations={iterations}")


def test_q5(mods):
    vi = mods["mission_planning"]
    configs = [
        ("debris_priority", 80, 1e-5),
        ("terrain_field", 40, 1e-5),
        ("gusty_depot", 30, 1e-5),
        ("debris_priority", 80, 0.5),
    ]
    for map_name, iterations, theta in configs:
        mdp = make_mdp(map_name)
        student = vi.PrioritySweepRescuePlanner(mdp, discount=mdp.discount, iterations=iterations, theta=theta)
        oracle = OraclePrioritySweepRescuePlanner(mdp, discount=mdp.discount, iterations=iterations, theta=theta)
        states = mdp.get_states()
        compare_agent_values(student, oracle, states, f"Q5 {map_name} theta={theta}")


def test_q6(mods):
    ql = mods["rescue_learning"]
    legal = {
        "a": ["East", "West"],
        "b": ["North", "South"],
        "terminal": [],
    }
    agent = ql.TabularRescueLearner(epsilon=0.0, alpha=0.5, discount=0.9, get_legal_actions=lambda state: legal[state])
    require(agent.get_q_value("a", "East") == 0.0, "Q6: unseen Q-values must be zero.")
    agent.update("a", "East", "b", 10.0)
    require(close_enough(agent.get_q_value("a", "East"), 5.0), "Q6: first update should set Q(a,East) to 5.0.")
    agent.update("b", "North", "terminal", 8.0)
    agent.update("a", "West", "b", 2.0)
    expected = 0.5 * (2.0 + 0.9 * 4.0)
    require(close_enough(agent.get_q_value("a", "West"), expected), f"Q6: update with future value was wrong; expected {expected:.3f}.")
    require(close_enough(agent.compute_value_from_q_values("terminal"), 0.0), "Q6: terminal value should be zero.")
    require(agent.compute_action_from_q_values("a") == "East", "Q6: best action should use current Q-values.")
    alpha_agent = ql.TabularRescueLearner(epsilon=0.0, alpha=0.25, discount=0.9, get_legal_actions=lambda state: legal[state])
    alpha_agent.update("b", "North", "terminal", 16.0)
    alpha_agent.update("a", "East", "b", 2.0)
    expected = 0.25 * (2.0 + 0.9 * 4.0)
    require(close_enough(alpha_agent.get_q_value("a", "East"), expected), f"Q6: alpha=0.25 update was wrong; expected {expected:.3f}.")
    alpha_agent.update("a", "East", "terminal", 8.0)
    expected = 0.75 * expected + 0.25 * 8.0
    require(close_enough(alpha_agent.get_q_value("a", "East"), expected), f"Q6: update should blend old and new estimates; expected {expected:.3f}.")


def test_q7(mods):
    ql = mods["rescue_learning"]
    random.seed(4)
    legal = {"s": ["North", "South", "East"], "done": []}
    agent = ql.TabularRescueLearner(epsilon=0.0, alpha=0.5, discount=0.9, get_legal_actions=lambda state: legal[state])
    agent.update("s", "East", "done", 6.0)
    agent.update("s", "North", "done", 2.0)
    require(agent.get_action("s") == "East", "Q7: epsilon 0 should exploit the best action.")
    require(agent.get_action("done") is None, "Q7: get_action must return None when no legal actions exist.")
    explorer = ql.TabularRescueLearner(epsilon=1.0, alpha=0.5, discount=0.9, get_legal_actions=lambda state: legal[state])
    explorer.update("s", "South", "done", 20.0)
    choices = [explorer.get_action("s") for _ in range(80)]
    require(all(choice in legal["s"] for choice in choices), "Q7: exploration chose an illegal action.")
    require(len(set(choices)) > 1, "Q7: epsilon 1 should explore more than one legal action over many calls.")
    require(any(choice != "South" for choice in choices), "Q7: epsilon 1 should sometimes ignore the current best action.")
    tie_agent = ql.TabularRescueLearner(epsilon=0.0, alpha=0.5, discount=0.9, get_legal_actions=lambda state: legal[state])
    tie_agent.update("s", "North", "done", 6.0)
    tie_agent.update("s", "East", "done", 6.0)
    tie_choices = [tie_agent.compute_action_from_q_values("s") for _ in range(80)]
    require(set(tie_choices) == {"North", "East"}, "Q7: tied best actions should be broken randomly among all best actions.")


def train_oracle_q(mdp, epsilon, alpha, discount, episodes=10, seed=11, trials=40):
    random.seed(seed)
    agent = OracleTabularRescueLearner(epsilon=epsilon, alpha=alpha, discount=discount, get_legal_actions=mdp.get_possible_actions)
    for episode in range(episodes):
        run_learning_episode(agent, mdp, seed=seed + episode)
    successes = 0
    for trial in range(trials):
        result = run_greedy_episode(agent, mdp, seed=seed + 1000 + trial)
        if result["outcome"] == "B":
            successes += 1
    return successes


def test_q8(mods):
    random.seed(8)
    answer = mods["scenario_answers"].learning_settings()
    require(isinstance(answer, tuple) and len(answer) == 3, "Q8 must return (epsilon, alpha, discount).")
    epsilon, alpha, discount = answer
    require(all(isinstance(x, (int, float)) for x in answer), "Q8 parameters must be numeric.")
    require(0.0 <= epsilon <= 1.0 and 0.0 < alpha <= 1.0 and 0.0 <= discount <= 1.0, "Q8 parameters must be in valid ranges.")
    require(epsilon < 0.8, "Q8 should not use pure random exploration for every training action.")
    require(discount >= 0.5, "Q8 should keep enough future reward to value the command-base route.")
    mdp = make_mdp("gusty_depot")
    totals = [train_oracle_q(mdp, epsilon, alpha, discount, episodes=80, seed=seed) for seed in (8, 18, 28)]
    baseline = train_oracle_q(mdp, 1.0, 0.0, 0.9, episodes=0, seed=8)
    good_runs = sum(total >= 30 for total in totals)
    require(good_runs >= 2, f"Q8 parameters should reach at least 30/40 greedy successes on two of three training seeds; got {totals}.")
    require(max(totals) > baseline, f"Q8 parameters should beat an untrained random baseline; got {totals} vs {baseline}.")


def test_q9(mods):
    ql = mods["rescue_learning"]
    random.seed(9)
    mdp = make_mdp("gusty_depot")
    agent = ql.FieldRescueLearner(get_legal_actions=mdp.get_possible_actions)
    for episode in range(60):
        run_learning_episode(agent, mdp, seed=200 + episode)
    successes = 0
    for trial in range(30):
        result = run_greedy_episode(agent, mdp, seed=500 + trial)
        if result["outcome"] == "B":
            successes += 1
    require(successes >= 26, f"Q9: FieldRescueLearner reached the command base on gusty_depot in {successes}/30 greedy rollouts; expected at least 26.")


def test_q10(mods):
    ql = mods["rescue_learning"]
    random.seed(12)
    mdp = make_mdp("city_sector")
    passable = [state for state in mdp.get_states() if state != TERMINAL_STATE]
    require(mdp.grid.width == 15 and mdp.grid.height == 15, "Q10 setup error: city_sector should be exactly 15 by 15.")
    require(len(passable) >= 150, "Q10 setup error: city_sector should have at least 150 traversable states.")
    agent = ql.FeatureRescueLearner(
        epsilon=0.0,
        alpha=0.4,
        discount=0.9,
        mdp=mdp,
        get_legal_actions=mdp.get_possible_actions,
    )
    start = mdp.get_start_state()
    east = mdp._move(start, "East")
    features = agent.feat_extractor.get_features(start, "East")
    agent.update(start, "East", east, 10.0)
    for feature, value in features.items():
        expected = 0.4 * 10.0 * value
        actual = agent.get_weights()[feature]
        require(close_enough(actual, expected, tol=1e-6), f"Q10: weight {feature!r} was {actual:.6f}, expected {expected:.6f}.")
    agent.update(east, "East", mdp._move(east, "East"), 1.0)
    q_value = agent.get_q_value(start, "East")
    manual = sum(agent.get_weights()[feature] * value for feature, value in features.items())
    require(close_enough(q_value, manual, tol=1e-6), "Q10: get_q_value should be a dot product of weights and features.")
    base_state = next(state for state in mdp.get_states() if state != TERMINAL_STATE and mdp.grid.tile_at(state) == "B")
    before = agent.get_weights()["transmit_base"]
    agent.update(base_state, "Transmit", TERMINAL_STATE, 10.0)
    after = agent.get_weights()["transmit_base"]
    require(after > before, "Q10: approximate-Q update should adjust the base-transmit feature weight.")
    scores = []
    for run_index, global_seed in enumerate((0, 1, 2, 3, 4, 5, 6)):
        random.seed(global_seed)
        learner = ql.FeatureRescueLearner(
            epsilon=0.2,
            alpha=0.2,
            discount=0.9,
            mdp=mdp,
            get_legal_actions=mdp.get_possible_actions,
        )
        for episode in range(220):
            run_learning_episode(learner, mdp, seed=700 + run_index * 1000 + episode, max_steps=100)
        successes = 0
        for trial in range(20):
            result = run_greedy_episode(learner, mdp, seed=1200 + run_index * 1000 + trial, max_steps=110)
            if result["outcome"] == "B":
                successes += 1
        scores.append(successes)
    median_successes = sorted(scores)[len(scores) // 2]
    require(median_successes >= 12, f"Q10: FeatureRescueLearner should generalize on city_sector; median command-base success was {median_successes}/20 across seeded runs {scores}.")


def test_q11(mods):
    vi = mods["mission_planning"]
    configs = [
        ("triage_tradeoff", 2, 3),
        ("triage_tradeoff", 30, 120),
        ("city_sector", 35, 160),
    ]
    for map_name, iterations, eval_iterations in configs:
        mdp = make_mdp(map_name)
        student = vi.PolicyIterationRescuePlanner(
            mdp,
            discount=mdp.discount,
            iterations=iterations,
            eval_iterations=eval_iterations,
            theta=1e-7,
        )
        oracle = OraclePolicyIterationRescuePlanner(
            mdp,
            discount=mdp.discount,
            iterations=iterations,
            eval_iterations=eval_iterations,
            theta=1e-7,
        )
        compare_agent_values(student, oracle, mdp.get_states(), f"Q11 {map_name}")


def path_uses_tile(mdp, path, tile):
    return any(
        state != TERMINAL_STATE and mdp.grid.tile_at(state) == tile
        for state in path
    )


def summarize_path_actions(actions):
    return " ".join(actions) if actions else "(no actions)"


def q12_summary_values_are_distinct(summary):
    keys = ("stale_route", "learned_route", "better_policy", "why")
    normalized = {
        key: re.sub(r"\s+", " ", str(summary.get(key, "")).lower()).strip()
        for key in keys
    }
    require(len(set(normalized.values())) >= 3, "Q12: the four stale_map_summary values should not all repeat the same text.")
    for index, left in enumerate(keys):
        for right in keys[index + 1:]:
            left_text = normalized[left]
            right_text = normalized[right]
            if not left_text or not right_text:
                continue
            similarity = SequenceMatcher(None, left_text, right_text).ratio()
            require(similarity < 0.90, f"Q12: stale_map_summary values for {left!r} and {right!r} are too similar.")


def test_q12(mods):
    vi = mods["mission_planning"]
    ql = mods["rescue_learning"]
    analysis = mods["scenario_answers"]
    grid = load_rescue_grid("stale_avenue")
    true_mdp = RescueGridMDP(grid)
    stale_mdp = StaleTerrainRescueGridMDP(grid)

    stale_planner = vi.RescueValuePlanner(stale_mdp, discount=stale_mdp.discount, iterations=80)
    stale_result = run_greedy_episode(stale_planner, true_mdp, seed=120, max_steps=40)
    require(stale_result["outcome"] == "B", f"Q12: the stale-map planner should still reach the command base; got outcome {stale_result['outcome']}.")
    require(path_uses_tile(true_mdp, stale_result["path"], "w"), f"Q12: the stale-map planner should choose the flooded avenue. Actions: {summarize_path_actions(stale_result['actions'])}")

    learned_results = []
    for run_index, global_seed in enumerate((12, 22, 32)):
        random.seed(global_seed)
        learner = ql.FieldRescueLearner(
            epsilon=0.3,
            alpha=0.5,
            discount=true_mdp.discount,
            get_legal_actions=true_mdp.get_possible_actions,
        )
        for episode in range(120):
            run_learning_episode(learner, true_mdp, seed=3000 + run_index * 1000 + episode, max_steps=80)
        result = run_greedy_episode(learner, true_mdp, seed=7000 + run_index, max_steps=80)
        learned_results.append(result)

    good_learned = [
        result for result in learned_results
        if result["outcome"] == "B"
        and not path_uses_tile(true_mdp, result["path"], "w")
        and result["reward"] > stale_result["reward"] + 1.0
    ]
    learned_summaries = [
        {
            "outcome": result["outcome"],
            "reward": round(result["reward"], 3),
            "uses_water": path_uses_tile(true_mdp, result["path"], "w"),
            "actions": summarize_path_actions(result["actions"]),
        }
        for result in learned_results
    ]
    require(len(good_learned) >= 2, f"Q12: after learning from the true map, at least two of three greedy policies should avoid water and beat the stale route. Stale reward {stale_result['reward']:.3f}; learned runs {learned_summaries}.")

    summary = analysis.stale_map_summary()
    require(isinstance(summary, dict), "Q12: stale_map_summary should return a dictionary.")
    for key in ("stale_route", "learned_route", "better_policy", "why"):
        require(key in summary, f"Q12: stale_map_summary is missing key {key!r}.")
    q12_summary_values_are_distinct(summary)
    stale_text = str(summary.get("stale_route", "")).lower()
    learned_text = str(summary.get("learned_route", "")).lower()
    better_text = str(summary.get("better_policy", "")).lower()
    why_text = str(summary.get("why", "")).lower()
    require(any(term in stale_text for term in ("water", "flood", "avenue", "direct")), "Q12: stale_route should identify the flooded/direct avenue route.")
    require(any(term in learned_text for term in ("around", "ring", "clear", "avoid", "detour")), "Q12: learned_route should identify the longer route around the water.")
    require(
        re.search(r"\b(?:learned|learner|learning|experience|experienced|fieldrescuelearner|rl|td)\b", better_text)
        or re.search(r"\bmodel[- ]?free\b", better_text)
        or re.search(r"\btemporal[- ]difference\b", better_text)
        or re.search(r"\btrial and error\b", better_text)
        or re.search(r"\bsampl", better_text)
        or re.search(r"\bq[- ]?learn", better_text),
        "Q12: better_policy should identify the learned or experience-based policy.",
    )
    require(any(term in why_text for term in ("terrain", "water", "cost", "reward", "stale", "model", "experience")), "Q12: why should explain that the stored terrain model is wrong and experience sees the true cost.")


TESTS = {
    "q1": test_q1,
    "q2": test_q2,
    "q3": test_q3,
    "q4": test_q4,
    "q5": test_q5,
    "q6": test_q6,
    "q7": test_q7,
    "q8": test_q8,
    "q9": test_q9,
    "q10": test_q10,
    "q11": test_q11,
    "q12": test_q12,
}


def _syntax_error_reflection_hint(exc):
    if not isinstance(exc, SyntaxError) or not exc.filename or not exc.lineno:
        return None
    filename = Path(exc.filename).name
    for qid, location in REFLECTION_LOCATIONS.items():
        if Path(location).name != filename:
            continue
        try:
            _, _, start_idx, _, end_idx = _find_reflection_span(qid)
        except ReflectionError:
            continue
        if start_idx + 1 <= exc.lineno <= end_idx + 1:
            return (
                f"SyntaxError in {filename}, line {exc.lineno}: reflection text must start "
                f"with # on every line inside the {qid.upper()} self-reflection block."
            )
    return None


GRADING_NAMES = (
    "TOTAL_POINTS",
    "REFLECTION_POINTS",
    "REFLECTION_MIN_WORDS",
    "QUESTION_TOTALS",
    "QUESTION_POINTS",
    "REFLECTION_LOCATIONS",
    "CONCRETE_REFLECTION_TERMS",
    "GENAI_DISCLOSURE_PATTERNS",
    "VERIFICATION_PATTERNS",
    "REFLECTION_STOPWORDS",
    "PROJECT_ROOT",
    "TERMINAL_REWARDS",
    "TERMINAL_STATE",
    "re",
    "WordCounter",
    "SequenceMatcher",
    "Path",
    "util",
    "GridLocation",
    "RescueGridMDP",
    "StaleTerrainRescueGridMDP",
    "load_rescue_grid",
    "run_greedy_episode",
    "run_learning_episode",
    "OracleRescueValuePlanner",
    "OracleRoundRobinRescuePlanner",
    "OraclePrioritySweepRescuePlanner",
    "OraclePolicyIterationRescuePlanner",
    "OracleTabularRescueLearner",
    "make_mdp",
    "close_enough",
    "require",
    "format_points",
    "ReflectionError",
    "_clean_comment_line",
    "_read_project_text",
    "_reflection_message",
    "_find_reflection_span",
    "_extract_reflection_response",
    "has_genai_disclosure",
    "has_verification_evidence",
    "has_concrete_project_detail",
    "_normalize_reflection_words",
    "has_instruction_overlap_problem",
    "has_filler_problem",
    "has_repetition_problem",
    "has_duplicate_reflection",
    "compare_agent_values",
    "deterministic_step",
    "classify_discount_policy",
    "route_kind",
    "train_oracle_q",
    "path_uses_tile",
    "summarize_path_actions",
    "q12_summary_values_are_distinct",
    "check_reflection",
    "TESTS",
    "_syntax_error_reflection_hint",
)
ORACLE_CLASS_NAMES = {
    "OracleRescueValuePlanner",
    "OracleRoundRobinRescuePlanner",
    "OraclePrioritySweepRescuePlanner",
    "OraclePolicyIterationRescuePlanner",
    "OracleTabularRescueLearner",
    "RescueGridMDP",
    "StaleTerrainRescueGridMDP",
}


def _class_public_dict(cls):
    return {
        key: value
        for key, value in cls.__dict__.items()
        if not (key.startswith("__") and key.endswith("__"))
    }


def _snapshot_grading_state():
    snapshot = {}
    for name in GRADING_NAMES:
        value = globals()[name]
        if name in ORACLE_CLASS_NAMES:
            snapshot[name] = ("class", value, _class_public_dict(value))
        else:
            snapshot[name] = value.copy() if isinstance(value, (dict, list, set)) else value
    return snapshot


ORIGINAL_GRADING_STATE = _snapshot_grading_state()


def restore_grading_state(fail=False, snapshot=ORIGINAL_GRADING_STATE):
    changed = []
    for name, original in snapshot.items():
        current = globals().get(name)
        if isinstance(original, tuple) and original and original[0] == "class":
            _, original_cls, original_dict = original
            if current is not original_cls or _class_public_dict(original_cls) != original_dict:
                changed.append(name)
            globals()[name] = original_cls
            for key in list(_class_public_dict(original_cls)):
                if key not in original_dict:
                    delattr(original_cls, key)
            for key, value in original_dict.items():
                setattr(original_cls, key, value)
        elif isinstance(original, (dict, list, set)):
            if current != original:
                changed.append(name)
            globals()[name] = original.copy()
        else:
            if current is not original:
                changed.append(name)
            globals()[name] = original
    if changed and fail:
        names = ", ".join(sorted(changed))
        raise AssertionError(f"Submission attempted to modify autograder internals: {names}")


class TestTimeoutError(Exception):
    pass


def _timeout_handler(signum, frame):
    raise TestTimeoutError("test timed out")


def append_result(tests, output_lines, name, points, passed, message=""):
    if passed:
        tests.append({"name": name, "score": points, "max_score": points, "output": message or "passed"})
        line = f"[PASS] {name} ({format_points(points)}/{format_points(points)})"
        earned = points
    else:
        tests.append({"name": name, "score": 0, "max_score": points, "output": message})
        line = f"[FAIL] {name} (0/{format_points(points)}) {message}"
        earned = 0
    print(line)
    output_lines.append(line)
    return earned


def import_modules_once():
    restore = restore_grading_state
    if hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(30)
    try:
        return import_student_modules(), None
    except Exception as exc:
        restore(fail=False)
        hint = _syntax_error_reflection_hint(exc)
        return None, hint or f"{type(exc).__name__}: {exc}"
    finally:
        if hasattr(signal, "SIGALRM"):
            signal.alarm(0)


def run(selected=None):
    selected = selected or list(QUESTION_TOTALS)
    tests = []
    score = 0
    output_lines = []
    restore = restore_grading_state
    append = append_result
    mods = None
    import_error = None
    for question in selected:
        points = QUESTION_POINTS[question]
        if mods is None and import_error is None:
            mods, import_error = import_modules_once()
        if import_error is not None:
            restore(fail=False)
            score += append(tests, output_lines, question, points, False, import_error)
        else:
            try:
                if hasattr(signal, "SIGALRM"):
                    signal.signal(signal.SIGALRM, _timeout_handler)
                    signal.alarm(30)
                restore(fail=False)
                TESTS[question](mods)
                restore(fail=True)
                if hasattr(signal, "SIGALRM"):
                    signal.alarm(0)
                score += append(tests, output_lines, question, points, True)
            except Exception as exc:
                if hasattr(signal, "SIGALRM"):
                    signal.alarm(0)
                restore(fail=False)
                message = f"{type(exc).__name__}: {exc}"
                score += append(tests, output_lines, question, points, False, message)

        reflection_name = f"{question}.R Self-reflection for {question.upper()}"
        try:
            if hasattr(signal, "SIGALRM"):
                signal.signal(signal.SIGALRM, _timeout_handler)
                signal.alarm(30)
            restore(fail=False)
            reflection_message = check_reflection(question)
            restore(fail=True)
            if hasattr(signal, "SIGALRM"):
                signal.alarm(0)
            score += append(tests, output_lines, reflection_name, REFLECTION_POINTS, True, reflection_message)
        except Exception as exc:
            if hasattr(signal, "SIGALRM"):
                signal.alarm(0)
            restore(fail=False)
            message = f"{type(exc).__name__}: {exc}"
            score += append(tests, output_lines, reflection_name, REFLECTION_POINTS, False, message)
    return score, tests, "\n".join(output_lines)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("-q", "--question", choices=sorted(QUESTION_TOTALS), default=None)
    parser.add_argument("--gradescope", action="store_true")
    args = parser.parse_args(argv)
    selected = [args.question] if args.question else None
    try:
        score, tests, output = run(selected)
    except Exception:
        trace = traceback.format_exc()
        print(trace)
        score, tests, output = 0, [], trace
    max_score = sum(QUESTION_TOTALS[q] for q in (selected or QUESTION_TOTALS))
    result = {
        "score": score,
        "max_score": max_score,
        "output": output,
        "tests": tests,
    }
    results_dir = os.environ.get("RESULTS_DIR")
    out_path = os.path.join(results_dir, "results.json") if results_dir else "results.json"
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
