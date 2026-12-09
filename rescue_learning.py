from __future__ import annotations

import random

import util
from feature_extractors import IdentityExtractor, SimpleExtractor
from learning_agents import ReinforcementAgent


# === Q6 SELF-REFLECTION (0.5 point) ===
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
#
# === END Q6 SELF-REFLECTION ===

class TabularRescueLearner(ReinforcementAgent):
    def __init__(self, **args):
        super().__init__(**args)
        self.q_values = util.Counter()

    def get_q_value(self, state, action):
        "*** YOUR CODE HERE ***"
        raise NotImplementedError

    def compute_value_from_q_values(self, state):
        "*** YOUR CODE HERE ***"
        raise NotImplementedError

    def compute_action_from_q_values(self, state):
        "*** YOUR CODE HERE ***"
        raise NotImplementedError

    # === Q7 SELF-REFLECTION (0.5 point) ===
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
    #
    # === END Q7 SELF-REFLECTION ===

    def get_action(self, state):
        "*** YOUR CODE HERE ***"
        raise NotImplementedError

    def update(self, state, action, next_state, reward):
        "*** YOUR CODE HERE ***"
        raise NotImplementedError

    def get_policy(self, state):
        return self.compute_action_from_q_values(state)

    def get_value(self, state):
        return self.compute_value_from_q_values(state)


# === Q9 SELF-REFLECTION (0.5 point) ===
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
#
# === END Q9 SELF-REFLECTION ===

class FieldRescueLearner(TabularRescueLearner):
    def __init__(self, epsilon=0.3, alpha=0.5, discount=0.9, **args):
        super().__init__(epsilon=epsilon, alpha=alpha, discount=discount, **args)


# === Q10 SELF-REFLECTION (0.5 point) ===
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
#
# === END Q10 SELF-REFLECTION ===

class FeatureRescueLearner(TabularRescueLearner):
    def __init__(self, extractor="SimpleExtractor", mdp=None, **args):
        super().__init__(**args)
        if extractor == "IdentityExtractor":
            self.feat_extractor = IdentityExtractor(mdp)
        elif extractor == "SimpleExtractor":
            self.feat_extractor = SimpleExtractor(mdp)
        else:
            self.feat_extractor = extractor
        self.weights = util.Counter()

    def get_weights(self):
        return self.weights

    def get_q_value(self, state, action):
        "*** YOUR CODE HERE ***"
        raise NotImplementedError

    def update(self, state, action, next_state, reward):
        "*** YOUR CODE HERE ***"
        raise NotImplementedError
