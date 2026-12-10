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
        return self.q_values[(state, action)]

    def compute_value_from_q_values(self, state):
        actions = self.get_legal_actions(state)
        
        if len(actions) == 0:
            return 0.0

        max_value = float('-inf')

        for action in actions:
            q_value = self.get_q_value(state, action)

            if q_value > max_value:
                max_value = q_value

        return max_value

    def compute_action_from_q_values(self, state):
        legal_actions = self.get_legal_actions(state)
        
        if len(legal_actions) == 0: #if there are no legal actions available
            return 0.0

        q_values = [self.get_q_value(state, a) for a in legal_actions] #get the q values for each legal action
        max_q = max(q_values)
        best_actions = [a for a, q in zip(legal_actions, q_values) if q == max_q] #get the actions with the best q values
        return random.choice(best_actions)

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
    # I did not use GenAI, artificial intelligence, a machine learning model, or a coding assistant for this question because it is not allowed. 
    # I checked my answer by running the autograder test and looking through question 6 of rescue_learning.py. 
    # I know this answer makes sense because the get_action method correctly delegates to compute_action_from_q_values, ensuring the agent selects the action with the highest Q-value.
    #
    # === END Q7 SELF-REFLECTION ===

    def get_action(self, state):
        legal_actions = self.get_legal_actions(state)
        if not legal_actions: #if there are no legal actions available
            return None

        if random.random() < self.epsilon: #if we choose a random action with probability epsilon
            return random.choice(legal_actions)
        return self.compute_action_from_q_values(state)
        

    def update(self, state, action, next_state, reward):
        #Best score available from the state
        future_value = self.compute_value_from_q_values(next_state)
        new_estimate = reward + self.discount * future_value

        # What we currently believe the move is worth
        old_estimate = self.get_q_value(state, action)

        #rearranged q learning equation
        self.q_values[(state, action)] = old_estimate + self.alpha * (new_estimate - old_estimate)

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
# I did not use any GenAI, artificial intelligence, machine learning, or coding assistant for this question.
# I checked my answer by running the autograder.py test and ensuring that all cases passed successfully.
# I also reviewed the code for q6 and q7 because the tests for q9 rely on correctness of these questions.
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
# I did not use any GenAI, artificial intelligence, machine learning, or coding assistant for this question.
# I checked my answer by running the autograder.py test and ensuring that all cases passed successfully.
# I also reviewed course notes about approximate Q-learning to ensure my implementation aligns with the expected approach.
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
        features = self.feat_extractor.get_features(state, action) #extracts features for the given state and action
        return sum(self.weights[feature] * value for feature, value in features.items())

    def update(self, state, action, next_state, reward):
        features = self.feat_extractor.get_features(state, action)
        difference = (reward + self.discount * self.compute_value_from_q_values(next_state)) \
                     - self.get_q_value(state, action) #computes the difference between the target and current q-value
        for feature, value in features.items():
            self.weights[feature] += self.alpha * difference * value
