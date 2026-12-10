from __future__ import annotations

import util
from learning_agents import ValueEstimationAgent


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
# I did not use GenAI, artificial intelligence, a machine learning model, or a coding assistant for this question because it is not allowed. I checked my answer by running the autograder test and looking through mission_planning.py to ensure that my answer made sense.
# === END Q1 SELF-REFLECTION ===

class RescueValuePlanner(ValueEstimationAgent):
    def __init__(self, mdp, discount=0.9, iterations=100):
        self.mdp = mdp
        self.discount = discount
        self.iterations = iterations
        self.values = util.Counter()
        self.run_value_iteration()

    def run_value_iteration(self):
        for i in range(self.iterations):
            next_values = util.Counter()
            for state in self.mdp.get_states(): #go through every state
                actions = self.mdp.get_possible_actions(state)
                if actions: #go through every possible action
                    next_values[state] = max(
                        self.compute_q_value_from_values(state, a) for a in actions) #find the maximum q value for the current state
            self.values = next_values #update with new computed values


    def compute_q_value_from_values(self, state, action):
        q_val = 0 #initialize q value 
        for next_state, prob in self.mdp.get_transition_states_and_probs(state, action): #for every new state the robot is in
            q_val += prob * (self.mdp.get_reward(state, action, next_state) + self.discount * self.values[next_state]) #compute the q value using bellman equation
        return q_val

    def compute_action_from_values(self, state):
        actions = self.mdp.get_possible_actions(state) #get all possible actions for the current state
        if not actions: #if there are no possible actions for this state
            return None 
        return max(actions, key=lambda a: self.compute_q_value_from_values(state, a)) #return the action with the max q value for the current state


    def get_value(self, state):
        return self.values[state]

    def get_policy(self, state):
        return self.compute_action_from_values(state)

    def get_action(self, state):
        return self.compute_action_from_values(state)

    def get_q_value(self, state, action):
        return self.compute_q_value_from_values(state, action)


# === Q4 SELF-REFLECTION (0.5 point) ===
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
# === END Q4 SELF-REFLECTION ===

class RoundRobinRescuePlanner(RescueValuePlanner):
    def run_value_iteration(self):
        states = list(self.mdp.get_states())
        for i in range(self.iterations):
            state = states[i % len(states)]          
            actions = self.mdp.get_possible_actions(state)
            if not actions:                          
                continue
            self.values[state] = max(self.compute_q_value_from_values(state, a) for a in actions) #from question 1 to find the max of the action states


# === Q5 SELF-REFLECTION (0.5 point) ===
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
# === END Q5 SELF-REFLECTION ===

class PrioritySweepRescuePlanner(RoundRobinRescuePlanner):
    def __init__(self, mdp, discount=0.9, iterations=100, theta=1e-5):
        self.theta = theta
        super().__init__(mdp, discount, iterations)

    def run_value_iteration(self):
        states = list(self.mdp.get_states())
        
        predecessors = {}

        for s in states:
            predecessors[s] = set()
        
        #identify predecessors    
        for s in states:  
            for a in self.mdp.get_possible_actions(s): 
                for next_state, prob in self.mdp.get_transition_states_and_probs(s, a):
                    if prob > 0:
                        predecessors[next_state].add(s)
        
        
        queue = util.PriorityQueue()
        for s in states:
            if self.mdp.get_possible_actions(s):
                max_value = float('-inf')

                for a in self.mdp.get_possible_actions(s):
                    q_value = self.compute_q_value_from_values(s, a)

                    if q_value > max_value:
                        max_value = q_value
                    
                diff = abs(self.values[s] - max_value)
                queue.push(s, -diff) #max value goes to the top because we're taking the negative of it
        
        for interation in range(self.iterations): 
            if queue.is_empty():
                break
            s = queue.pop()
            if self.mdp.get_possible_actions(s):  #no end state!
                max_value = float('-inf')

                for a in self.mdp.get_possible_actions(s):
                    q_value = self.compute_q_value_from_values(s, a)

                    if q_value > max_value:
                        max_value = q_value
                self.values[s] = max_value  #fix its score using the best move
            for p in predecessors[s]:  #update out of date scores
                max_value = float('-inf')
                
                for a in self.mdp.get_possible_actions(p):
                    q_value = self.compute_q_value_from_values(p, a)

                    if q_value > max_value:
                        max_value = q_value
                diff = abs(self.values[p] - max_value) 
                if diff > self.theta:  
                    queue.update(p, -diff)


# === Q11 SELF-REFLECTION (0.5 point) ===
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
# === END Q11 SELF-REFLECTION ===

class PolicyIterationRescuePlanner(RescueValuePlanner):
    def __init__(self, mdp, discount=0.9, iterations=100, eval_iterations=100, theta=1e-6):
        self.eval_iterations = eval_iterations
        self.theta = theta
        self.policy = {}
        super().__init__(mdp, discount, iterations)

    def run_value_iteration(self):
        self.run_policy_iteration()

    def run_policy_iteration(self):
        "*** YOUR CODE HERE ***"
        raise NotImplementedError

    def get_policy(self, state):
        return self.policy.get(state)

    def get_action(self, state):
        return self.get_policy(state)
