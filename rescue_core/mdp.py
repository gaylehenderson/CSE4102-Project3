class MarkovDecisionProcess:
    def get_states(self):
        raise NotImplementedError

    def get_start_state(self):
        raise NotImplementedError

    def get_possible_actions(self, state):
        raise NotImplementedError

    def get_transition_states_and_probs(self, state, action):
        raise NotImplementedError

    def get_reward(self, state, action, next_state):
        raise NotImplementedError

    def is_terminal(self, state):
        raise NotImplementedError
