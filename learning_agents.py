class ValueEstimationAgent:
    def get_value(self, state):
        raise NotImplementedError

    def get_q_value(self, state, action):
        raise NotImplementedError

    def get_policy(self, state):
        raise NotImplementedError

    def get_action(self, state):
        raise NotImplementedError


class ReinforcementAgent:
    def __init__(self, epsilon=0.05, alpha=0.2, discount=0.8, get_legal_actions=None, num_training=0):
        self.epsilon = float(epsilon)
        self.alpha = float(alpha)
        self.discount = float(discount)
        self.num_training = int(num_training)
        self.episodes_so_far = 0
        self._get_legal_actions = get_legal_actions or (lambda state: [])

    def get_legal_actions(self, state):
        return self._get_legal_actions(state)

    def observe_transition(self, state, action, next_state, reward):
        self.update(state, action, next_state, reward)

    def update(self, state, action, next_state, reward):
        raise NotImplementedError
