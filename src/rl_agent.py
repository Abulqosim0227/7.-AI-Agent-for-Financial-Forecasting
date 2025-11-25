import numpy as np
import pickle
from pathlib import Path

class QLearningAgent:
    def __init__(self, state_size, action_size, learning_rate=0.001, discount_factor=0.95,
                 epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01):
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

        self.q_table = {}

        self.training_history = {
            'episodes': [],
            'rewards': [],
            'epsilons': [],
            'portfolio_values': []
        }

    def _discretize_state(self, state, bins=10):
        state_discrete = []
        for val in state:
            if np.isnan(val) or np.isinf(val):
                val = 0

            bin_index = min(int(val * bins), bins - 1)
            state_discrete.append(bin_index)

        return tuple(state_discrete)

    def get_action(self, state, training=True):
        state_key = self._discretize_state(state)

        if training and np.random.rand() <= self.epsilon:
            return np.random.randint(self.action_size)

        if state_key not in self.q_table:
            return np.random.randint(self.action_size)

        return np.argmax(self.q_table[state_key])

    def update(self, state, action, reward, next_state, done):
        state_key = self._discretize_state(state)
        next_state_key = self._discretize_state(next_state)

        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(self.action_size)

        if next_state_key not in self.q_table:
            self.q_table[next_state_key] = np.zeros(self.action_size)

        current_q = self.q_table[state_key][action]

        if done:
            target_q = reward
        else:
            target_q = reward + self.discount_factor * np.max(self.q_table[next_state_key])

        self.q_table[state_key][action] += self.learning_rate * (target_q - current_q)

        if done and self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def train(self, env, episodes=100):
        for episode in range(episodes):
            state = env.reset()
            total_reward = 0
            done = False

            while not done:
                action = self.get_action(state, training=True)
                next_state, reward, done, info = env.step(action)

                self.update(state, action, reward, next_state, done)

                state = next_state
                total_reward += reward

            portfolio_value = env.get_portfolio_value()

            self.training_history['episodes'].append(episode)
            self.training_history['rewards'].append(total_reward)
            self.training_history['epsilons'].append(self.epsilon)
            self.training_history['portfolio_values'].append(portfolio_value)

            if (episode + 1) % 10 == 0:
                print(f"Episode {episode + 1}/{episodes}, "
                      f"Reward: {total_reward:.4f}, "
                      f"Portfolio: ${portfolio_value:.2f}, "
                      f"Epsilon: {self.epsilon:.4f}")

        return self.training_history

    def save(self, filepath):
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        with open(filepath, 'wb') as f:
            pickle.dump({
                'q_table': self.q_table,
                'epsilon': self.epsilon,
                'training_history': self.training_history
            }, f)

        print(f"Agent saved to {filepath}")

    def load(self, filepath):
        with open(filepath, 'rb') as f:
            data = pickle.load(f)

        self.q_table = data['q_table']
        self.epsilon = data.get('epsilon', self.epsilon_min)
        self.training_history = data.get('training_history', self.training_history)

        print(f"Agent loaded from {filepath}")
