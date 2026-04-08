import numpy as np
import random

class QLearningAgent:

    def __init__(self):
        self.alpha         = 0.3
        self.gamma         = 0.99
        self.epsilon       = 1.0
        self.epsilon_min   = 0.01
        self.epsilon_decay = 0.999

        # Actions: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT
        self.actions = [0, 1, 2, 3]
        self.q_table = {}

    def get_q_values(self, state):
        state = tuple(state)
        if state not in self.q_table:
            self.q_table[state] = np.zeros(len(self.actions))
        return self.q_table[state]

    def choose_action(self, state):
        state = tuple(state)

        # ✅ FIX: Emergency override — if battery critical, head to charger (9,9)
        # state format: (r, c, dirt_here, ..., battery_level, charger_dr, charger_dc)
        battery_level = state[11]   # 0=critical, 1=low, 2=ok, 3=good, 4=full
        charger_dr    = state[12]   # direction row to charger
        charger_dc    = state[13]   # direction col to charger

         

        # Normal epsilon-greedy
        if random.random() < self.epsilon:
            return random.choice(self.actions)

        q_values = self.get_q_values(state)
        max_q    = np.max(q_values)
        best     = [i for i, q in enumerate(q_values) if q == max_q]
        return random.choice(best)

    def learn(self, state, action, reward, next_state, done):
        current_q  = self.get_q_values(state)[action]
        next_max_q = 0 if done else np.max(self.get_q_values(next_state))

        target = reward + self.gamma * next_max_q
        new_q  = current_q + self.alpha * (target - current_q)

        self.q_table[tuple(state)][action] = new_q

    def decay_epsilon(self):
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def get_stats(self):
        return {
            "q_table_size": len(self.q_table),
            "epsilon"     : round(self.epsilon, 4)
        }