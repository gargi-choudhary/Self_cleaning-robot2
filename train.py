from environment import CleaningEnv
from agent import QLearningAgent

def train(episodes=10000):
    env   = CleaningEnv()
    agent = QLearningAgent()

    reward_history = []
    steps_history  = []

    print("=== TRAINING STARTED ===\n")

    for episode in range(1, episodes + 1):
        env.reset()
        state        = env.get_state()
        total_reward = 0
        steps        = 0
        max_steps    = 300
        done         = False

        while not done:
            action                   = agent.choose_action(state)
            next_state, reward, done = env.step(action)

            agent.learn(state, action, reward, next_state, done)

            state        = next_state
            total_reward += reward
            steps        += 1

            if steps >= max_steps:
                break

        # ✅ Proper epsilon control
        if episode < 8000:
            agent.decay_epsilon()
        else:
            agent.epsilon = 0.05

        reward_history.append(total_reward)
        steps_history.append(steps)

        # Logging
        if episode % 500 == 0:
            avg_reward = sum(reward_history[-100:]) / 100
            avg_steps  = sum(steps_history[-100:])  / 100
            stats      = agent.get_stats()

            print(f"Episode {episode:4d} | "
                  f"Avg Reward: {avg_reward:7.1f} | "
                  f"Avg Steps: {avg_steps:6.1f} | "
                  f"Epsilon: {stats['epsilon']:5.3f} | "
                  f"Q-table: {stats['q_table_size']}")

    print("\n=== TRAINING COMPLETE ===")
    return reward_history, steps_history, agent