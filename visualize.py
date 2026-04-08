import time
import matplotlib.pyplot as plt
from environment import CleaningEnv


def plot_results(reward_history, steps_history):
    
    # Smooth curves with moving average
    def moving_avg(data, window=100):
        return [sum(data[max(0, i-window):i+1]) /
                min(i+1, window) for i in range(len(data))]

    smoothed_rewards = moving_avg(reward_history)
    smoothed_steps   = moving_avg(steps_history)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Self-Learning Cleaning Robot — Q-Learning Results",
                 fontsize=14, fontweight='bold')

    # --- Plot 1: Reward vs Episodes ---
    ax1.plot(reward_history, alpha=0.2, color='blue', label='Raw Reward')
    ax1.plot(smoothed_rewards, color='blue', linewidth=2, label='Avg (100 ep)')
    ax1.axhline(y=0, color='red', linestyle='--', alpha=0.5, label='Zero line')
    ax1.set_title("Reward vs Episodes")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Total Reward")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # --- Plot 2: Steps vs Episodes ---
    ax2.plot(steps_history, alpha=0.2, color='green', label='Raw Steps')
    ax2.plot(smoothed_steps, color='green', linewidth=2, label='Avg (100 ep)')
    ax2.set_title("Steps vs Episodes")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Steps Taken")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("learning_curve.png", dpi=150)
    plt.show()
    print("\n✅ Graph saved as learning_curve.png")


def visualize(agent, delay=0.3, max_steps=250):

    env   = CleaningEnv()
    state = env.reset()

    # 5% exploration to instantly break out of any rare, uninitialized state loops during demo
    agent.epsilon = 0.05

    step_count   = 0
    total_reward = 0
    done         = False
    actions_map = {0:"UP", 1:"DOWN", 2:"LEFT", 3:"RIGHT"}

    print("\n" + "="*40)
    print("      CLEANING ROBOT SIMULATION")
    print("="*40)
    env.render()
    time.sleep(delay)

    while not done and step_count < max_steps:
        action                   = agent.choose_action(state)
        next_state, reward, done = env.step(action)

        total_reward += reward
        step_count   += 1

        print(f"\nStep   : {step_count}")
        print(f"Action : {actions_map[action]}")
        print(f"Reward : {reward}")
        print(f"Total  : {total_reward:.1f}")
        env.render()

        state = next_state
        time.sleep(delay)

    print("\n" + "="*40)
    print("         SIMULATION COMPLETE")
    print("="*40)
    print(f"Steps Taken    : {step_count}")
    print(f"Total Reward   : {total_reward:.1f}")
    print(f"Dirt Remaining : {len(env.dirt_positions)} (from current wave)")

    if env.cleaned_count >= 8:
        print(f"Status         : ✅ SUCCESS — Board cleared! Total cleaned: {env.cleaned_count}")
    else:
        print("Status         : ⚠️  INCOMPLETE")