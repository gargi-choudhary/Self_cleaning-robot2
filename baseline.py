import random
import matplotlib.pyplot as plt
from environment import CleaningEnv
from agent import QLearningAgent
from train import train


# ─────────────────────────────────────────────
#  Random Agent (Baseline)
# ─────────────────────────────────────────────
class RandomAgent:
    """Moves randomly — no learning at all."""

    def __init__(self):
        self.actions = [0, 1, 2, 3]

    def choose_action(self, state):
        return random.choice(self.actions)


# ─────────────────────────────────────────────
#  Evaluation Helper
# ─────────────────────────────────────────────
def evaluate(agent, episodes=200, max_steps=300):
    """
    Run `agent` for `episodes` test episodes.
    Returns lists of total_reward and dirt_cleaned per episode.
    """
    env = CleaningEnv()

    rewards_list = []
    dirt_list    = []

    for _ in range(episodes):
        env.reset()
        state        = env.get_state()
        total_reward = 0
        steps        = 0
        done         = False

        while not done and steps < max_steps:
            action                   = agent.choose_action(state)
            next_state, reward, done = env.step(action)
            total_reward += reward
            steps        += 1
            state         = next_state

        rewards_list.append(total_reward)
        dirt_cleaned = env.cleaned_count
        dirt_list.append(dirt_cleaned)

    return rewards_list, dirt_list


# ─────────────────────────────────────────────
#  Main Comparison
# ─────────────────────────────────────────────
def compare():
    print("=" * 55)
    print("     STEP 7 — BASELINE COMPARISON")
    print("=" * 55)

    # --- Train Q-Learning agent ---
    print("\n[1] Training Q-Learning agent (10000 episodes)...")
    _, _, q_agent = train(episodes=10000)
    q_agent.epsilon = 0.05   # 5% exploration to break rare loops

    # --- Random agent (no training needed) ---
    rand_agent = RandomAgent()

    # --- Evaluate both ---
    EVAL_EPISODES = 200
    print(f"\n[2] Evaluating both agents over {EVAL_EPISODES} episodes...")

    q_rewards,    q_dirt    = evaluate(q_agent,    episodes=EVAL_EPISODES)
    rand_rewards, rand_dirt = evaluate(rand_agent, episodes=EVAL_EPISODES)

    # --- Stats ---
    def stats(name, rewards, dirt):
        avg_r = sum(rewards) / len(rewards)
        avg_d = sum(dirt)    / len(dirt)
        win   = sum(1 for d in dirt if d >= 8)  # Changed metric to measuring full sweeps
        print(f"\n  {name}")
        print(f"    Avg Reward      : {avg_r:7.1f}")
        print(f"    Avg Dirt Cleaned: {avg_d:7.2f} (includes regens)")
        print(f"    Episodes Fully Cleaned: {win:3d} / {len(rewards)}")

    print("\n--- RESULTS ---")
    stats("Q-Learning Agent", q_rewards, q_dirt)
    stats("Random Agent     ", rand_rewards, rand_dirt)

    improvement = (sum(q_rewards) - sum(rand_rewards)) / len(q_rewards)
    print(f"\n  Q-Learning beats Random by: {improvement:+.1f} avg reward per episode")

    # --- Plot ---
    print("\n[3] Plotting comparison graph...")
    _plot_comparison(q_rewards, rand_rewards, q_dirt, rand_dirt)


def _plot_comparison(q_rewards, rand_rewards, q_dirt, rand_dirt):
    episodes = list(range(1, len(q_rewards) + 1))

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Step 7 — Q-Learning vs Random Agent",
                 fontsize=14, fontweight='bold')

    # ── Plot 1: Reward per episode ──
    ax = axes[0]
    ax.plot(episodes, rand_rewards, alpha=0.4, color='red',  label='Random')
    ax.plot(episodes, q_rewards,    alpha=0.4, color='blue', label='Q-Learning')
    ax.axhline(y=sum(rand_rewards)/len(rand_rewards),
               color='red',  linestyle='--', linewidth=1.5,
               label=f'Random avg ({sum(rand_rewards)/len(rand_rewards):.0f})')
    ax.axhline(y=sum(q_rewards)/len(q_rewards),
               color='blue', linestyle='--', linewidth=1.5,
               label=f'Q-Agent avg ({sum(q_rewards)/len(q_rewards):.0f})')
    ax.set_title("Reward per Episode")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # ── Plot 2: Dirt cleaned per episode ──
    ax = axes[1]
    ax.plot(episodes, rand_dirt, alpha=0.4, color='red',  label='Random')
    ax.plot(episodes, q_dirt,    alpha=0.4, color='blue', label='Q-Learning')
    ax.axhline(y=sum(rand_dirt)/len(rand_dirt),
               color='red',  linestyle='--', linewidth=1.5)
    ax.axhline(y=sum(q_dirt)/len(q_dirt),
               color='blue', linestyle='--', linewidth=1.5)
    ax.set_title("Dirt Cleaned per Episode")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Dirt Cells Cleaned (out of 8)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # ── Plot 3: Bar chart summary ──
    ax = axes[2]
    labels   = ['Avg Reward', 'Avg Dirt Cleaned']
    q_vals   = [sum(q_rewards)/len(q_rewards),    sum(q_dirt)/len(q_dirt)]
    rand_vals= [sum(rand_rewards)/len(rand_rewards), sum(rand_dirt)/len(rand_dirt)]

    x     = [0, 1]
    width = 0.35
    bars1 = ax.bar([i - width/2 for i in x], rand_vals, width,
                   label='Random', color='red',  alpha=0.7)
    bars2 = ax.bar([i + width/2 for i in x], q_vals,    width,
                   label='Q-Learning', color='blue', alpha=0.7)

    ax.set_title("Summary Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # Value labels on bars
    for bar in bars1 + bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.5,
                f'{h:.1f}', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.savefig("baseline_comparison.png", dpi=150)
    plt.show()
    print("\n✅ Graph saved as baseline_comparison.png")


if __name__ == "__main__":
    compare()