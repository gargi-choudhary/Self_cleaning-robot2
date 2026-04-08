from train import train
from visualize import visualize, plot_results


def main():
    print("=" * 50)
    print("    SELF-LEARNING CLEANING ROBOT")
    print("         Q-Learning Project")
    print("=" * 50)

    # Step 1 — Train
    print("\n[1] Training agent...\n")
    reward_history, steps_history, agent = train(episodes=10000)

    # Step 2 — Show stats
    first_avg = sum(reward_history[:100])  / 100
    last_avg  = sum(reward_history[-100:]) / 100

    print("\n--- LEARNING SUMMARY ---")
    print(f"First 100 episodes avg : {first_avg:.1f}")
    print(f"Last  100 episodes avg : {last_avg:.1f}")
    print(f"Total Improvement      : {last_avg - first_avg:.1f}")
    print(f"Q-table size           : {len(agent.q_table)}")

    # Step 3 — Plot graphs
    print("\n[2] Generating learning curves...")
    plot_results(reward_history, steps_history)

    # Step 4 — Run visual simulation
    print("\n[3] Running live simulation...")
    visualize(agent, delay=0.3)

    print("\n✅ Project complete!")


if __name__ == "__main__":
    main()