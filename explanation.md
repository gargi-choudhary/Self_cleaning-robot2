# Self-Learning Cleaning Robot: Project Guide & Explanations

Here are the detailed explanations and pitch points for your hackathon submission, tailored to the project requirements.

## 🧠 Step 2: State Representation Design Justification
In our reinforcement learning model, we designed a highly compact and rigorously optimized state. The state passed to the Q-table is a tuple: `(dirt_local_sensors (x5), obstacle_sensors (x4), compressed_battery_tier, charger_direction, closest_dirt_direction)`.

**Why this design is chosen:**
1. **Absolute Coordinate Removal:** We completely removed the absolute grid position `(r, c)` from the state. By forcing the robot to rely entirely on relative directional vectors (its compasses for dirt and the charger), the AI learns a universal set of rules that apply anywhere on the board!
2. **Generalization:** Local sensors allow the Q-learning model to generalize its behavior. If it learns the rule "move towards dirt if it is on my right," the agent applies that knowledge flawlessly everywhere without having to individually learn it for all 100 `(x, y)` coordinate permutations.
3. **Severe Discretization:** A battery varying from 0-500 causes massive state explosion (the "Curse of Dimensionality"). We compressed the battery into just 4 critical tiers (Empty, Low, Medium, High) so Q-learning can chunk the urgency of "low battery" without generating sparse, untrained Q-table zones.

## 🎯 Step 4: Reward Shaping Explanation
Reward shaping is the assignment of positive or negative integers pointing the RL agent in the right direction mathematically.
* **+100 for cleaning dirt:** Provides a massive, continuous positive signal, encouraging the robot to actively find the next closest dirt. 
* **-1 per step:** This is a crucial penalty. It teaches the agent to minimize the *time and energy* spent moving. Without this, taking an infinite loop of safe steps would be completely unpunished.
* **-10 for hitting an obstacle:** Ensures the robot learns to recognize and fear obstacles, prioritizing safety.
* **+500 for completing cleaning a wave:** A gigantic, sparse reward focusing the agent entirely on finishing the current cleaning job before regeneration triggers.
* **-20 for battery death / +100 for recharge:** Adds a survival-mode dependency to standard reward shaping. 

## 📁 Step 12: Code Module Explanations
1. **`environment.py`**: The core simulation layer. Handles the grid logic, robotic movement, collision checking, dynamic dirt regeneration, battery drain, and step-by-step reward calculations.
2. **`agent.py`**: Contains your `QLearningAgent`. It manages the actual AI logic: The Q-Table, Epsilon-Greedy Exploration/Exploitation strategy, and the mathematical Bellman equation that updates state-action values.
3. **`train.py`**: Facilitates the learning loop. Runs the environment across multiple episodes (e.g. 5000), interacting with the agent continuously while decaying the epsilon hyperparameter.
4. **`baseline.py`**: Implements a simple Random Agent and plots testing metrics against your RL model. Crucial for demonstrating the actual mathematical improvement of AI over a "dumb" baseline sweep.
5. **`visualize.py`**: Reads your training logs and plots Matplotlib graphs (`learning_curve.png`). Also contains the function to run the "slowed down" live terminal view of the trained agent in action.
6. **`main.py`**: Your orchestrator script. It starts the training, logs the final Q-table sizes, kicks off the Matplotlib rendering, and initiates the live environment simulation simulation.

---

## 🏆 Suggestions to Improve Project for Hackathon Judging

1. **Dynamic Moving Obstacles:** Right now, obstacles are fixed. A massive "Wow" factor would be making an obstacle move randomly (acting like a pet or a human), forcing the robot's sensor-states to adapt continuously.
2. **UI Pygame implementation:** While terminal outputs are impressive logically, Judges love graphical visualizers. Wrapping the grid update logic in a simple Pygame 2D renderer would get you far higher presentation points.
3. **Heatmap Generation:** Generate a color-coded seaborn heatmap of the 10x10 grid using the Q-Table's best values to visually show the exact internal 'paths' the robot evaluates.
4. **Deep Q-Learning Context:** A common judge question is "How does this scale to a 1000x1000 warehouse grid?". The correct answer is proposing the upgrade from a Q-Table to a DQN (Deep Q Network—using PyTorch) to estimate values across continuous, massive state spaces.

## 🎤 Key Points to Say During Your Presentation
* *"Our robot completely avoids generic A-star pathfinding. It develops its own dynamic cleaning approach purely through trial, error, and reinforcement."*
* *"To prevent the 'Curse of Dimensionality' inherent to Grid-Worlds, we engineered a compact, generalized sensor-based state space rather than passing the full grid map."*
* *"By integrating dynamic environment capabilities—like our randomly regenerating dirt in high-traffic zones—our AI proved capable of optimizing paths over heavily used map sections dynamically."*
* *"As our Baseline Simulation proves, our Q-Learning Agent is immensely efficient. It clears the board taking significantly fewer computational steps and battery drains than standard random-sweep models."*
