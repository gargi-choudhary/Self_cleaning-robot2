import numpy as np
import random

# Grid symbols
EMPTY    = 0
DIRT     = 1
OBSTACLE = 2
CHARGER  = 3

GRID_SIZE = 10

class CleaningEnv:

    def __init__(self):
        self.grid_size   = GRID_SIZE
        self.charger_pos = (9, 9)

        # 🔥 High dirt zones (more realistic environment)
        self.high_dirt_zones = [(2,2), (7,7), (5,3)]

        # Fixed obstacles
        self.obstacle_positions = set()
        temp_grid = np.zeros((self.grid_size, self.grid_size), dtype=int)
        temp_grid[9][9] = CHARGER

        while len(self.obstacle_positions) < 8:
            r, c = random.randint(0, 9), random.randint(0, 9)
            if temp_grid[r][c] == EMPTY:
                temp_grid[r][c] = OBSTACLE
                self.obstacle_positions.add((r, c))

        self.fixed_obstacles = set(self.obstacle_positions)
        self.reset()

    def reset(self):
        self.grid = np.zeros((self.grid_size, self.grid_size), dtype=int)

        # Charger
        self.grid[9][9] = CHARGER

        # Obstacles
        self.obstacle_positions = set(self.fixed_obstacles)
        for (r, c) in self.obstacle_positions:
            self.grid[r][c] = OBSTACLE

        # Dirt placement
        self.dirt_positions = set()
        while len(self.dirt_positions) < 8:
            r, c = random.randint(0, 9), random.randint(0, 9)
            if self.grid[r][c] == EMPTY:
                self.grid[r][c] = DIRT
                self.dirt_positions.add((r, c))

        # Robot spawn
        while True:
            r, c = random.randint(0, 9), random.randint(0, 9)
            if self.grid[r][c] == EMPTY:
                self.robot_pos = [r, c]
                break

        # 🔥 Battery system
        self.battery = 500
        self.max_battery = 500

        # 🔥 Tracking cleaning
        self.cleaned_count = 0

        self.total_dirt = len(self.dirt_positions)
        self._step_count = 0

        return self.get_state()

    def get_state(self):
        r, c = self.robot_pos

        # Dirt info
        dirt_here  = 1 if (r, c) in self.dirt_positions else 0
        dirt_up    = 1 if (r-1, c) in self.dirt_positions else 0
        dirt_down  = 1 if (r+1, c) in self.dirt_positions else 0
        dirt_left  = 1 if (r, c-1) in self.dirt_positions else 0
        dirt_right = 1 if (r, c+1) in self.dirt_positions else 0

        # Obstacles / walls
        obs_up    = 1 if (r-1 < 0 or self.grid[r-1][c] == OBSTACLE) else 0
        obs_down  = 1 if (r+1 > 9 or self.grid[r+1][c] == OBSTACLE) else 0
        obs_left  = 1 if (c-1 < 0 or self.grid[r][c-1] == OBSTACLE) else 0
        obs_right = 1 if (c+1 > 9 or self.grid[r][c+1] == OBSTACLE) else 0

        # 🔥 Discretized battery (important for RL)
        battery_level = self.battery // 10   # 0–5

        # 🔥 Direction to charger
        charger_r, charger_c = self.charger_pos
        charger_dr = int(np.sign(charger_r - r))  # -1,0,1
        charger_dc = int(np.sign(charger_c - c))

        # 🔥 Direction to closest dirt (The Compass)
        if len(self.dirt_positions) > 0:
            closest_dirt = min(self.dirt_positions, key=lambda d: abs(d[0]-r) + abs(d[1]-c))
            closest_dirt_dr = int(np.sign(closest_dirt[0] - r))
            closest_dirt_dc = int(np.sign(closest_dirt[1] - c))
        else:
            closest_dirt_dr = 0
            closest_dirt_dc = 0

        return (r, c,
                dirt_here,
                dirt_up, dirt_down, dirt_left, dirt_right,
                obs_up, obs_down, obs_left, obs_right,
                battery_level,
                charger_dr, charger_dc,
                closest_dirt_dr, closest_dirt_dc)

    def step(self, action):
        r, c = self.robot_pos
        reward = -1  # Step 4: -1 per step penalty
        self._step_count += 1

        # 🔥 Battery failure
        if self.battery <= 0:
            return self.get_state(), -20, True  # Step 9: Penalize battery depletion

        self.battery -= 1

        # Movement
        moves = {0: (-1,0), 1: (1,0), 2: (0,-1), 3: (0,1)}
        dr, dc = moves[action]
        new_r, new_c = r + dr, c + dc

        # Collision
        if (new_r < 0 or new_r > 9 or
            new_c < 0 or new_c > 9 or
            self.grid[new_r][new_c] == OBSTACLE):
            
            # Adv logic: "Bump and slide" simulating a real vacuum bumper. 
            # Prevents deterministic loops where it hits the same wall 20x.
            valid_moves = []
            for a_dir in moves.values():
                br, bc = r + a_dir[0], c + a_dir[1]
                if 0 <= br <= 9 and 0 <= bc <= 9 and self.grid[br][bc] != OBSTACLE:
                    valid_moves.append([br, bc])
            if valid_moves:
                self.robot_pos = random.choice(valid_moves)
            
            return self.get_state(), -10, False  # Step 4: -10 for hitting obstacle

        self.robot_pos = [new_r, new_c]

        # Charging station
        if (new_r, new_c) == self.charger_pos:
            # Step 9 strict limit: Only charge when battery is strictly < 50
            if self.battery < 50:
                reward += 100
                self.battery = self.max_battery

        # Clean dirt by moving
        if (new_r, new_c) in self.dirt_positions:
            self.dirt_positions.remove((new_r, new_c))
            self.grid[new_r][new_c] = EMPTY
            self.cleaned_count += 1
            reward += 100  # Step 4 Scale up: +100 for cleaning dirt

        # 🔥 Dynamic dirt regeneration
        done = False
        if len(self.dirt_positions) == 0:
            reward += 500  # Step 4 Scale up: +500 for completing cleaning a wave
            
            # Step 8 limit: First let robot clean initial dirt, THEN focus on regeneration
            # Trigger regenerating new dirt waves dynamically after clearing the board
            for _ in range(5):
                self._regenerate_dirt()

        return self.get_state(), reward, done

    def _regenerate_dirt(self):
        # Bias towards high dirt zones
        if random.random() < 0.7:
            r, c = random.choice(self.high_dirt_zones)
        else:
            r, c = random.randint(0, 9), random.randint(0, 9)

        if self.grid[r][c] == EMPTY:
            self.grid[r][c] = DIRT
            self.dirt_positions.add((r, c))
        if len(self.dirt_positions) >= 10:
            return
    def render(self):
        symbols = {EMPTY: '.', DIRT: '*', OBSTACLE: '#', CHARGER: 'C'}

        print("\n  " + " ".join(str(i) for i in range(self.grid_size)))
        for r in range(self.grid_size):
            row = str(r) + " "
            for c in range(self.grid_size):
                if [r, c] == self.robot_pos:
                    row += "R "
                else:
                    row += symbols[self.grid[r][c]] + " "
            print(row)

        print(f"\nBattery: {self.battery}")
        print(f"Dirt remaining: {len(self.dirt_positions)}")