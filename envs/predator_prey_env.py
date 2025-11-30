import random
import numpy as np
from typing import List, Tuple

import gym
from gym import spaces


class PredatorPreyEnv(gym.Env):
    """Grid world Predator-Prey environment.

    - Discrete grid of size (grid_size x grid_size)
    - Predators capture prey by entering the same cell
    - Observation: per-agent flattened positions normalized to [0,1]
    - Actions: 0=stay, 1=up, 2=down, 3=left, 4=right
    """

    metadata = {"render.modes": ["human"]}

    def __init__(
        self,
        grid_size: int = 10,
        n_predators: int = 2,
        n_prey: int = 1,
        max_steps: int = 100,
    ):
        super().__init__()
        assert n_predators >= 1 and n_prey >= 1

        self.grid_size = grid_size
        self.n_predators = n_predators
        self.n_prey = n_prey
        self.n_agents = n_predators + n_prey
        self.max_steps = max_steps

        # Action space for all agents (MultiDiscrete)
        self.action_space = spaces.MultiDiscrete([5] * self.n_agents)

        # Observation: for each agent we return flattened positions of all agents (x,y) normalized
        obs_len = 2 * self.n_agents
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(self.n_agents, obs_len), dtype=np.float32)

        self.agent_positions: List[Tuple[int, int]] = []
        self.step_count = 0
        self.done = False

        self.reset()

    def reset(self):
        # place each agent in a distinct random cell
        cells = list(range(self.grid_size * self.grid_size))
        random.shuffle(cells)
        placements = cells[: self.n_agents]
        self.agent_positions = []
        for c in placements:
            x = c // self.grid_size
            y = c % self.grid_size
            self.agent_positions.append((x, y))

        self.step_count = 0
        self.done = False
        return self._get_obs()

    def _get_obs(self) -> np.ndarray:
        # returns shape (n_agents, 2*n_agents) with normalized coordinates in [0,1]
        obs = np.zeros((self.n_agents, 2 * self.n_agents), dtype=np.float32)
        for i in range(self.n_agents):
            flat = []
            for j in range(self.n_agents):
                x, y = self.agent_positions[j]
                flat.extend([x / (self.grid_size - 1), y / (self.grid_size - 1)])
            obs[i] = np.array(flat, dtype=np.float32)
        return obs

    def step(self, actions: List[int]):
        """Apply actions for all agents and return obs, rewards, dones, info.

        actions must be an iterable of length n_agents containing integers in [0..4]
        """
        assert len(actions) == self.n_agents, "Length of actions must equal number of agents"

        # Move agents according to actions
        new_positions: List[Tuple[int, int]] = []
        for i, a in enumerate(actions):
            x, y = self.agent_positions[i]
            dx, dy = 0, 0
            if a == 1:  # up
                dx = -1
            elif a == 2:  # down
                dx = 1
            elif a == 3:  # left
                dy = -1
            elif a == 4:  # right
                dy = 1
            nx = int(np.clip(x + dx, 0, self.grid_size - 1))
            ny = int(np.clip(y + dy, 0, self.grid_size - 1))
            new_positions.append((nx, ny))

        self.agent_positions = new_positions

        # Compute rewards
        rewards = [0.0 for _ in range(self.n_agents)]

        # Detect captures (predator landing on prey)
        prey_captured = [False] * self.n_prey
        for pi in range(self.n_predators):
            ppos = self.agent_positions[pi]
            for j in range(self.n_prey):
                prey_idx = self.n_predators + j
                if not prey_captured[j] and self.agent_positions[prey_idx] == ppos:
                    prey_captured[j] = True
                    rewards[pi] += 10.0
                    rewards[prey_idx] -= 10.0

        # Step penalties / survival bonuses
        for pi in range(self.n_predators):
            rewards[pi] -= 0.01
        for j in range(self.n_prey):
            prey_idx = self.n_predators + j
            if not prey_captured[j]:
                rewards[prey_idx] += 0.05

        self.step_count += 1
        if any(prey_captured) or self.step_count >= self.max_steps:
            self.done = True

        obs = self._get_obs()
        dones = [self.done for _ in range(self.n_agents)]
        info = {"prey_captured": prey_captured}
        return obs, rewards, dones, info

    def render(self, mode: str = "human"):
        # Simple ASCII render
        grid = [["." for _ in range(self.grid_size)] for _ in range(self.grid_size)]
        for i in range(self.n_predators):
            x, y = self.agent_positions[i]
            grid[x][y] = "P"
        for j in range(self.n_prey):
            x, y = self.agent_positions[self.n_predators + j]
            # If captured, symbol may be overwritten; that's OK
            grid[x][y] = "r"
        print("\n".join(" ".join(row) for row in grid))

    def seed(self, seed: int = None):
        random.seed(seed)
        np.random.seed(seed)

