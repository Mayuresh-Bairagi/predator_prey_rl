"""
agents/prey_policy.py

Heuristic prey policy used as a baseline opponent for training predator agents.
"""

import numpy as np


def simple_flee_policy(observation: np.ndarray, prey_index: int, n_predators: int, grid_size: int) -> int:
    """Return action for prey that tries to increase Manhattan distance from nearest predator.

    observation: (n_agents, 2*n_agents) normalized positions
    prey_index: index of this prey in agent ordering
    n_predators: number of predator agents
    grid_size: grid size (int)
    """
    # Convert normalized positions back to grid coordinates
    myx = int(observation[prey_index][0] * (grid_size - 1))
    myy = int(observation[prey_index][1] * (grid_size - 1))

    # find nearest predator
    min_dist = float('inf')
    nearest = None
    for i in range(n_predators):
        px = int(observation[i][0] * (grid_size - 1))
        py = int(observation[i][1] * (grid_size - 1))
        dist = abs(px - myx) + abs(py - myy)
        if dist < min_dist:
            min_dist = dist
            nearest = (px, py)

    if nearest is None:
        return 0

    dx = myx - nearest[0]
    dy = myy - nearest[1]

    # choose move to increase manhattan distance
    if abs(dx) > abs(dy):
        if dx > 0:
            return 2  # move down (increase x)
        elif dx < 0:
            return 1  # move up
    else:
        if dy > 0:
            return 4  # move right
        elif dy < 0:
            return 3  # move left
    return 0
