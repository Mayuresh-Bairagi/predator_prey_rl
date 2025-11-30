"""
utils/visualize.py

Visualization utilities: plot training rewards and visualize single episode trajectories.
"""

import matplotlib.pyplot as plt
import numpy as np


def plot_rewards(rewards, save_path=None):
    plt.figure(figsize=(8, 4))
    plt.plot(rewards, linewidth=1)
    plt.xlabel('Episode')
    plt.ylabel('Sum predator reward')
    plt.title('Training rewards')
    plt.grid(True)
    if save_path:
        plt.savefig(save_path)
        print(f"Saved reward plot to {save_path}")
    plt.show()


def visualize_episode(env, agent, grid_size, n_predators, n_prey):
    obs = env.reset()
    frames = []
    for t in range(env.max_steps):
        actions = [0] * (n_predators + n_prey)
        for pi in range(n_predators):
            actions[pi] = agent.select_action(obs[pi], evaluate=True)
        for j in range(n_prey):
            prey_idx = n_predators + j
            # simple heuristic - use env positions for now
            # fallback to stay
            actions[prey_idx] = 0
        obs, rewards, dones, info = env.step(actions)
        frames.append(np.array(env.agent_positions))
        if any(dones):
            break

    plt.figure(figsize=(5, 5))
    for i in range(n_predators):
        traj = np.array([f[i] for f in frames])
        plt.plot(traj[:, 1], traj[:, 0], '-o', label=f'Predator{i}')
    for j in range(n_prey):
        idx = n_predators + j
        traj = np.array([f[idx] for f in frames])
        plt.plot(traj[:, 1], traj[:, 0], '-x', label=f'Prey{j}')
    plt.xlim(-0.5, grid_size - 0.5)
    plt.ylim(-0.5, grid_size - 0.5)
    plt.gca().invert_yaxis()
    plt.legend()
    plt.title('Trajectory trace (predators vs prey)')
    plt.show()
