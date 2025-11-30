"""
training/train_dqn.py

Main training script for Predator agents using DQN with shared weights.

Usage:
    python -m training.train_dqn

This script ties together:
- envs.predator_prey_env.PredatorPreyEnv
- agents.dqn_agent.DQNAgent
- agents.replay_buffer.ReplayBuffer
- agents.prey_policy.simple_flee_policy
- utils.visualize for plotting

"""

import os
import argparse
import numpy as np
import torch

from envs.predator_prey_env import PredatorPreyEnv
from agents.dqn_agent import DQNAgent
from agents.replay_buffer import ReplayBuffer
from agents.prey_policy import simple_flee_policy
from utils.visualize import plot_rewards, visualize_episode


def train(args):
    env = PredatorPreyEnv(grid_size=args.grid_size, n_predators=args.n_predators, n_prey=args.n_prey, max_steps=args.max_steps)
    obs = env.reset()
    obs_dim = obs.shape[1]

    agent = DQNAgent(obs_dim, action_dim=5, hidden_dim=args.hidden_dim, lr=args.lr, gamma=args.gamma)
    replay = ReplayBuffer(capacity=args.buffer_capacity)

    rewards_history = []

    for ep in range(1, args.episodes + 1):
        obs = env.reset()
        ep_reward = np.zeros(env.n_agents, dtype=np.float32)
        for t in range(args.max_steps):
            actions = [0] * env.n_agents
            # predators
            for pi in range(env.n_predators):
                actions[pi] = agent.select_action(obs[pi])
            # prey actions
            for j in range(env.n_prey):
                prey_idx = env.n_predators + j
                actions[prey_idx] = simple_flee_policy(obs, prey_idx, env.n_predators, env.grid_size)

            next_obs, rewards, dones, info = env.step(actions)

            # store predator transitions
            for pi in range(env.n_predators):
                replay.push(obs[pi], actions[pi], rewards[pi], next_obs[pi], dones[pi])

            obs = next_obs
            ep_reward += np.array(rewards)

            # learning
            if len(replay) >= args.batch_size:
                batch = replay.sample(args.batch_size)
                loss = agent.optimize(batch)

            if any(dones):
                break

        rewards_history.append(ep_reward[:env.n_predators].sum())

        if ep % args.target_update == 0:
            agent.update_target()

        if ep % 50 == 0:
            avg = np.mean(rewards_history[-50:])
            print(f"Episode {ep}\tAvg predator reward (last50): {avg:.3f}\tEPS steps: {agent.steps_done}")

        if ep % args.checkpoint == 0:
            os.makedirs(args.save_dir, exist_ok=True)
            agent.save(os.path.join(args.save_dir, f"dqn_ep{ep}.pth"))

        if ep % args.visualize_every == 0:
            visualize_episode(env, agent, env.grid_size, env.n_predators, env.n_prey)

    plot_rewards(rewards_history, os.path.join(args.save_dir, "rewards.png"))
    agent.save(os.path.join(args.save_dir, "dqn_final.pth"))
    print("Training complete")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--grid_size', type=int, default=8)
    parser.add_argument('--n_predators', type=int, default=2)
    parser.add_argument('--n_prey', type=int, default=1)
    parser.add_argument('--episodes', type=int, default=1000)
    parser.add_argument('--max_steps', type=int, default=80)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--buffer_capacity', type=int, default=50000)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--gamma', type=float, default=0.99)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--target_update', type=int, default=50)
    parser.add_argument('--checkpoint', type=int, default=200)
    parser.add_argument('--save_dir', type=str, default='./checkpoints')
    parser.add_argument('--visualize_every', type=int, default=200)
    args = parser.parse_args()
    train(args)
