"""
agents/dqn_agent.py

DQN agent with shared-network support for predator agents.
Provides:
- QNetwork (torch.nn.Module)
- DQNAgent class: select_action (epsilon-greedy), optimize(), save()/load()

Designed to work with per-agent observations (agent-centric flattened vectors).
"""

from typing import Tuple
import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class QNetwork(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128, output_dim: int = 5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DQNAgent:
    def __init__(
        self,
        obs_dim: int,
        action_dim: int = 5,
        hidden_dim: int = 128,
        lr: float = 1e-3,
        gamma: float = 0.99,
        device: str = None,
    ):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.policy_net = QNetwork(obs_dim, hidden_dim, action_dim).to(self.device)
        self.target_net = QNetwork(obs_dim, hidden_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()

        # Epsilon schedule params
        self.eps_start = 1.0
        self.eps_final = 0.05
        self.eps_decay = 50000
        self.steps_done = 0

    def select_action(self, state: np.ndarray, evaluate: bool = False) -> int:
        """Epsilon-greedy action selection for a single agent state (numpy array)."""
        state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        if evaluate:
            with torch.no_grad():
                q = self.policy_net(state_tensor)
                return int(q.argmax().item())

        eps_threshold = self.eps_final + (self.eps_start - self.eps_final) * math.exp(-1.0 * self.steps_done / self.eps_decay)
        self.steps_done += 1
        if random.random() < eps_threshold:
            return random.randrange(self.action_dim)
        else:
            with torch.no_grad():
                q = self.policy_net(state_tensor)
                return int(q.argmax().item())

    def optimize(self, batch, device: str = None):
        """Optimize policy net using a batch from replay buffer.

        batch: tuple of (states, actions, rewards, next_states, dones) where each is a numpy array
        states: (B, obs_dim)
        actions: (B,)
        rewards: (B,)
        next_states: (B, obs_dim)
        dones: (B,) booleans
        """
        device = device or self.device
        states, actions, rewards, next_states, dones = batch

        states = torch.tensor(np.array(states), dtype=torch.float32, device=device)
        actions = torch.tensor(actions, dtype=torch.int64, device=device).unsqueeze(1)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=device).unsqueeze(1)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float32, device=device)
        dones = torch.tensor(dones, dtype=torch.float32, device=device).unsqueeze(1)

        q_values = self.policy_net(states).gather(1, actions)
        with torch.no_grad():
            next_q = self.target_net(next_states).max(1)[0].unsqueeze(1)
            expected_q = rewards + (1.0 - dones) * self.gamma * next_q

        loss = self.loss_fn(q_values, expected_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def update_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def save(self, path: str):
        torch.save(self.policy_net.state_dict(), path)

    def load(self, path: str):
        self.policy_net.load_state_dict(torch.load(path, map_location=self.device))
        self.update_target()
