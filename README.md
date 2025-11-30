# Predator-Prey Reinforcement Learning

A multi-agent reinforcement learning environment implementing a predator-prey scenario using Deep Q-Networks (DQN).

## Overview

This project simulates a grid-world environment where predator agents learn to capture prey agents using reinforcement learning. The predators are trained using DQN while prey agents follow a simple policy.

## Features

- **Multi-agent environment**: Configurable number of predators and prey
- **DQN implementation**: Deep Q-Network with experience replay and target networks
- **Grid-world simulation**: Discrete action space with 5 actions (stay, up, down, left, right)
- **Training visualization**: Real-time training progress and environment rendering
- **Checkpoint system**: Save and load trained models

## Project Structure

```
├── agents/
│   ├── dqn_agent.py      # DQN agent implementation
│   ├── prey_policy.py    # Prey agent policy
│   └── replay_buffer.py  # Experience replay buffer
├── checkpoints/          # Saved model checkpoints
├── config/
│   └── settings.py       # Configuration parameters
├── envs/
│   └── predator_prey_env.py  # Custom Gym environment
├── training/
│   ├── train_dqn.py      # Training script
│   └── evaluate.py       # Evaluation utilities
├── utils/
│   └── visualize.py      # Visualization tools
├── main.py               # Entry point
└── requirements.txt      # Dependencies
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd ecommerce_negotiation
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Quick Start

Run training with default settings:
```bash
python main.py
```

### Configuration

Modify hyperparameters in `config/settings.py`:

- `grid_size`: Size of the grid world (default: 8x8)
- `n_predators`: Number of predator agents (default: 2)
- `n_prey`: Number of prey agents (default: 1)
- `episodes`: Training episodes (default: 1000)
- `lr`: Learning rate (default: 1e-3)
- `gamma`: Discount factor (default: 0.99)

### Training

```bash
python training/train_dqn.py --episodes 1000 --lr 0.001
```

### Evaluation

```bash
python training/evaluate.py --checkpoint checkpoints/dqn_ep600.pth
```

## Environment Details

### Observation Space
- Each agent observes normalized positions of all agents
- Shape: `(n_agents, 2 * n_agents)`
- Values: [0, 1] representing normalized grid coordinates

### Action Space
- 5 discrete actions per agent:
  - 0: Stay
  - 1: Move up
  - 2: Move down
  - 3: Move left
  - 4: Move right

### Rewards
- **Predators**: +10 for capturing prey, -0.01 per step
- **Prey**: -10 when captured, +0.05 per step survived

## Algorithm

The project implements DQN with:
- Experience replay buffer
- Target network updates
- ε-greedy exploration
- Neural network with configurable hidden dimensions

## Results

Trained models are saved in the `checkpoints/` directory with performance metrics. The agents learn to coordinate and develop hunting strategies over time.

## Dependencies

- Python 3.7+
- PyTorch
- Gym
- NumPy
- Matplotlib
