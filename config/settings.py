"""
config/settings.py

Project-wide hyperparameters and settings. Import this from scripts to keep defaults centralized.
"""

from dataclasses import dataclass


@dataclass
class Settings:
    grid_size: int = 8
    n_predators: int = 2
    n_prey: int = 1
    max_steps: int = 80

    episodes: int = 1000
    batch_size: int = 64
    buffer_capacity: int = 50000
    lr: float = 1e-3
    gamma: float = 0.99
    hidden_dim: int = 128

    target_update: int = 50
    checkpoint: int = 200
    save_dir: str = './checkpoints'

settings = Settings()
