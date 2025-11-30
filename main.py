"""
main.py

Entry point to run training quickly using the config settings.
"""

from config.settings import settings
from training.train_dqn import train


if __name__ == '__main__':
    # Simple wrapper that builds an argparse-like namespace from settings
    class Args:
        pass

    args = Args()
    for k, v in vars(settings).items():
        setattr(args, k, v)

    # Provide some defaults expected by train()
    args.visualize_every = 200
    args.save_dir = settings.save_dir

    train(args)
