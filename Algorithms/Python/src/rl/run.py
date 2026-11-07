# src/rl/run.py

import gymnasium as gym
import torch

from rl.dqn import DQNAgent, DQNConfig
from rl.ppo import PPOAgent, PPOConfig
from rl.sac import SACAgent, SACConfig
from rl.trainer import Trainer

if __name__ == "__main__":
    device: torch.device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.mps.is_available()
        else "cpu"
    )

    env = gym.make("CartPole-v1")
    Trainer(env, DQNAgent.from_env(env, DQNConfig(), device), total_steps=50_000).run()

    env = gym.make("CartPole-v1")
    Trainer(env, PPOAgent.from_env(env, PPOConfig(), device), total_steps=100_000).run()

    env = gym.make("Pendulum-v1")
    Trainer(env, SACAgent.from_env(env, SACConfig(), device), total_steps=50_000).run()
