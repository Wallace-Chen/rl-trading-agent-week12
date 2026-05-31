from dataclasses import dataclass


@dataclass
class TrainingConfig:
    gamma: float = 0.99
    learning_rate: float = 5e-4
    entropy_coef: float = 0.01
    value_coef: float = 0.50
    seed: int = 42
    device: str = "auto"


@dataclass
class PPOConfig(TrainingConfig):
    updates: int = 80
    episodes_per_update: int = 4
    gae_lambda: float = 0.95
    ppo_epochs: int = 4
    minibatch_size: int = 128
    clip_coef: float = 0.20
