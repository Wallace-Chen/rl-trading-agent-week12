from typing import List

import torch


def compute_returns(rewards: List[float], gamma: float, device: torch.device) -> torch.Tensor:
    returns = []
    running = 0.0
    for reward in reversed(rewards):
        running = reward + gamma * running
        returns.append(running)
    returns.reverse()
    return torch.as_tensor(returns, dtype=torch.float32, device=device)
