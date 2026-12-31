"""Small synthetic regression workload. Requires only PyTorch."""
import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width * 4),
            nn.GELU(), nn.Linear(width * 4, width),
        )

    def forward(self, x):
        return x + self.net(x)


def get_model():
    return nn.Sequential(*(Block(256) for _ in range(6)), nn.Linear(256, 1))


def get_inputs(batch_size):
    return torch.randn(batch_size, 512, 256), [0], True


def get_loss(output):
    return output.float().square().mean()


def get_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=1e-3)
