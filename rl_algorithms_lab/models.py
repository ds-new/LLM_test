import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


def mlp(input_dim, output_dim, hidden=64, activation=nn.Tanh):
    return nn.Sequential(nn.Linear(input_dim, hidden), activation(),
                         nn.Linear(hidden, hidden), activation(),
                         nn.Linear(hidden, output_dim))


class ActorCritic(nn.Module):
    def __init__(self, input_dim=4, n_actions=2, hidden=64):
        super().__init__()
        self.actor = mlp(input_dim, n_actions, hidden)
        self.critic = mlp(input_dim, 1, hidden)
        for network in (self.actor, self.critic):
            for layer in network:
                if isinstance(layer, nn.Linear):
                    nn.init.orthogonal_(layer.weight, np.sqrt(2))
                    nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.actor[-1].weight, .01)
        nn.init.orthogonal_(self.critic[-1].weight, 1.)

    def distribution(self, observations):
        return Categorical(logits=self.actor(observations))

    def value(self, observations):
        return self.critic(observations).squeeze(-1)


def make_model(config):
    if config.algorithm == "dqn":
        return mlp(4, 2, config.hidden, nn.ReLU)
    if config.algorithm == "policy-gradient":
        return mlp(4, 2, config.hidden)
    return ActorCritic(hidden=config.hidden)
