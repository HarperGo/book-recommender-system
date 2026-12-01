"""Network parameter names stay compatible with the 64-dimensional archives."""

import torch
from torch import nn
from torch.nn import functional as F

from .config import Config


class StateRepresentation(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        dim = config.embedding_dim
        self.user_embedding = nn.Embedding(config.user_num + 1, dim)
        self.item_embedding = nn.Embedding(config.item_num + 1, dim, padding_idx=0)
        self.ave = nn.Conv1d(config.history_size, 1, kernel_size=1)
        nn.init.uniform_(self.ave.weight)
        nn.init.zeros_(self.ave.bias)
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)
        with torch.no_grad():
            self.item_embedding.weight[0].zero_()

    def forward(self, users, histories):
        user = self.user_embedding(users)
        history = self.ave(self.item_embedding(histories)).squeeze(1)
        return torch.cat([history, history * user, user], dim=1)


class Actor(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.fc1 = nn.Linear(config.embedding_dim * 3, config.hidden_dim)
        self.fc2 = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.fc3 = nn.Linear(config.hidden_dim, config.embedding_dim)
        for layer in (self.fc1, self.fc2, self.fc3):
            nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, state):
        return torch.tanh(self.fc3(F.relu(self.fc2(F.relu(self.fc1(state))))))


def q_layers(config):
    return nn.Sequential(
        nn.Linear(config.embedding_dim * 4, config.hidden_dim), nn.ReLU(),
        nn.Linear(config.hidden_dim, config.hidden_dim), nn.ReLU(),
        nn.Linear(config.hidden_dim, 1),
    )


class Critic(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.layers = q_layers(config)
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, state, action):
        return self.layers(torch.cat([state, action], dim=1))


class TwinCritic(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.q1 = q_layers(config)
        self.q2 = q_layers(config)

    def forward(self, state, action):
        x = torch.cat([state, action], dim=1)
        return self.q1(x), self.q2(x)
