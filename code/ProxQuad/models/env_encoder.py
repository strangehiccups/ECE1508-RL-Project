"""Environment-factor encoder mu: e_t -> z_t (Phase 1 only; trained jointly with pi).

RMA reference: 3-layer MLP (256, 128), e_t in R^17 -> z_t in R^8.
Here e_t is env.priv_layout (24 dims; 29 with rotor lag, see envs/observations.py).
"""

import torch.nn as nn


class EnvFactorEncoder(nn.Module):
    """3-layer MLP"""
    def __init__(self, env_dim, # for now: 22, TBD: consider top drone's observations as well
                 fc1_dim, fc2_dim,
                 z_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(env_dim, fc1_dim), nn.ELU(),
                                 nn.Linear(fc1_dim, fc2_dim), nn.ELU(),
                                 nn.Linear(fc2_dim, z_dim))

    def forward(self, e):
        return self.net(e)
