"""Base policy pi(x~_t, a_{t-1}, o_t^top, z_t) -> a_t and critic V. Shared by both phases.
x~_t = bottom drone's tracking errors, o_t^top = top drone's state + previous command.
    Phase 1:              z_t = mu(e_t)
    Phase 2 / deployment: z_hat_t = phi(bottom history, top history)

RMA reference: 3-layer MLP, 128 hidden units.
"""

import torch
import torch.nn as nn


class BasePolicy(nn.Module):
    def __init__(self, obs_dim, # for now: 22, TBD: consider top drone's observations as well
                 fc1_dim, fc2_dim,
                 z_dim, act_dim):
        super().__init__()
        self.obs_dim = obs_dim
        self.z_dim = z_dim
        self.act_dim = act_dim
        def mlp(out):
            return nn.Sequential(nn.Linear(self.obs_dim + self.z_dim, fc1_dim), nn.ELU(),
                                 nn.Linear(fc1_dim, fc2_dim), nn.ELU(),
                                 nn.Linear(fc2_dim, out))
        self.actor, self.critic = mlp(self.act_dim), mlp(1)
        self.log_std = nn.Parameter(torch.full((self.act_dim,), -1.0))
    
    def dist(self, obs, z):
        return torch.distributions.Normal(self.actor(torch.cat([obs, z], -1)), self.log_std.exp())

    def value(self, obs, z):
        return self.critic(torch.cat([obs, z], -1)).squeeze(-1)
