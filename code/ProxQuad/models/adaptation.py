"""Adaptation module phi (Phase 2): state-action histories of BOTH drones -> z_hat_t,
regressed onto z_t = mu(e_t) of the frozen Phase 1 encoder.

Inputs at time t (env.get_history(), oldest first, zero-padded after a reset):
    bottom: (B, L_bottom, 15 + 4)   own [x_k, a_k]: true state (v, R, w) + action
    top:    (B, L_top, 22)          top drone [s_k, u_{k-1}] (TOP_LAYOUT)
The top history lets phi tell "heavy / weak motors" from "in the wake" (both look like a
sag in the bottom history) and predict the downwash from where the top drone is.
RMA reference: per-step 2-layer MLP embedding (32) -> 3 x 1-D conv over time -> linear.
Open: architecture (one encoder over the concatenated streams, or two streams fused
late; GRU memory, README "Planned").
"""

import torch
import torch.nn as nn


class AdaptationModule(nn.Module):
    """Per-step 2-layer MLP embedding (-> 32) followed by a 3-layer 1-D CNN, then a linear
    projection to z_hat. Conv (in, out, kernel, stride): (32,32,8,4), (32,32,5,1), (32,32,5,1).
    With k = 50 the flattened CNN output is 32 * 3 = 96."""
    def __init__(self, obs_dim, # for now: 22, TBD: consider top drone's observations as well
                 fc1_dim, fc2_dim,
                 channels1, kernel1, stride1,
                 channels2, kernel2, stride2,
                 channels3, kernel3, stride3,
                 z_dim, hist_len):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(obs_dim, fc1_dim), nn.ELU(),
                                   nn.Linear(fc1_dim, fc2_dim), nn.ELU())
        self.conv = nn.Sequential(nn.Conv1d(in_channels=fc2_dim, out_channels=channels1, kernel_size=kernel1, stride=stride1), nn.ELU(),
                                  nn.Conv1d(in_channels=channels1, out_channels=channels2, kernel_size=kernel2, stride=stride2), nn.ELU(),
                                  nn.Conv1d(in_channels=channels2, out_channels=channels3, kernel_size=kernel3, stride=stride3), nn.ELU(),
                                  nn.Flatten())
        with torch.no_grad():
            n_flat = self.conv(torch.zeros(1, channels3, hist_len)).shape[-1]
        self.out = nn.Linear(n_flat, z_dim)

    def forward(self, hist):                       # hist: (B, T, obs_dim), normalized. T = hist_len
        h = self.embed(hist).transpose(1, 2)       # (B, fc2_dim, T)
        return self.out(self.conv(h))
