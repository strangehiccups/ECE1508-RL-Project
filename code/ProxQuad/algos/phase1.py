"""Phase 1: jointly train mu (env-factor encoder) and pi (base policy) with model-free
RL on ProxQuadEnv, using the privileged e_t.

    z_t = mu(e_t);   a_t ~ pi(x~_t, a_{t-1}, o_t^top, z_t);   gradients flow into mu through pi.

x~_t = bottom drone's tracking errors, o_t^top = top drone's state + previous command.

The RL algorithm (PPO / TRPO / ...) is still open. This skeleton fixes only the data
flow between env and networks so the algorithm can be dropped into `update()`.
"""

import time
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from ..configs import Phase1Cfg, Phase1Rollout
from ..envs import ProxQuadEnv
from ..models import BasePolicy, EnvFactorEncoder
from ..utils import RunningNorm, save_ckpt

class Phase1Trainer:
    def __init__(self, cfg: Phase1Cfg):
        torch.manual_seed(cfg.seed)
        self.cfg = cfg
        self.env = ProxQuadEnv(self.cfg.env)
        self.H = self.cfg.rollout_steps # horizon
        self.N = self.env.n             # no. of environments
        self.device = self.env.dev
        self.enc_args = (self.env.priv_dim,
                         self.cfg.enc.fc1_dim, self.cfg.enc.fc2_dim,
                         self.cfg.z_dim)
        self.policy_args = (self.env.obs_dim,
                            self.cfg.policy.fc1_dim, self.cfg.policy.fc2_dim,
                            self.cfg.z_dim, self.env.action_dim)

    def collect_rollout(self, obs: torch.Tensor,
                        ep_return: torch.Tensor, finished: list) -> tuple[Phase1Rollout, torch.Tensor]:
        """Run `rollout_steps` env steps; store obs dicts, actions, rewards, dones and
        info["time_out"] (truncation: bootstrap the value, do not treat as terminal)."""

        rollout = Phase1Rollout.zeros(self.H,
                                      self.N,
                                      self.env.obs_dim, self.env.priv_dim, self.env.action_dim,
                                      self.device)
        
        for t in range(self.H):
            self.norm.update(obs)
            o = self.norm(obs)
            e = self.env.get_priv()
            with torch.no_grad():
                z = self.encoder(e)
                d = self.policy.dist(o, z)
                a = d.sample()
                rollout.O[t] = o
                rollout.E[t] = e
                rollout.A[t] = a
                rollout.V[t] = self.policy.value(o, z)
                rollout.LP[t] = d.log_prob(a).sum(-1)
            obs, reward, done, _ = self.env.step(a)
            rollout.R[t] = reward
            rollout.D[t] = done.float()
            ep_return += reward
            if done.any():
                finished.append(ep_return[done].clone())
                ep_return[done] = 0.0

        return rollout, obs

    def update(self, rollout: Phase1Rollout, obs: torch.Tensor) -> dict[str, float]:
        with torch.no_grad():
            last_v = self.policy.value(self.norm(obs), self.encoder(self.env.get_priv()))
        adv = torch.zeros(self.H, self.env.n, device=self.device)
        last = torch.zeros(self.env.n, device=self.device)
        for t in reversed(range(self.H)):
            nonterm = 1.0 - rollout.D[t]
            next_v = rollout.V[t + 1] if t < self.H - 1 else last_v
            delta = rollout.R[t] + self.cfg.gamma * next_v * nonterm - rollout.V[t]
            last = delta + self.cfg.gamma * self.cfg.lambd * nonterm * last
            adv[t] = last
        ret = adv + rollout.V

        o_f, e_f = rollout.O.reshape(-1, self.env.obs_dim), rollout.E.reshape(-1, self.env.priv_dim)
        a_f, lp_f = rollout.A.reshape(-1, self.env.action_dim), rollout.LP.reshape(-1)
        adv_f, ret_f = adv.reshape(-1), ret.reshape(-1)
        B = o_f.shape[0]
        for _ in range(self.cfg.epochs):
            perm = torch.randperm(B, device=self.device)
            for i in range(0, B, B // self.cfg.minibatches):
                idx = perm[i:i + B // self.cfg.minibatches]
                z = self.encoder(e_f[idx])
                d = self.policy.dist(o_f[idx], z)
                ratio = (d.log_prob(a_f[idx]).sum(-1) - lp_f[idx]).exp()
                ab = adv_f[idx]
                ab = (ab - ab.mean()) / (ab.std() + 1e-8)
                pg = -torch.min(ratio * ab, ratio.clamp(1 - self.cfg.clip, 1 + self.cfg.clip) * ab).mean()
                vl = 0.5 * (self.policy.value(o_f[idx], z) - ret_f[idx]).pow(2).mean()
                loss = pg + 0.5 * vl
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.params, 1.0)
                self.opt.step()

    def train(self) -> None:
        self.encoder = EnvFactorEncoder(*self.enc_args).to(self.device)
        self.policy = BasePolicy(*self.policy_args).to(self.device)
        self.params = list(self.encoder.parameters()) + list(self.policy.parameters())
        self.opt = torch.optim.Adam(self.params, lr=self.cfg.lr)
        self.norm = RunningNorm(self.env.obs_dim, self.device)
        self.env.reset()
        obs = self.env.get_obs()
        ep_return = torch.zeros(self.env.n, device=self.device)
        finished = []
        self.writer = SummaryWriter(self.cfg.log_dir)

        for it in range(self.cfg.iterations):
            t0 = time.time()
            
            rollout, obs = self.collect_rollout(obs, ep_return, finished)
            self.update(rollout, obs)
            
            # TODO: tensorboard logging of stats, reward terms, crash reasons per scenario
            mean_ret = torch.cat(finished).mean().item() if finished else float("nan")
            self.writer.add_scalar("reward/step", rollout.R.mean().item(), it)
            self.writer.add_scalar("reward/episode_return", mean_ret, it)
            self.writer.add_scalar("policy/action_std", self.policy.log_std.exp().mean().item(), it)
            print(f"[P1] it {it:4d}  step_rew {rollout.R.mean().item():6.3f}  ep_ret {mean_ret:8.2f}  "
                    f"{self.N * self.H / (time.time() - t0):,.0f} steps/s")
    
            if it % 50 == 0 or it == self.cfg.iterations - 1:
                save_ckpt(self.cfg,
                          self.encoder, self.enc_args,
                          self.policy, self.policy_args,
                          self.norm)
            
