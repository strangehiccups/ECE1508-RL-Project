"""Phase 2: train the adaptation module phi by supervised regression, RMA style.

    z_t     = mu(e_t)                                (frozen Phase 1 encoder, target)
    z_hat_t = phi(bottom history, top history)       (both drones' state-action histories)
    loss    = || z_hat_t - z_t ||^2

On-policy data collection (DAgger-like, as in RMA): roll out the frozen base policy
driven by z_hat_t from the CURRENT phi (not by z_t), so phi is trained on the states
its own estimation errors lead to.

Rates: pi acts every env step (250 Hz); phi refreshes z_hat every
cfg.adaptation_decimation = 2 steps (125 Hz) and for envs that just reset; pi reuses the
latest z_hat in between.
"""

import time
import torch
from torch.utils.tensorboard import SummaryWriter

from ..configs import Phase2Cfg, Phase2Rollout
from ..envs import ProxQuadEnv
from ..models import AdaptationModule, BasePolicy, EnvFactorEncoder
from ..utils import load_ckpt

class Phase2Trainer:
    def __init__(self, cfg: Phase2Cfg):
        torch.manual_seed(cfg.seed)
        self.cfg = cfg
        oc = cfg.env.obs
        assert oc.bottom_history_len > 0 and oc.top_history_len > 0, "Phase 2 needs both histories"
        self.hist_len = oc.bottom_history_len   # for now just using the bottom observations
        self.env = ProxQuadEnv(cfg.env)
        self.H = self.cfg.rollout_steps # horizon
        self.N = self.env.n             # no. of environments
        self.device = self.env.dev

        # frozen Phase 1 networks
        self.encoder, self.policy, _, self.norm = load_ckpt(cfg.phase1_checkpoint, self.device)
        self.encoder.eval().requires_grad_(False)
        self.policy.eval().requires_grad_(False)
        
        # trainable adaptor config
        self.adaptor_args = (self.env.obs_dim,
                             cfg.adaptor.fc1_dim, cfg.adaptor.fc2_dim,
                             cfg.adaptor.channels1, cfg.adaptor.kernel1, cfg.adaptor.stride1,
                             cfg.adaptor.channels2, cfg.adaptor.kernel2, cfg.adaptor.stride2,
                             cfg.adaptor.channels3, cfg.adaptor.kernel3, cfg.adaptor.stride3,
                             self.policy.z_dim, self.hist_len)

    @torch.no_grad()
    def target(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Regression target z_t from the frozen encoder."""
        return self.encoder(obs["priv"])

    @torch.no_grad()
    def estimate(self, just_reset: torch.Tensor | None = None) -> torch.Tensor:
        """Refresh z_hat every adaptation_decimation steps; call once per env step, before
        acting. just_reset (N,) bool: envs whose episode just restarted get a fresh z_hat
        instead of carrying the previous episode's."""
        h = self.env.get_history()
        if self.k % self.cfg.adaptation_decimation == 0:
            self.z_hat = self.phi(h["bottom"], h["top"])
        elif just_reset is not None and just_reset.any():
            ids = just_reset.nonzero().squeeze(-1)
            self.z_hat[ids] = self.phi(h["bottom"][ids], h["top"][ids])
        self.k += 1
        return self.z_hat

    @torch.no_grad()
    def act(self, obs: dict[str, torch.Tensor], just_reset: torch.Tensor | None = None):
        z_hat = self.estimate(just_reset)
        return self.policy(obs["tracking_err"], obs["prev_action"], obs["top"], z_hat)

    def collect_rollout(self, obs: torch.Tensor, reward_sum: float) -> tuple[Phase2Rollout, float]:
        """Run `rollout_steps` env steps with act(); store env.get_history() (clone it:
        the history is a view into a circular buffer) and target(obs) at every step (phi learns from every step, whatever its deployment
        refresh rate)."""
        rollout = Phase2Rollout.zeros(self.H, self.N,
                                      self.env.obs_dim, self.policy.z_dim,
                                      self.hist_len)
        for t in range(self.H):
            o = self.norm(obs)
            hn = self.env.norm_hist(norm)
            with torch.no_grad():
                Zb[t] = enc(env.privileged())
                if step_i % ADAPT_EVERY == 0:       # asynchronous adaptor and policy
                    z_hat = adaptor(hn)
                a = policy.dist(o, z_hat).sample()  # sampled actions -> exploratory trajectories
            Hb[t] = hn
            obs, rew, done = env.step(a)
            rew_sum += rew.mean().item()
            step_i += 1
        


    def update(self, rollout) -> dict[str, float]:
        pass

    def train(self) -> None:
        """MSE of phi(bottom, top) vs z_t over the rollout, one Adam step."""
        self.adaptor = AdaptationModule(*self.adaptor_args).to(self.device)
        self.opt = torch.optim.Adam(self.adaptor.parameters(), lr=self.cfg.lr)

        self.env.reset()
        obs = self.env.get_obs()
        self.z_hat = torch.zeros(self.N, self.policy.z_dim, device=self.device)
        self.i = 0   # global clock for the adaptor updates
        self.writer = SummaryWriter(self.cfg.log_dir)

        for it in range(self.cfg.iterations):
            t0 = time.time()
            reward_sum = 0.0

            rollout, obs = self.collect_rollout(obs, reward_sum)
            self.update(rollout, obs)
            
