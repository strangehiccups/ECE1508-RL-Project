"""Phase 1 entry point. Run from code/:
    python -m ProxQuad.scripts.train_phase1 --iterations 3000 --log-dir runs/phase1_default
The scenario mix and every other setting come from Phase1Cfg (configs/default.py).
"""

import argparse

from ..algos.phase1 import Phase1Trainer
from ..configs import Phase1Cfg

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--num-envs", type=int)
    p.add_argument("--iterations", type=int)
    p.add_argument("--lr-schedule", choices=["adaptive", "fixed"], default="adaptive")
    p.add_argument("--zdim", type=int, default=None)
    p.add_argument("--log-dir")
    args = p.parse_args()

    cfg = Phase1Cfg()
    if args.num_envs:
        cfg.env.sim.num_envs = args.num_envs
    if args.iterations:
        cfg.iterations = args.iterations
    if args.lr_schedule:
        cfg.ppo.schedule = args.lr_schedule
    if args.zdim:
        cfg.z_dim = args.zdim
    if args.log_dir:
        cfg.log_dir, cfg.checkpoint = args.log_dir, f"{args.log_dir}/model.pt"
    Phase1Trainer(cfg).train()
