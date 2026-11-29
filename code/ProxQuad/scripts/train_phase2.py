"""Phase 2 entry point. Run from code/:
    python -m ProxQuad.scripts.train_phase2 --phase1 runs/phase1_default/model.pt --iterations 3000 --log-dir runs/phase2_default
The scenario mix and every other setting come from Phase2Cfg (configs/default.py).
"""

import argparse

from ..algos.phase2 import Phase2Trainer
from ..configs import Phase2Cfg

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--phase1", help="Phase 1 checkpoint (frozen mu and pi)")
    p.add_argument("--num-envs", type=int)
    p.add_argument("--iterations", type=int)
    p.add_argument("--log-dir")
    args = p.parse_args()

    cfg = Phase2Cfg()
    if args.phase1:
        cfg.phase1_checkpoint = args.phase1
    if args.num_envs:
        cfg.env.sim.num_envs = args.num_envs
    if args.iterations:
        cfg.iterations = args.iterations
    if args.log_dir:
        cfg.log_dir, cfg.checkpoint = args.log_dir, f"{args.log_dir}/model.pt"
    Phase2Trainer(cfg).train()
