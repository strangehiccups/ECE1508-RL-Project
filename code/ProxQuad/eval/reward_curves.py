"""Episode return during training (Phase 1, then Phase 2) per scenario, against the
geometric controller's return on the same scenarios.

Two figures: reward_curves_all.png, one large panel for all scenarios combined (equally
weighted, as in the evaluation), and reward_curves.png, one panel per scenario on a shared
y axis. In each panel:
    training curve   Phase 1 (pi on the true z) up to the snapshot Phase 2 starts from, then
                     Phase 2 (the same pi on phi's z_hat), mean return of the episodes that
                     ended in each iteration (TensorBoard scenario_return/<s>)
    flat lines       mean return of the final RL model (pi on z_hat, deterministic), the
                     plain geometric controller (nominal model, no disturbance estimate) and
                     the geometric controller + UDE (estimates and cancels the lumped
                     disturbance online: the non-learned counterpart of phi); one 15 s
                     episode per env, the same seeded episodes for all (as scripts.evaluate)


The geometric controllers do not learn, so they are flat lines. The first episode of every
env has a random length (SimCfg.stagger_first_episode), which makes the first
episode_length / rollout_duration iterations of each phase read low; they are left out. The y
axis starts at 0, which cuts off the negative returns of the next few (crash-heavy)
iterations; the curve still shows the rise.

When a run dir holds TensorBoard logs of several trainings, the Phase 1 log is the one whose
final action std matches model.pt, and the Phase 2 log the one from the same machine.

Run from code/:
    python -m ProxQuad.eval.reward_curves --phase1 runs/phase1_default --phase2 runs/phase2_default
Writes <out>/reward_curves_all.png, <out>/reward_curves.png and <out>/returns.json (the flat lines; reused unless --force).
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from .make_figures import CONTROLLERS, INK, INK_2, new, smooth

DEFAULT_SCENARIOS = ("hover_over", "pass_over", "circle_opposite", "shuttle_under")
ALL = "all combined"
# high-contrast set for slides (colour-blind safe); Phase 2 keeps the policy blue of make_figures
PHASE1_COLOR = "#009e73"      # green
PHASE2_COLOR = CONTROLLERS["policy"][1]
GEOMETRIC_COLOR = "#d55e00"   # vermilion
UDE_COLOR = "#7A1029"         # near-black
BOUNDARY_COLOR = "#6b6b6b"    # mid grey: the Phase 1 / Phase 2 boundary
OPAQUE = dict(frameon=True, facecolor="white", edgecolor="none", framealpha=1.0)   # legends over lines
DASH = dict(lw=2.4, ls=(0, (6, 3)))   # the two geometric controllers


# ------------------------------------------------------------------ training logs
def _host(path: Path) -> str:
    """events.out.tfevents.<time>.<host>.<pid>.<n> -> host."""
    return ".".join(path.name.split(".")[4:-2])


def _load(path: Path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    ea = EventAccumulator(str(path), size_guidance={"scalars": 0})
    ea.Reload()
    return ea


def _series(ea, tag) -> dict[int, float]:
    return {e.step: e.value for e in ea.Scalars(tag)} if tag in ea.Tags()["scalars"] else {}


def pick_logs(phase1: Path, phase2: Path) -> tuple[Path, Path]:
    """The Phase 1 log that produced phase1/model.pt, and the Phase 2 log from the same machine."""
    logs1 = sorted(phase1.glob("events.out.tfevents.*"))
    logs2 = sorted(phase2.glob("events.out.tfevents.*"))
    assert logs1 and logs2, f"no TensorBoard logs in {phase1} or {phase2}"
    log1 = logs1[-1]
    if len(logs1) > 1:
        ck = torch.load(phase1 / "model.pt", map_location="cpu", weights_only=False)
        lo, hi = ck["cfg"].policy.log_std_bounds
        std = ck["policy"]["log_std"].clamp(lo, hi).exp().mean().item()

        def mismatch(p):
            s = _series(_load(p), "train/action_std")
            return abs(s[max(s)] - std) if s else np.inf
        log1 = min(logs1, key=mismatch)
    same = [p for p in logs2 if _host(p) == _host(log1)]
    return log1, (same or logs2)[-1]


def training_curves(log1: Path, log2: Path, snapshot: int, skip1: int, skip2: int,
                    scenarios) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """scenario -> (x, return, phase) on one x axis: Phase 1 iterations skip1..snapshot-1,
    then Phase 2 iterations skip2.. shifted by the snapshot; phase is 1 or 2. ALL = the
    scenarios' mean at iterations where every scenario has a value."""
    ea1, ea2 = _load(log1), _load(log2)
    out = {}
    for s in scenarios:
        r1, r2 = _series(ea1, f"scenario_return/{s}"), _series(ea2, f"scenario_return/{s}")
        pts = ([(it, v, 1) for it, v in r1.items() if skip1 <= it < snapshot]
               + [(snapshot + it, v, 2) for it, v in r2.items() if it >= skip2])
        pts.sort()
        out[s] = tuple(np.array(c) for c in zip(*pts))
    common = set.intersection(*(set(out[s][0].tolist()) for s in scenarios))
    xs = np.array(sorted(common))
    vals = np.mean([[dict(zip(out[s][0].tolist(), out[s][1]))[x] for x in xs] for s in scenarios], 0)
    out[ALL] = (xs, vals, np.where(xs < snapshot, 1, 2))
    return out


# ------------------------------------------------------------------ flat lines
@torch.no_grad()
def episode_returns(env, ctrl, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return of each env's first episode (N,), and its scenario index (N,). Same seeding as
    eval.rollout, so every controller flies the same episodes."""
    torch.manual_seed(seed)
    obs = env.reset()
    ctrl.reset()
    kind = env.scenario.kind.clone()
    ret = torch.zeros(env.n, device=env.dev)
    alive = torch.ones(env.n, dtype=torch.bool, device=env.dev)
    for _ in range(env.max_steps):
        obs, reward, done, _ = env.step(ctrl.act(env, obs))
        ret += torch.where(alive, reward, torch.zeros_like(reward))
        alive &= ~done
    return ret.cpu(), kind.cpu()


FLAT = ("rl", "geometric", "ude")


def baseline_returns(checkpoint: Path, scenarios, envs: int, seed: int) -> dict[str, dict[str, float]]:
    """{"rl" | "geometric" | "ude": {scenario | ALL: mean return}}."""
    from ..configs import EnvCfg
    from ..envs import ProxQuadEnv
    from ..envs.scenarios import SCENARIOS
    from . import GeometricBaseline, Phase2Policy, RobustGeometricBaseline, load_phase2

    cfg = EnvCfg()
    cfg.sim.num_envs = envs
    cfg.sim.stagger_first_episode = False
    cfg.scenario.top.scenario_probs = {s: 1.0 / len(scenarios) for s in scenarios}
    obs = torch.load(checkpoint, map_location="cpu", weights_only=False)["cfg"].env.obs
    cfg.obs.bottom_history_len, cfg.obs.top_history_len = obs.bottom_history_len, obs.top_history_len
    env = ProxQuadEnv(cfg)
    out = {}
    for key, ctrl in (("rl", Phase2Policy(*load_phase2(str(checkpoint), env))),
                      ("geometric", GeometricBaseline(env)),
                      ("ude", RobustGeometricBaseline(env))):
        ret, kind = episode_returns(env, ctrl, seed)
        out[key] = {s: ret[kind == SCENARIOS.index(s)].mean().item() for s in scenarios}
        out[key][ALL] = ret.mean().item()
        print(f"{key:10s} " + "  ".join(f"{s} {v:.0f}" for s, v in out[key].items()), flush=True)
    return out


# ------------------------------------------------------------------ figures
def _training_handles(snapshot: int):
    from matplotlib.lines import Line2D
    return [
        Line2D([], [], color=PHASE1_COLOR, lw=2.5, label="training, Phase 1: π on privileged z"),
        Line2D([], [], color=PHASE2_COLOR, lw=2.5, label="training, Phase 2: π on φ's estimate ẑ"),
        Line2D([], [], color=BOUNDARY_COLOR, lw=1.8, label=f"Phase 2 starts (Phase 1 it {snapshot})"),
    ]


def _flat_handles(rl: float, ude: float, geo: float, short: bool = False):
    """The flat lines, with their values (kept off the plot area so nothing overlaps).
    short: labels narrow enough for the legend to fit right of the Phase 2 line."""
    from matplotlib.lines import Line2D
    return [
        Line2D([], [], color=PHASE2_COLOR, lw=2.5,
               label=f"{'RL' if short else 'final RL model'}: {rl:,.0f}"),
        Line2D([], [], color=UDE_COLOR, **DASH,
               label=f"geometric + UDE{'' if short else ' (adaptive)'}: {ude:,.0f}"),
        Line2D([], [], color=GEOMETRIC_COLOR, **DASH, label=f"geometric: {geo:,.0f}"),
    ]


def _y_top(curves, flat) -> float:
    """Shared upper y limit: above every curve and flat line, rounded up to 100."""
    hi = max(max(y.max() for _, y, _ in curves.values()),
             *(v for k in FLAT for v in flat[k].values()))
    return 100 * np.ceil(1.04 * hi / 100)


def _panel(ax, curve, rl: float, ude: float, geo: float, snapshot: int, top: float,
           fs: float) -> None:
    """Training curve (y from 0: the first few iterations' crash returns are cut off), the
    flat lines and the Phase 2 boundary; the values go in the legend."""
    x, y, phase = curve
    n = max(1, len(y) // 60)
    for ph, color in ((1, PHASE1_COLOR), (2, PHASE2_COLOR)):
        m = phase == ph
        if m.any():
            ax.plot(x[m], y[m], color=color, lw=0.6, alpha=0.25)
            ax.plot(x[m], smooth(y[m], n), color=color, lw=2.5)
    # dashed, so the RL curve stays visible where a line lies on it; the final RL model's
    # value (about where the Phase 2 curve ends) is in the legend, not drawn as a line
    ax.axhline(geo, color=GEOMETRIC_COLOR, **DASH)
    ax.axhline(ude, color=UDE_COLOR, **DASH)
    ax.axvline(snapshot, color=BOUNDARY_COLOR, lw=1.8)
    for dx, ha, text in ((-1, "right", "Phase 1 "), (1, "left", " Phase 2")):
        ax.text(snapshot + dx, 0.985 * top, text, ha=ha, va="top", color=BOUNDARY_COLOR,
                fontsize=fs, fontweight="bold")
    ax.set_ylim(0, top)
    ax.set_xlim(0, x.max())
    ax.set_xlabel("training iteration", color=INK_2, fontsize=fs)
    ax.set_ylabel("average episode return", color=INK_2, fontsize=fs)


def figure_combined(curves, flat, snapshot: int, path: Path) -> Path:
    """One large panel: all scenarios combined (the main slide)."""
    rl, ude, geo = flat["rl"][ALL], flat["ude"][ALL], flat["geometric"][ALL]
    fig, ax = new(size=(10.0, 5.6))
    ax.tick_params(labelsize=11)
    _panel(ax, curves[ALL], rl, ude, geo, snapshot, _y_top(curves, flat), fs=12)
    ax.set_title("Average episode return during training, all scenarios", loc="left", color=INK,
                 fontsize=15)
    ax.legend(handles=_training_handles(snapshot) + _flat_handles(rl, ude, geo),
              loc="lower right", fontsize=11, labelcolor=INK, handlelength=3.2, **OPAQUE)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    return path


def figure_scenarios(curves, flat, snapshot: int, path: Path) -> Path:
    """One panel per scenario, shared y axis."""
    panels = [s for s in curves if s != ALL]
    ncols = 2
    nrows = -(-len(panels) // ncols)
    fig, axes = new(ncols=ncols, nrows=nrows, size=(5.6 * ncols, 3.6 * nrows + 0.6))
    axes = np.atleast_1d(axes).ravel()
    top = _y_top(curves, flat)
    for ax, s in zip(axes, panels):
        _panel(ax, curves[s], flat["rl"][s], flat["ude"][s], flat["geometric"][s], snapshot,
               top, fs=10)
        ax.set_title(s.replace("_", " "), loc="left", color=INK, fontsize=12)
        ax.legend(handles=_flat_handles(flat["rl"][s], flat["ude"][s], flat["geometric"][s], short=True),
                  loc="lower right", fontsize=9, labelcolor=INK, handlelength=3.2, frameon=False)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle("Average episode return during training vs the geometric controllers, per scenario",
                 x=0.01, ha="left", color=INK, fontsize=14)
    fig.legend(handles=_training_handles(snapshot), loc="lower center", ncol=3, frameon=False,
               fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--phase1", required=True, help="Phase 1 run dir")
    p.add_argument("--phase2", required=True, help="Phase 2 run dir (model.pt)")
    p.add_argument("--scenarios", nargs="+", default=list(DEFAULT_SCENARIOS))
    p.add_argument("--envs", type=int, default=4096, help="episodes for the flat lines")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="output dir (default: <phase2>/result_analysis)")
    p.add_argument("--force", action="store_true", help="recompute the flat lines")
    args = p.parse_args()
    run1, run2 = Path(args.phase1), Path(args.phase2)
    out = Path(args.out) if args.out else run2 / "result_analysis"
    out.mkdir(parents=True, exist_ok=True)

    ck2 = torch.load(run2 / "model.pt", map_location="cpu", weights_only=False)
    m = re.fullmatch(r"model_(\d+)\.pt", Path(ck2["cfg"].phase1_checkpoint).name)
    p1 = ck2["phase1_cfg"]
    snapshot = int(m.group(1)) if m else p1.iterations
    dt = p1.env.sim.decimation * 0.002
    episode_s = p1.env.sim.episode_length_s
    skip1 = int(np.ceil(episode_s / (p1.rollout_steps * dt)))
    skip2 = int(np.ceil(episode_s / (ck2["cfg"].rollout_steps * dt)))

    log1, log2 = pick_logs(run1, run2)
    print(f"Phase 1 log {log1.name}\nPhase 2 log {log2.name}")
    curves = training_curves(log1, log2, snapshot, skip1, skip2, args.scenarios)

    cache = out / "returns.json"
    key = {"scenarios": args.scenarios, "envs": args.envs, "seed": args.seed, "controllers": list(FLAT)}
    flat = json.loads(cache.read_text()) if cache.exists() and not args.force else None
    if flat is None or flat.get("key") != key:
        flat = {"key": key, **baseline_returns(run2 / "model.pt", args.scenarios, args.envs, args.seed)}
        cache.write_text(json.dumps(flat, indent=2))
    else:
        print(f"flat lines from {cache} (--force to recompute)")
    print(f"wrote {figure_combined(curves, flat, snapshot, out / 'reward_curves_all.png')}")
    print(f"wrote {figure_scenarios(curves, flat, snapshot, out / 'reward_curves.png')}")


if __name__ == "__main__":
    main()
