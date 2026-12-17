"""Report figures for one Phase 2 run, from its evaluation and both phases' training logs.

Run from code/ after `scripts.evaluate --phase 2 --ablate-z`:
    python -m ProxQuad.eval.make_figures --run runs/phase2_circles
Reads <run>/eval/summary.json, <run>/eval/onset.npz and the TensorBoard logs; writes PNGs
to <run>/result_analysis/ (or --out). Figures whose inputs are missing are skipped.
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

INK, INK_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
CONTROLLERS = {   # summary key: label, color (fixed per controller in every figure)
    "policy": ("π on ẑ (RMA)", "#257de0"),
    "geometric": ("geometric", "#f47230"),
    "z=true": ("π on true z", "#00b894"),
    "z=mean": ("π, z = mean", "#f2a600"),
    "z=0": ("π, z = 0", "#ee7fac"),
}
MAIN = ("policy", "geometric", "z=true")
ABLATION = ("z=true", "policy", "z=mean", "z=0")
MIN_ENCOUNTERS = 20   # scenarios with fewer are left out of the encounter figure
P95 = Line2D([], [], color=INK_2, lw=1, marker="_", ms=8, label="p95 over episodes")


def new(ncols=1, nrows=1, size=(8.0, 4.2), **kw):
    fig, axes = plt.subplots(nrows, ncols, figsize=size, facecolor=SURFACE, **kw)
    for ax in np.atleast_1d(axes).ravel():
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK_2, labelsize=9)
    return fig, axes


def finish(fig, ax, title, ylabel, path, legend=True, fs=9):
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=fs)
    if legend:
        ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def label(g):
    return g.replace("_", " ")


def legend_above(ax, top, ncol, extra=(), fs=8, **kw):
    """Upper-left legend in ncol columns, the y range raised so it clears the data."""
    handles = [*ax.get_legend_handles_labels()[0], *extra]
    rows = -(-len(handles) // ncol)
    ax.set_ylim(0, top * (1 + 0.18 * fs / 8 * rows))
    ax.legend(handles=handles, ncol=ncol, frameon=False, fontsize=fs, labelcolor=INK,
              **{"loc": "upper left", **kw})


def grouped_bars(ax, S, groups, keys, metric, whisker=None, xlabels=None):
    """One group per scenario, one bar per controller: S[k][g][metric], whisker to
    S[k][g][whisker]. Returns the highest bar or whisker."""
    x, w = np.arange(len(groups)), 0.8 / len(keys)
    top = 0.0
    for i, k in enumerate(keys):
        name, color = CONTROLLERS[k]
        xs = x - 0.4 + w * (i + 0.5)
        v = np.array([S[k][g][metric] for g in groups])
        ax.bar(xs, v, w, color=color, edgecolor=SURFACE, linewidth=1.5, label=name)
        top = max(top, np.nanmax(v))
        if whisker:
            hi = np.array([S[k][g][whisker] for g in groups])
            ax.vlines(xs, v, hi, color=INK_2, lw=1)
            ax.scatter(xs, hi, marker="_", s=50, color=INK_2, lw=1)
            top = max(top, np.nanmax(hi))
    ax.set_xticks(x, xlabels or [label(g) for g in groups])
    return top


def scenarios(S):
    return [g for g in next(iter(S.values())) if g != "all"]


def scenario_figure(S, out):
    keys = [k for k in MAIN if k in S]
    groups = scenarios(S) + ["all"]
    fig, ax = new()
    top = grouped_bars(ax, S, groups, keys, "pos_rms_cm_mean", "pos_rms_cm_p95")
    legend_above(ax, top, ncol=4, extra=[P95])
    return finish(fig, ax, "Tracking error per scenario (mean over episodes)",
                  "position RMS [cm]", out / "pos_rms_by_scenario.png", legend=False)


def wake_figure(S, out):
    keys = [k for k in MAIN if k in S]
    wake = S[keys[0]]["all"]["wake"]
    bins = [b for b in wake if wake[b]["share"] > 0]
    x = np.arange(len(bins))
    fig, ax = new()
    for k in keys:
        name, color = CONTROLLERS[k]
        ax.plot(x, [S[k]["all"]["wake"][b]["pos_rms_cm"] for b in bins], color=color, lw=2,
                marker="o", ms=6, label=name)
    ax.set_xticks(x, [f"{b}\n{wake[b]['share']:.0%} of steps" for b in bins])
    ax.set_xlabel("minimum rotor thrust ratio (1 = no wake)", color=INK_2, fontsize=9)
    ax.set_ylim(bottom=0)
    ax.margins(x=0.08)
    return finish(fig, ax, "Tracking error by wake strength (all scenarios)",
                  "position RMS [cm]", out / "pos_rms_by_wake.png")


def encounter_figure(S, out):
    keys = [k for k in MAIN if k in S]
    groups = [g for g in scenarios(S) if S[keys[0]][g]["enc_count"] >= MIN_ENCOUNTERS]
    if not groups:
        return None
    groups.append("all")
    xl = [f"{label(g)}\n{S[keys[0]][g]['enc_count']} enc." for g in groups]
    fig, (a, b) = new(ncols=2, size=(11.0, 4.2))
    top = grouped_bars(a, S, groups, keys, "enc_onset_peak_cm_mean", "enc_onset_peak_cm_p95", xl)
    a.set_title("Peak error within 1 s of a wake onset", loc="left", color=INK, fontsize=11)
    a.set_ylabel("position error [cm]", color=INK_2, fontsize=9)
    legend_above(a, top, ncol=2, extra=[P95])
    grouped_bars(b, S, groups, keys, "enc_recover_s_mean", xlabels=xl)
    return finish(fig, b, "Recovery after the wake leaves (error < 1 cm for 0.25 s)",
                  "time [s], mean over recovered", out / "encounters.png", legend=False)


def onset_figure(path, scenario, out):
    if not path.exists():
        return None
    d = np.load(path)
    keys = [k for k in MAIN if f"{k}/{scenario}/t" in d]
    if not keys:
        return None
    rows = (("thrust_loss", 100.0, "thrust loss [%]"), ("collective", 1.0, "collective / hover"),
            ("z_err", 1.0, "height error [cm]"))
    fig, axes = new(nrows=3, size=(8.0, 6.4), sharex=True)
    for k in keys:
        name, color = CONTROLLERS[k]
        n = int(d[f"{k}/{scenario}/count"])
        for ax, (sig, scale, _) in zip(axes, rows):
            ax.plot(d[f"{k}/{scenario}/t"], scale * d[f"{k}/{scenario}/{sig}"], color=color, lw=2,
                    label=f"{name} ({n} onsets)")
    for ax, (_, _, ylabel) in zip(axes, rows):
        ax.axvline(0.0, color=INK_2, lw=0.8, ls=":")
        ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    axes[-1].set_xlabel("time from wake onset [s]", color=INK_2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
    axes[0].set_title(f"{label(scenario)}: mean over wake onsets", loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(out / f"{scenario}_onset.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return out / f"{scenario}_onset.png"


def ablation_figure(S, out):
    keys = [k for k in ABLATION if k in S]
    if "z=mean" not in keys:
        return None
    groups = scenarios(S) + ["all"]
    a = {k: S[k]["all"]["pos_rms_cm_mean"] for k in keys}
    closed = (a["z=mean"] - a["policy"]) / (a["z=mean"] - a["z=true"])
    fig, ax = new()
    ax.tick_params(labelsize=14)
    top = grouped_bars(ax, S, groups, keys, "pos_rms_cm_mean",
                       xlabels=[label(g).replace(" ", "\n") for g in groups])
    legend_above(ax, top, ncol=4, fs=14, handlelength=1.6, columnspacing=1.4,
                 loc="upper center", bbox_to_anchor=(0.5, 1),   # centred on the figure
                 bbox_transform=blended_transform_factory(fig.transFigure, ax.transAxes))
    ax.set_yticks(np.arange(np.ceil(top) + 1))   # no grid or axis line behind the legend
    ax.spines["left"].set_bounds(0, np.ceil(top))
    return finish(fig, ax, f"Does π use z? φ closes {closed:.0%} of the gap from z = mean to "
                  "the true z", "position RMS [cm]", out / "z_ablation.png", legend=False, fs=15)


def scalars(logdir, tag):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    ea = EventAccumulator(str(logdir), size_guidance={"scalars": 0})
    ea.Reload()
    if tag not in ea.Tags()["scalars"]:
        return None
    ev = ea.Scalars(tag)
    return np.array([e.step for e in ev]), np.array([e.value for e in ev])


def smooth(y, n):
    if len(y) < 2 * n:
        return y
    return np.convolve(np.pad(y, (n // 2, n - 1 - n // 2), mode="edge"), np.ones(n) / n, "valid")


def training_figure(phase1, phase2, out, snapshot=None):
    panels = ((phase1, "episode/return", 1.0, "Phase 1: episode return", "return", None),
              (phase1, "episode/crash_rate", 100.0, "Phase 1: crash rate", "episodes [%]", (0, 5)),
              (phase2, "train/deployed_mse_rel", 1.0, "Phase 2: ‖ẑ − z‖² / Var(z)", "ratio", (0, None)))
    data = [scalars(d, tag) for d, tag, *_ in panels]
    if all(x is None for x in data):
        return None
    color = CONTROLLERS["policy"][1]
    fig, axes = new(ncols=3, size=(12.0, 3.6))
    for ax, xy, (d, _, scale, title, ylabel, ylim) in zip(axes, data, panels):
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        if snapshot and d == phase1:
            ax.axvline(snapshot, color=INK_2, ls="--", lw=1)
            left = xy is not None and snapshot > xy[0].max() / 2
            ax.annotate(f"Phase 2 starts from it {snapshot}", (snapshot, 0.5), xycoords=("data", "axes fraction"),
                        xytext=(-4 if left else 4, 0), textcoords="offset points", va="center",
                        ha="right" if left else "left", color=INK_2, fontsize=8)
        ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
        ax.set_xlabel("iteration", color=INK_2, fontsize=9)
        if xy is None:
            continue
        it, y = xy
        ax.plot(it, scale * y, color=color, lw=0.8, alpha=0.3)
        ax.plot(it, scale * smooth(y, max(1, len(y) // 50)), color=color, lw=2)
        if ylim:
            ax.set_ylim(*ylim)
    fig.tight_layout()
    fig.savefig(out / "training.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return out / "training.png"


def phase1_source(run, given):
    """Phase 1 run dir and the snapshot iteration Phase 2 started from (None: final model)."""
    import torch
    ck = Path(torch.load(run / "model.pt", map_location="cpu", weights_only=False)["cfg"].phase1_checkpoint)
    m = re.fullmatch(r"model_(\d+)\.pt", ck.name)
    return Path(given) if given else ck.parent, int(m.group(1)) if m else None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True, help="Phase 2 run dir (model.pt, eval/, TensorBoard log)")
    p.add_argument("--phase1", help="Phase 1 run dir (default: from the Phase 2 checkpoint)")
    p.add_argument("--eval", help="evaluation dir (default: <run>/eval)")
    p.add_argument("--onset-scenario", default="shuttle_under")
    p.add_argument("--out", help="output dir (default: <run>/result_analysis)")
    args = p.parse_args()
    run = Path(args.run)
    ev = Path(args.eval) if args.eval else run / "eval"
    out = Path(args.out) if args.out else run / "result_analysis"
    out.mkdir(parents=True, exist_ok=True)
    S = json.loads((ev / "summary.json").read_text())
    p1, snapshot = phase1_source(run, args.phase1)
    # a run dir can hold logs of several trainings: use the ones that made the checkpoints
    from .reward_curves import pick_logs   # here, not at the top: reward_curves imports this module
    log1, log2 = pick_logs(p1, run)
    for name, path in (
            ("tracking per scenario", scenario_figure(S, out)),
            ("tracking by wake strength", wake_figure(S, out)),
            ("wake encounters", encounter_figure(S, out)),
            (f"{args.onset_scenario} onsets", onset_figure(ev / "onset.npz", args.onset_scenario, out)),
            ("z ablation", ablation_figure(S, out)),
            ("training curves", training_figure(log1, log2, out, snapshot))):
        print(f"{name:26s} {path or 'skipped (inputs missing)'}")


if __name__ == "__main__":
    main()
