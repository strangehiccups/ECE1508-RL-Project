# ProxQuad: notes for Claude

Design, decisions and open [CONFIRM] items: `README.md`. This file: how to run things and
the results log. `runs/` is in git with checkpoints, TensorBoard logs and `done` markers only;
evaluations (`eval/`, `snapshot_eval/`) and videos are gitignored, and `main.ipynb`
regenerates the Phase 2 evaluation and the videos.

## Running (from `code/`)

The venv is `code/.venv` (`uv sync`); run through `uv` with `PYTHONPATH=$PWD`.

- Everything in order: `code/main.ipynb` (subprocess calls to the scripts below; a step is
  skipped when its output exists, `FORCE = True` redoes it; `QUICK = True` checks the
  pipeline in ~6 min, outputs in `runs/quick_*`)

- Train: `PYTHONPATH=$PWD uv run python -m ProxQuad.scripts.train_phase1 --log-dir runs/<name> [--iterations N] [--num-envs N]`
- Train Phase 2 (φ): `PYTHONPATH=$PWD uv run python -m ProxQuad.scripts.train_phase2 --phase1 runs/<phase1>/model.pt --log-dir runs/<name> [--iterations N]`
  The scenario mix (both phases) and all settings are in `configs/default.py`
  (`TopPathCfg.scenario_probs`, 0 = not used); no mix flags since 2026-11-28.
  Current models: `runs/phase1_default`, `runs/phase2_default` (made by `main.ipynb`).
  Phase 1 also keeps `model_<it>.pt` every `Phase1Cfg.snapshot_interval` (500) iterations;
  `main.ipynb`'s `PHASE1_SNAPSHOT` picks the one Phase 2 starts from (None = final
  `model.pt`). Pick by crashes first, tracking second: evaluate each snapshot with
  `evaluate --phase 1 --no-baseline --seed 0..3` (16 k episodes resolve ~0.01 %).
- Evaluate: `PYTHONPATH=$PWD uv run python -m ProxQuad.scripts.evaluate --checkpoint runs/<name>/model.pt [--phase 2] [--ablate-z] [--scenarios ...] [--no-downwash]`
  writes `runs/<name>/eval/` (summary.json, summary.csv, onset.npz, PNGs incl. `<scenario>_onset.png`).
  Metrics trimmed 2026-11-27 (README, "Evaluation"); log entries before that report
  metrics the code no longer computes. `scripts/stress.py` was removed the same day.
- Video: `PYTHONPATH=$PWD uv run python -m ProxQuad.scripts.view_episode --checkpoint runs/<name>/model.pt --scenario <s> --video out.mp4`
  (the live viewer without `--video` opens a window: give the user the command, don't leave it running)
- Report figures: `PYTHONPATH=$PWD uv run python -m ProxQuad.eval.make_figures --run runs/<phase2> [--phase1 runs/<phase1>]`
  writes `runs/<phase2>/result_analysis/` (needs the Phase 2 eval with `--ablate-z`)
- TensorBoard: `uv run tensorboard --logdir runs/<name>`

Scenarios (`envs/scenarios.py`, in `SCENARIOS` order): hover_over, pass_over,
approach_hover_leave, far, circle_same, circle_opposite, figure8_same, figure8_opposite,
shuttle_under. The training mix is `TopPathCfg.scenario_probs` (since 2026-11-28: all but
the figure-8s; before, `--with-circles` / `--with-figure8` flags picked mixes from
`scripts/train_phase1.py` and shuttle_under was in none). Evaluation and `view_episode
--scenario` cover all 9. Results
below that list 6 or 8 scenarios predate the figure-8s / the shuttle; re-evaluating a
checkpoint adds them (unseen). Adding the shuttle (2026-11-22) changed the random draws
per episode, so seed-0 episodes from then on differ from those in earlier tables.

## Results log

Evaluation conditions unless stated otherwise: default `EnvCfg` (training randomization,
downwash on), 4096 envs, all 6 scenarios equally likely, one 15 s episode each, seed 0,
deterministic policy (`act_mean`, z = μ(e_t)). Tracking errors over t ≥ 2 s (skips the
start transient from up to ±0.3 m initial offset); crash % and return over the whole
episode. Every controller flies the same episodes. `geometric` = Lee controller on the
nominal model (`top_controller` gains, no integral term). `evaluate.py`'s baseline:
plain geometric until 2026-11-22, `geometric+UDE` from 2026-11-22 to 2026-11-28 (README,
"Bottom baseline"), plain geometric again from 2026-11-29. `z=0` / `z=mean`: π with z
replaced, to test whether π uses z.

### 2026-11-21 · phase1_pilot (`runs/phase1_pilot`)

Training: default `Phase1Cfg`, 4 scenarios (hover_over, pass_over, approach_hover_leave
0.3 each, far 0.1), 1000 iterations × 4096 envs × 60 steps, about 15 min on the RTX 4070.
Crashes near 0 from iteration ~100. A transient wave of flips in approach_hover_leave
at iterations 115–160 cleared by 175. Return 1429 at the end (survival alone gives 1500).
σ fell from 0.20 to 0.018 and was still falling. Critic check: V(s₀) 92.8 against a
Monte Carlo return of 91.8.

Evaluation (position RMS in cm, mean over episodes, p95 in brackets; yaw RMS in degrees):

| scenario | policy | z=0 | z=mean | geometric | policy yaw | crashes |
|---|---|---|---|---|---|---|
| hover_over | 2.36 (4.38) | 5.37 | 4.99 | 35.3 | 7.5 | 0 (geometric 0.1 %) |
| pass_over | 1.09 (1.90) | 5.53 | 4.80 | 22.6 | 7.2 | 0 |
| approach_hover_leave | 1.78 (3.19) | 5.61 | 5.00 | 27.4 | 7.2 | 0 (geometric 0.2 %) |
| far | 0.42 (0.76) | 5.19 | 4.37 | 17.5 | 7.2 | 0 |
| circle_same (unseen) | 3.21 (5.19) | 6.40 | 5.88 | 34.8 | 7.2 | 0 |
| circle_opposite (unseen) | 2.43 (4.13) | 6.30 | 5.48 | 20.3 | 7.1 | 0 (geometric 0.1 %) |
| all | 1.89 (4.21) | 5.73 | 5.09 | 26.3 | 7.2 | 0 (geometric 0.1 %) |

Policy position RMS by wake strength (min rotor thrust ratio), all scenarios: no wake 1.24,
0.9–1 1.80, 0.8–0.9 2.30, 0.7–0.8 3.18, < 0.7 4.34 cm.

Findings:
- No crashes in any scenario, including the circles it never trained on. The reference
  there moves and is tilted, and the error is only 2.4–3.2 cm.
- The error grows with wake strength, from 1.2 cm out of the wake to 4.3 cm at more
  than 30 % thrust loss on one rotor.
- π relies on z. With z = 0 or z = mean z the error roughly triples (1.9 → 5.7 / 5.1 cm),
  even out of the wake (far: 0.4 → 4.4–5.2 cm). So μ encodes the drone's own randomized
  parameters and the gust, which π compensates without an integrator. This is the
  motivation for Phase 2's φ.
- Yaw: the policy settles at a heading offset of about 7° within about 4 s (geometric:
  0.1°). The attitude penalty 50·(3 − tr R) costs only about 0.75/s at 7° against 100/s of
  survival. It's a candidate for a reward change (a stronger or separate yaw term).
- The ~2° tilt seen with every controller is leaning against the constant gust (up to 4 %
  of weight, about 2.3°). It's physics, not a policy error.
- The geometric baseline is weak (17–35 cm). With no integral term, the gust and the mass
  mismatch leave a steady offset. A fairer baseline would turn `ki_pos` on.

### 2026-11-21 · phase1_circles (`runs/phase1_circles`)

Training: `--with-circles` (hover_over, pass_over, approach_hover_leave 0.2 each, far 0.1,
circle_same and circle_opposite 0.15 each), 2000 iterations, about 33 min, seed 0.
Crashes near 0 from iteration ~100, with only a few isolated crashes up to iteration ~250
and no wave like the pilot's. Return plateaued at about 1440–1450 from iteration ~1200.
σ ended at 0.014. The attitude penalty per episode was −2.4, against −12.3 for the pilot.

Evaluation (same conditions and units as above):

| scenario | policy | z=0 | z=mean | geometric | policy yaw | crashes | pilot (same episodes) |
|---|---|---|---|---|---|---|---|
| hover_over | 1.75 (3.51) | 4.13 | 3.68 | 35.3 | 1.9 | 0 | 2.36 |
| pass_over | 0.79 (1.47) | 4.44 | 3.55 | 22.6 | 1.9 | 0 | 1.09 |
| approach_hover_leave | 1.29 (2.50) | 4.27 | 3.57 | 27.4 | 1.9 | 0 | 1.78 |
| far | 0.21 (0.37) | 4.30 | 3.30 | 17.5 | 1.9 | 0 | 0.42 |
| circle_same | 2.13 (3.87) | 4.55 | 4.00 | 34.8 | 1.9 | 0 | 3.21 |
| circle_opposite | 1.16 (1.82) | 4.48 | 3.60 | 20.3 | 2.1 | 0 | 2.43 |
| all | 1.22 (2.85) | 4.36 | 3.61 | 26.3 | 1.9 | 0 | 1.89 |

Policy position RMS by wake strength, all scenarios: no wake 0.56, 0.9–1 0.88, 0.8–0.9
1.46, 0.7–0.8 2.30, < 0.7 3.37 cm (pilot: 1.24 / 1.80 / 2.30 / 3.18 / 4.34).

Findings:
- Better than the pilot in every scenario: −35 % position error overall, and −52 % on
  circle_opposite. Yaw is 1.9° instead of 7.2°. No crashes anywhere.
- Confound: 2000 against 1000 iterations, with only the final checkpoint kept. The control
  run `phase1_pilot2000` (below) separates the two: the circles help beyond longer training.
- π still relies on z: z=0 and z=mean give 4.4 and 3.6 cm against 1.2 cm.
- Crossings in circle_opposite (worst episode: a small fast circle, a crossing every
  ~2.7 s, thrust ratio down to 0.6) stay within 1–5 cm. With z=0 it's 10–18 cm, and
  ~20 cm for the geometric controller.
- To check (env, not policy): at t ≈ 0 the minimum rotor thrust ratio dips to ~0.07 for a
  few steps, with every controller. It looks like an aero-model initialization artifact at
  reset. Measured 2026-11-22 (1024 envs, geometric controller): only in scenarios that
  start in the wake (far: ratio 1.000 throughout). hover_over: mean min-rotor ratio 0.77
  at t = 0, 0.66 at step 1, back to 0.77 by step ~7 (28 ms); the worst env reaches 0 at
  steps 1–4 while its mean rotor speed drops from 419 to ~355 rad/s. Likely cause: the
  wake is instantaneous, so the bottom drone starts inside a fully developed wake; a
  lower rotor speed in the same inflow gives less thrust ratio (BEMT). Not fixed.

### 2026-11-21 · phase1_pilot2000 (`runs/phase1_pilot2000`): control for the circle run

Training: the pilot's config (original 4-scenario mix, no circles), but 2000 iterations
like the circle run, seed 0, about 33 min. No crashes after iteration 200. Return 1441 at
the end. Attitude penalty per episode −8.2 (circle run −2.4).

Policy position RMS in cm, all three runs on the same evaluation episodes:

| scenario | pilot (1000) | pilot2000 | circles (2000) |
|---|---|---|---|
| hover_over | 2.36 | 1.91 | 1.75 |
| pass_over | 1.09 | 0.88 | 0.79 |
| approach_hover_leave | 1.78 | 1.46 | 1.29 |
| far | 0.42 | 0.26 | 0.21 |
| circle_same | 3.21 | 2.78 | 2.13 |
| circle_opposite | 2.43 | 2.14 | 1.16 |
| all | 1.89 (p95 4.21) | 1.58 (p95 3.73) | 1.22 (p95 2.85) |
| yaw RMS, all [deg] | 7.2 | 5.9 | 1.9 |
| z=0 / z=mean, all | 5.73 / 5.09 | 4.95 / 4.52 | 4.36 / 3.61 |

Wake bins (all scenarios; none / 0.9–1 / 0.8–0.9 / 0.7–0.8 / < 0.7): pilot2000 1.06 / 1.56 /
1.92 / 2.75 / 3.98 cm; circles 0.56 / 0.88 / 1.46 / 2.30 / 3.37 cm.

Conclusions (one seed per run, so differences of ~10 % may be seed noise):
- Longer training alone, 1000 → 2000 iterations: −16 % position error overall (1.89 →
  1.58 cm), and yaw 7.2° → 5.9°.
- Adding circles at equal iterations: another −23 % (1.58 → 1.22 cm). It's largest on the
  circles themselves (circle_opposite −46 %, circle_same −24 %), but the original
  scenarios improve too (−8 to −20 %). Circle training costs no hover performance.
- Yaw: only the circle run holds the heading (1.9° against 5.9°). Longer training barely
  helps. The cause is not established. A yaw offset may hurt tracking on a moving, tilted
  reference more than it does in hover, which would make the reward penalize it indirectly.
- Every run uses z: the ablations stay at 3.6–5.7 cm.
- No crashes for any trained policy in any scenario.

### 2026-11-21 · figure-8 scenarios, no figure-8 training (`runs/<name>/eval_figure8`)

Existing checkpoints evaluated on the 4 moving-path scenarios only (`--scenarios circle_same
circle_opposite figure8_same figure8_opposite`, ~1000 episodes each, otherwise the usual
conditions). Neither model saw a figure-8 in training; the pilot never saw a moving path.

| scenario | circles (2000) | pilot (1000) | geometric | crashes |
|---|---|---|---|---|
| circle_same | 2.10 (3.88) | 3.24 (5.60) | 34.4 | 0 |
| circle_opposite | 1.16 (1.88) | 2.47 (4.43) | 20.7 | 0 (geometric 0.7 %) |
| figure8_same | 2.19 (4.00) | 3.13 (5.31) | 35.3 | 0 |
| figure8_opposite | 1.02 (1.60) | 2.04 (3.11) | 20.9 | 0 (geometric 0.3 %) |

Findings:
- Both models fly the figure-8s as well as the circles without training on them: same-
  direction ≈ circle_same, opposite slightly better than circle_opposite (cause not
  established; it is not less wake exposure, 43 % of steps in a wake vs 39 %). The varying curvature and the faster centre
  crossing (1.41 v) cost nothing measurable.
- Same wake-strength dependence as before (circles model, figure8_same: 1.2 cm at 0.9–1
  up to 3.8 cm below 0.7).
- Videos (`runs/videos/`, 30 s = two episodes): `policy_figure8_same.mp4`,
  `policy_figure8_opposite.mp4` (circles model), `geometric_figure8_*.mp4`.

### 2026-11-22 · phase2_circles (`runs/phase2_circles`): first φ training

Training: `train_phase2 --phase1 runs/phase1_circles/model.pt --with-circles` (μ, π
frozen from the circle run; same scenario mix), RMA method, 1000 iterations × 4096 envs ×
20 steps (82 M env steps), one Adam step per iteration, about 14 min. Log:
`runs/phase2_circles.log`.

| iteration | 0 | 100 | 200 | 400 | 600 | 800 | 1000 |
|---|---|---|---|---|---|---|---|
| MSE / Var(z) | 1.19 | 0.48 | 0.44 | 0.30 | 0.25 | 0.22 | 0.18 |

- Var(z) ≈ 71 (summed over the 8 dims). Deployed error (the held ẑ π flew on) equals the
  training MSE to 3 digits: the 2-step hold costs nothing measurable.
- No crashes at any point, also with the random initial φ. Return under ẑ ≈ 1440 once
  full episodes finish (iteration ~190), the same as Phase 1 with the true z. Return
  alone does not show tracking quality: that needs the evaluation.
- Not converged: MSE / Var(z) still falling (0.22 → 0.18 over the last 200 iterations).

Evaluation (`evaluate --phase 2 --ablate-z`, usual conditions, all 8 scenarios, ~510
episodes each; `policy` = π on ẑ at the deployment rates, `z=true` = the same π on
μ(e_t), i.e. phase1_circles; position RMS in cm, p95 in brackets; ‖ẑ − z‖² per step):

| scenario | policy (ẑ) | z=true | z=mean | z=0 | geometric | ‖ẑ − z‖² |
|---|---|---|---|---|---|---|
| hover_over | 1.81 (3.37) | 1.77 | 3.70 | 4.14 | 36.0 | 17.5 |
| pass_over | 0.85 (1.48) | 0.77 | 3.50 | 4.34 | 22.4 | 4.2 |
| approach_hover_leave | 1.38 (2.56) | 1.33 | 3.72 | 4.47 | 27.4 | 9.8 |
| far | 0.36 (0.64) | 0.21 | 3.28 | 4.20 | 17.5 | 1.2 |
| circle_same | 2.36 (3.99) | 2.10 | 3.98 | 4.53 | 34.5 | 20.6 |
| circle_opposite | 1.51 (2.55) | 1.15 | 3.69 | 4.60 | 20.7 | 11.7 |
| figure8_same (unseen) | 2.51 (3.92) | 2.14 | 3.98 | 4.46 | 36.1 | 26.7 |
| figure8_opposite (unseen) | 1.87 (2.95) | 1.02 | 3.51 | 4.38 | 20.6 | 23.5 |
| all | 1.57 (3.28) | 1.30 | 3.67 | 4.39 | 26.8 | 14.4 |

Wake bins, all scenarios (none / 0.9–1 / 0.8–0.9 / 0.7–0.8 / < 0.7): policy 1.11 / 1.44 /
1.81 / 2.49 / 3.39 cm; z=true 0.62 / 0.93 / 1.48 / 2.33 / 3.43 cm.

Findings:
- φ closes 89 % of the gap between z=mean and the true z (3.67 → 1.57 cm, against 1.30).
  No crashes for any learned controller; return 1443 against 1450.
- The remaining gap is largest OUT of the wake (none: 1.11 against 0.62 cm; far: 0.36
  against 0.21) and gone in the strongest wake (< 0.7: 3.39 against 3.43). Suggests φ
  recovers the downwash part of z but less of the episode constants (mass, motors, CoM,
  gust), which a 0.5 s window shows only weakly: the case for the GRU memory (README
  "Planned"). Not yet tested (e.g. per-component ẑ error).
- Largest gap and ẑ error on the unseen figure8_opposite (1.87 against 1.02 cm, 23.5).
- Training was not converged (MSE / Var(z) still falling), so a longer run may narrow
  the gap; the out-of-wake gap points at the window length, not only training time.
- Videos (`runs/videos/`, 30 s, seed 0): `RMA_circles_same/opposite.mp4`,
  `RMA_figure8_same/opposite.mp4` (this model), `policy_circles_same.mp4` (phase1_circles,
  true z), `geometric_circles_same.mp4`.

### 2026-11-22 · phase2_circles_3000 (`runs/phase2_circles_3000`): longer φ training

Same as phase2_circles but 3000 iterations (246 M env steps, ~45 min with other jobs on
the GPU). MSE / Var(z): 0.272 (500), 0.180 (1000), 0.153 (1500), 0.137 (2000), 0.138
(2500), 0.136 (3000): converged by ~2000. No crashes.

Evaluation (`evaluate --phase 2 --ablate-z`, 4096 envs, all 8 scenarios; baseline now
geometric+UDE, default T = 0.1 / 0.05 s; position RMS cm):

| scenario | ẑ, 3000 its | ẑ, 1000 its | z=true | geometric+UDE | ‖ẑ − z‖² (3000 / 1000) |
|---|---|---|---|---|---|
| hover_over | 1.79 | 1.81 | 1.77 | 2.45 | 13.9 / 17.5 |
| pass_over | 0.79 | 0.85 | 0.77 | 1.28 | 3.0 / 4.2 |
| approach_hover_leave | 1.34 | 1.38 | 1.33 | 1.84 | 7.4 / 9.8 |
| far | 0.25 | 0.36 | 0.21 | 0.15 | 0.7 / 1.2 |
| circle_same | 2.20 | 2.36 | 2.10 | 2.51 | 15.8 / 20.6 |
| circle_opposite | 1.20 | 1.51 | 1.15 | 1.76 | 5.3 / 11.7 |
| figure8_same (unseen) | 2.27 | 2.51 | 2.14 | 2.79 | 19.1 / 26.7 |
| figure8_opposite (unseen) | 1.24 | 1.87 | 1.02 | 1.60 | 8.1 / 23.5 |
| all (p95) | 1.38 (3.05) | 1.57 (3.28) | 1.30 (3.00) | 1.79 (3.90) | 9.1 / 14.4 |

Wake bins, all (none / 0.9–1 / 0.8–0.9 / 0.7–0.8 / < 0.7): ẑ 0.75 / 1.09 / 1.61 / 2.36 /
3.30; z=true 0.62 / 0.93 / 1.48 / 2.33 / 3.43; geometric+UDE 0.83 / 1.57 / 1.94 / 3.34 /
5.08 cm.

Findings:
- φ now closes 97 % of the gap between z=mean and the true z (1000 its: 89 %).
- The out-of-wake gap was mostly training time, not the 0.5 s window: 1.11 → 0.75 cm
  against 0.62 with the true z. The largest remaining gap is figure8_opposite (unseen).
- π on ẑ beats geometric+UDE in every scenario except far (0.25 against 0.15) and in
  every wake bin; the margin grows with wake strength (3.30 against 5.08 cm below 0.7).
- No crashes for any controller.

### 2026-11-22 · geometric + UDE baseline (no training)

`RobustGeometricController` on the bottom drone, nominal ranges, all 8 scenarios, 1024
envs, seed 0 (position RMS in cm):

| controller | crash | all (p95) | hover_over | far | circle_same | circle_opp | figure8_same | figure8_opp |
|---|---|---|---|---|---|---|---|---|
| geometric (plain) | 0.10 % | 26.3 (54.6) | 34.1 | 17.9 | 34.4 | 20.6 | 34.8 | 20.4 |
| UDE T = 0.1 / 0.05 s (default) | 0 | 1.74 (3.8) | 2.3 | 0.1 | 2.4 | 1.8 | 2.6 | 1.7 |
| UDE T = 0.05 / 0.03 s | 0 | 1.46 (3.3) | 1.9 | 0.1 | 2.2 | 1.5 | 2.3 | 1.4 |
| UDE T = 0.2 / 0.1 s | 0 | 2.38 (4.9) | 2.7 | 0.2 | 3.0 | 2.7 | 3.2 | 2.6 |

- The UDE baseline is as good as the learned policy: 1.74 / 1.46 cm against 1.57 (π on
  ẑ) and 1.30 (π on true z) in the phase2_circles evaluation (4096 envs; same scenarios
  and seed, different env count). Out of the wake it is far better (0.1 against 0.36 /
  0.21 cm): it cancels constant disturbances exactly, π has no integrator.
- Faster filters track better here, but the sim has no sensor noise; on hardware a fast
  UDE filter amplifies noise. φ also sees the true state, so the comparison is fair in
  sim, but the time constant should be chosen with noise in mind.

### 2026-11-22 · out-of-range survival (phase2_circles, geometric+UDE, plain geometric)

2048 envs, all 8 scenarios equally likely, seed 0, one 15 s episode each; one condition
changed at a time. Randomization ×s widens each range around its centre (mass, inertia
xy / z, motor factor) and scales CoM offset and gust by s. Wake gain = `WakeCfg.speed_gain`
(trained 0.8–2.0). Gap = `TopPathCfg.dz` (trained 0.5–2.0 m; the collision ellipsoid is
0.35 m tall; 0.38–0.45 needs `start_clearance` 1.05). Scripts: scratchpad `ood.py` /
`ood_ude.py`; logs `runs/phase2_circles_ood*.log`, JSON `runs/phase2_circles/ood*.json`.
Survival % (position RMS cm); 1 episode = 0.05 %:

| condition | π on ẑ | π on true z | geometric+UDE | geometric |
|---|---|---|---|---|
| nominal | 100 (1.56) | 100 (1.29) | 100 (1.75) | 99.85 (26.3) |
| randomization ×1.5 | 100 (2.17) | 100 (1.54) | 100 (1.91) | 99.41 (33.4) |
| randomization ×2 | 100 (3.42) | 99.90 (2.13) | 100 (2.57) | 98.83 (41.5) |
| wake gain 2.0–2.5 | 100 (2.23) | 100 (2.06) | 100 (3.73) | 99.95 (37.8) |
| wake gain 2.5–3.0 | 100 (2.70) | 100 (2.58) | 99.95 (6.77) | 99.56 (46.0) |
| gap 0.45–0.5 m | 99.95 (1.69) | 99.95 (1.44) | 99.90 (2.02) | 94.29 (28.2) |
| gap 0.38–0.45 m | 99.22 (1.70) | 99.17 (1.45) | 99.51 (2.06) | 87.16 (28.5) |

Findings:
- Survival holds for both learned controllers and geometric+UDE in every condition
  (≥ 99.2 %); all crashes except 2 episodes are collisions. Differences below ~0.2 %
  are a few episodes.
- Wider randomization hurts φ most: ×2 doubles its error (1.56 → 3.42 cm) against
  1.29 → 2.13 with the true z and 1.75 → 2.57 for the UDE. φ extrapolates parameter
  identification worse than a model-free estimator.
- A stronger wake hurts the UDE most: 1.75 → 6.77 cm at gain 2.5–3.0, against
  1.56 → 2.70 for π on ẑ. Likely because the UDE only reacts (0.1 s filter), while π
  sees the top drone's state directly and can act before the sag builds up (not tested).
- Smaller gaps: collisions in all controllers, mostly on the opposite-direction paths
  (crossings); the learned and UDE controllers lose 0.5–0.8 % at 0.38–0.45 m, the plain
  geometric controller (20–35 cm tracking error) 13 %.

### 2026-11-22 · out-of-range survival, phase2_circles_3000

Same setup as the table above (2048 envs, 8 scenarios, seed 0), with the 3000-iteration
φ. Randomization ×3 was dropped: independent xy / z inertia factors stay physically valid
(Izz ≤ Ixx + Iyy at every range corner) only up to ×2.08. Script: scratchpad `ood2.py`;
log `runs/phase2_circles_3000_ood.log`, JSON `runs/phase2_circles_3000/ood.json`.
Survival % (position RMS cm):

| condition | π on ẑ | π on true z | geometric+UDE | geometric |
|---|---|---|---|---|
| nominal | 100 (1.36) | 100 (1.29) | 100 (1.75) | 99.85 (26.3) |
| randomization ×2 | 100 (2.99) | 99.90 (2.13) | 100 (2.57) | 98.83 (41.5) |
| wake gain 2.5–3.0 | 100 (2.54) | 100 (2.58) | 99.95 (6.77) | 99.56 (46.0) |
| gap 0.38–0.45 m | 99.22 (1.51) | 99.17 (1.45) | 99.51 (2.06) | 87.16 (28.5) |

- Longer training helps out of range too (1000 → 3000 its: ×2 3.42 → 2.99, gain
  2.70 → 2.54, gap 1.70 → 1.51 cm); survival unchanged.
- Under wider randomization φ still trails the UDE (2.99 against 2.57 cm); under the
  strong wake π on ẑ matches the true z (2.54 / 2.58) and stays far ahead of the UDE (6.77).
- Small-gap survival is identical to the 1000-iteration φ (99.22 %) and close to the true
  z: suggests geometry (crossings within 3–10 cm of the ellipsoid) rather than estimation
  (episodes not compared one by one).
- Videos (`runs/videos/`, 15 s, one episode, seed 0): `RMA_circles_same/opposite.mp4`
  (this model), `robust_geometric_circles_same/opposite.mp4` (geometric+UDE).

### 2026-11-22 · evaluation cost vs env count

phase2_circles_3000 (π on ẑ) and geometric+UDE, one 15 s rollout each, all 8 scenarios:
512 envs 51 / 57 s, 1024 51 / 56 s, 2048 55 / 57 s, 4096 65 / 59 s. The loop is bound by
the 3750 sequential steps (kernel launches), not by the env count, so fewer envs save
almost nothing. Per-episode SD of the paired difference (UDE − π) in position RMS:
0.12 (far) to 1.39 cm (hover_over); the mean differences are 0.3–0.65 cm, so ~60 episodes
per scenario resolve means, but crash rates of 0.5–1 % need the large counts (2048 envs:
1 episode = 0.05 %). Stress default stays 2048.

### 2026-11-22 · new metrics and the shuttle scenario, phase2_circles_3000 (`eval_metrics`)

`evaluate --phase 2`, 4096 envs, all 9 scenarios (~455 episodes each), seed 0 (new episode
draws, see above). Output `runs/phase2_circles_3000/eval_metrics/`; shuttle without
downwash `eval_shuttle_nodw/`. Position RMS cm (crashes 0 everywhere); encounter metrics
over all scenarios: onset / exit peak = p95 over encounters of the max error within 1 s
after the wake's onset / exit; lead = collective's 50 %-rise time before the thrust
loss's (negative: after):

| scenario | π on ẑ | z=true | geometric+UDE |
|---|---|---|---|
| hover_over | 1.78 | 1.76 | 2.44 |
| pass_over | 0.77 | 0.76 | 1.25 |
| approach_hover_leave | 1.37 | 1.34 | 1.92 |
| far | 0.25 | 0.21 | 0.14 |
| circle_same | 2.18 | 2.10 | 2.56 |
| circle_opposite | 1.21 | 1.15 | 1.76 |
| figure8_same (unseen) | 2.29 | 2.20 | 2.75 |
| figure8_opposite (unseen) | 1.23 | 1.01 | 1.62 |
| shuttle_under (unseen) | 1.71 | 1.32 | 2.30 |
| shuttle_under, no downwash | 1.37 | 0.86 | 1.11 |
| all | 1.42 | 1.32 | 1.86 |
| onset peak p95 [cm] | 3.9 | 4.3 | 6.2 |
| exit peak p95 [cm] | 3.7 | 3.3 | 5.0 |
| recovery [s] | 0.75 | 0.29 | 1.36 |
| lead [ms] | −24 | −20 | −80 |
| margin p5 | 0.59 | 0.59 | 0.62 |

Findings:
- The shuttle separates the controllers most: the wake costs the UDE +1.19 cm (1.11 →
  2.30) against +0.46 for π on the true z (0.86 → 1.32). π on ẑ without downwash (1.37)
  is not a clean control: φ never saw a drone overhead without a wake.
- Onset-aligned averages (`shuttle_under_onset.png`): the UDE's collective rises ~60 ms
  later than π's and it sags 3 cm on average; π holds z within 0.3 cm. π does not
  anticipate (its collective also follows the loss, by ~20 ms) but responds faster: the
  "acts before the sag" hypothesis is not supported, "reacts faster" is.
- Leads are unreliable where onsets are rare (hover_over +352 ms, circle_same: the wake is
  present from the start, onsets come only from sway); trust pass_over, approach, the
  opposite-direction paths and the shuttle.
- margin p5 hardly separates the controllers (the UDE sags away from the top drone, which
  increases its margin): geometry dominates.

### 2026-11-22 · stress tests, phase2_circles_3000 (`runs/phase2_circles_3000/stress/`)

`stress.py`, 2048 envs, all 9 scenarios, seed 0; UDE at T = 0.03/0.02,
0.05/0.03, 0.1/0.05, 0.2/0.1 s, "UDE best" = lowest position RMS per condition (T in
brackets). Survival % (position RMS cm, p95); onset peak p95 over encounters [cm]:

| condition | π on ẑ | z=true | UDE best | onset p95 π / UDE best |
|---|---|---|---|---|
| nominal | 100 (1.43, 3.05) | 100 (1.33, 3.00) | 100 (1.59, 3.43) (0.05/0.03) | 4.0 / 4.5 |
| randomization ×2 | 99.95 (3.06, 6.78) | 100 (2.17, 5.25) | 100 (2.47, 7.18) (0.03/0.02) | 8.1 / 10.0 |
| wake gain 2.5–3 | 100 (2.59, 5.86) | 100 (2.64, 6.19) | 100 (6.12, 23.0) (0.03/0.02) | 6.6 / 17.5 |
| gap 0.38–0.45 m | 99.07 (1.57, 3.64) | 99.02 (1.49, 3.72) | 99.32 (1.89, 4.29) (0.03/0.02) | 4.5 / 5.2 |
| combined | 100 (3.28, 7.63) | 99.90 (2.97, 7.30) | 99.85 (7.70, 29.8) (0.03/0.02) | 8.1 / 23.9 |

Shuttle only (position RMS cm, π on ẑ / z=true / UDE best): nominal 1.71 / 1.34 / 1.99,
×2 3.30 / 2.11 / 2.62, wake gain 2.52 / 2.37 / 4.93, gap 1.80 / 1.41 / 2.06, combined
3.12 / 2.55 / 5.79.

Findings:
- The best UDE filter is the fastest (0.03/0.02) in every stressed condition; even so it
  trails π in all but randomization ×2 (2.47 against 3.06 cm, where π on the true z gets
  2.17: φ's identification extrapolates worst there, as before).
- Strong wakes separate them most: wake gain 2.5–3 2.4× the error (p95 3.9×), combined
  2.3× (p95 3.9×; onset peak p95 8.1 against 23.9 cm). Survival stays ≥ 99 % for all.
- The gap condition is collision-limited for every controller (margin p5 0.07–0.11,
  ~1 % lost).

### 2026-11-22 · controller comparison report

`docs/controller_comparison_phase2_circles_3000.md` (figures and `make_figures.py` in
`docs/figures/phase2_circles_3000/`): π on ẑ, π on true z, z = 0 / z = mean, geometric+UDE
and plain geometric on all 9 scenarios (4096 envs, `runs/phase2_circles_3000/eval_report/`),
the shuttle without downwash (`eval_report_shuttle_nodw/`), the stress tests above, an
onset-aligned shuttle run (4096 envs, 11.8 k onsets: command lead −28 / −28 / −88 ms, mean
height sag 0.28 / 0.07 / 2.95 cm for π on ẑ / true z / UDE) and batch-1 CPU latency (π
0.04 ms, φ 0.22 ms median on the i5-10600K, TorchScript, one thread). Numbers identical to
the `eval_metrics` run (same code and seed).

Next candidates: a yaw term in the reward (if yaw matters on hardware), the reset-time
thrust-ratio dip in the aero model, an integral term for the geometric baseline, and more
seeds before drawing finer conclusions. Then Phase 2 (φ), with the circle model as the
Phase 1 teacher.

### 2026-11-27 · back to 100 Hz / 50 Hz, runs cleared

Every result above ran at 250 Hz (policy) / 125 Hz (φ). Their checkpoints are gone (`runs/`
cleared 2026-11-27; it held only dev_RMA's hifi runs by then), so the submission models
must be retrained. Config changes: README, "Rates".

Seconds per training iteration, RTX 4070 (Phase 1 at equal simulated time per iteration):

| | 250 / 125 Hz | 100 / 50 Hz, 4096 envs | 100 Hz, 8192 envs × 12 steps |
|---|---|---|---|
| Phase 1 | 1.00 (60 steps) | 0.44 (24 steps) | 0.30 |
| Phase 2 (20 steps) | 0.80 | 0.42 | – |

geometric+UDE at 100 Hz (2048 envs, all 9 scenarios, seed 0; position RMS cm, 0 crashes):
hover_over 2.52, pass_over 1.31, approach_hover_leave 1.88, far 0.12, circle_same 2.93,
circle_opposite 2.09, figure8_same 2.90, figure8_opposite 1.89, shuttle_under 2.72, all
2.04 (p95 4.13); onset peak p95 6.54 cm. At 250 Hz (4096 envs, other draws): all 1.86,
shuttle 2.30. One 15 s evaluation rollout takes 34 s.

### 2026-11-27 · phase1_circles + phase2_circles at 100 / 50 Hz (`main.ipynb`, full run)

Training (notebook defaults): Phase 1 `--with-circles`, 1500 iterations × 4096 envs × 24
steps (147 M samples), 21 min; Phase 2 2000 iterations × 20 steps, 26 min. Both ~2× the
idle-GPU time: a MARL job (`Stage1-Bi-rmappo…`) shared the GPU. Phase 1: no crashes from
iteration ~100, return ~1430 at the end and still creeping up. Phase 2 MSE / Var(z): 0.45
(250), 0.25 (1000), 0.227 (1500), 0.196 (2000), still falling (250 Hz, 3000 its: 0.136);
deployed error = training error (50 Hz hold costs nothing). Total notebook 55 min.

Evaluation (4096 envs, hover_over / pass_over / circle_opposite / shuttle_under, seed 0;
`runs/phase2_circles/eval/`, figures `docs/figures/phase2_circles/`). Position RMS cm;
in brackets the 250 Hz eval_metrics run (phase2_circles_3000, other draws):

| scenario | π on ẑ | π on true z | z = mean | z = 0 | geometric+UDE | ‖ẑ − z‖² |
|---|---|---|---|---|---|---|
| hover_over | 2.23 (1.78) | 2.26 (1.76) | 5.06 | 6.02 | 2.48 (2.44) | 9.8 |
| pass_over | 1.07 (0.77) | 1.06 (0.76) | 4.50 | 5.93 | 1.29 (1.25) | 3.8 |
| circle_opposite | 1.92 (1.21) | 1.70 (1.15) | 4.83 | 6.50 | 2.08 (1.76) | 7.2 |
| shuttle_under (unseen) | 2.85 (1.71) | 1.70 (1.32) | 4.54 | 5.98 | 2.69 (2.30) | 20.4 |
| all | 2.02 | 1.68 | 4.73 | 6.10 | 2.14 | 10.4 |
| crash % | 0.76 | 0.54 | 1.00 | 0.49 | 0 | |
| onset peak p95 [cm] | 6.07 | 5.52 | 9.20 | 11.41 | 6.52 | |
| recovery [s] (recovered) | 1.65 (59 %) | 0.83 (84 %) | 2.08 (5 %) | 2.71 (1 %) | 1.58 (33 %) | |

Wake bins, all (none / 0.9–1 / 0.8–0.9 / 0.7–0.8 / < 0.7): π on ẑ 1.78 / 2.30 / 2.01 / 2.79 /
3.90; true z 1.20 / 1.44 / 1.78 / 2.67 / 4.09; UDE 1.54 / 2.26 / 2.09 / 3.38 / 5.73 cm.

Findings:
- Crashes are back (250 Hz models: none): flips in 0.5–0.8 % of episodes for π on either
  z, most in hover_over (1.6 % on ẑ). All 53 happen at t = 0.4–1.9 s, i.e. while
  recovering from the randomized start state, many out of the wake: a Phase 1 issue, not
  φ or the downwash. None in steady flight.
- Tracking is 25–50 % worse than the 250 Hz models in every scenario (true z: 1.70 vs
  1.15 cm on circle_opposite). Confounded: 100 Hz, and 3.3× fewer Phase 1 samples (0.75×
  the simulated time) than phase1_circles' 2000 iterations at 250 Hz; Phase 2 also less
  converged.
- φ closes 89 % of the z = mean → true z gap overall, but generalizes badly to the unseen
  shuttle: ‖ẑ − z‖² 20.4, position RMS 2.85 cm, worse than the UDE (2.69). The gap is out
  of the wake (none bin 2.97 vs 1.04 cm with the true z): the fast shuttle motion in φ's
  history is misread. In wake onsets π still holds height (sag ~0.3 cm vs ~3 cm for the
  UDE, `shuttle_under_onset.png`).
- π on ẑ still beats the UDE on hover_over, pass_over and circle_opposite, in onset peak
  and in every wake bin except "none"; the margin grows with wake strength (< 0.7: 3.90 vs
  5.73 cm).

### 2026-11-27 · which start factors go with the crashes (phase2_circles)

Scratchpad script `crash_factors.py`: 16 seeds × 4096 starts, the 4 eval scenarios, first
4 s; π on ẑ 437 crashes (0.67 %), true z 348 (0.53 %), 98 % flips, at 0.3–2.5 s (median
1.0 / 0.8 s). Paired: 233 both, 204 ẑ only, 115 true z only.

Ranking (single-factor AUC; logistic regression odds ratio per SD, ẑ / true z):
- start height offset p − p_ref (AUC 0.79 / 0.76, OR 4.2 / 3.5): crash % by quintile
  0.20 0.18 0.15 0.51 2.29 (ẑ). Interaction with the wake: 0.2–0.3 m above the reference
  inside the wake 4.96 / 3.35 %, out of the wake 0.68 / 0.66 %; below or near it 0.1–0.3 %.
- lateral start offset (OR 1.8 / 2.4) and lateral start velocity (OR 1.3 / 1.5). Starts
  > 0.1 m above and > 0.25 m sideways (15 % of starts) give half of all crashes.
- starting in the wake: min rotor thrust ratio at t = 0 (OR 0.37 / 0.51 per SD up), top
  drone horizontally close; scenarios hover_over and shuttle_under (OR 2.7–5 vs pass_over).
- ẑ only: mass ratio (OR 1.40), mean motor factor (0.81), wake gain (1.29): episode
  constants φ cannot read from the zero-padded history at the start. Roll/pitch inertia
  (1.23 / 1.28) in both.
- no effect: CoM offset, gusts, motor imbalance, yaw inertia, airframe drag.
Crash dynamics: max tilt in the first 0.3 s ~15–22°, a ~1.5 Hz roll/pitch oscillation,
tilt > 20° to crash ~0.4–0.5 s, motors saturated 11–20 % of the last 0.2 s.

### 2026-11-27 · wake ramp + filled φ histories (env change; models not retrained yet)

Check (2048 envs, hover_over, geometric+UDE): without the ramp, first step 8.7 % of envs
have a rotor below 0.2 thrust ratio, worst 0.000; mean min-rotor ratio 0.77 → 0.65 → 0.74
over steps 0–2. With `wake_ramp_s` 0.5: 1.000 at t = 0, 0.98 at 0.1 s, 0.90 at 0.25 s, 0.79
at 0.5 s; worst over the first 0.1 s 0.96, none below 0.2 in the first second. History
right after a reset: all 50 slots = [proprio_0, hover]; step 0 pushes a_0.

The current phase2_circles models in the new env (crash_factors.py, 4 seeds × 4096, first
4 s; φ was trained on zero-padded histories): π on ẑ 0.38 % (was 0.67 %), true z 0.31 %
(0.53 %); hover_over 0.56 / 0.39 % (1.26 / 0.92 %); ẑ-only crashes 0.16 % of episodes
(0.31 %). Still led by starts above the reference (top quintile 1.2 / 0.9 %).

### 2026-11-27 · wake ramp dropped; top drone starts 2 m above (models not retrained yet)

User: the wake ramp is unphysical, removed. Instead `ScenarioCfg.top_start_gap` = 2.0: the
top drone starts at least 2 m above the bottom drone's reference and flies down to its own
reference; bottom start offsets unchanged; history fill kept.

Check (geometric+UDE): hover_over 2048 envs: gap 2.000 m at t = 0; top settles within 5 cm
in 1.58 s median (p95 1.83), overshoot ≤ 0.1 cm, peak descent 0.71 m/s. Mean min-rotor
ratio 0.81 at t = 0, 0.78 once held (the wake barely decays over 2 m); first step 3.8 % of
envs below 0.2 (8.7 % with the old start), worst 0.000; 4.3 % below 0.2 at some point in
4 s. All 9 scenarios, 15 s: 0 crashes, 2.04 cm (unchanged).

Current phase2_circles models on the new start (crash_factors.py, 4 seeds): π on ẑ 1.59 %,
true z 0.96 % (old start 0.67 / 0.53 %), pass_over too (0.64 / 0.34 %): π sees the top
drone's state and never saw it descend at the start, so this says nothing about retrained
models. Start height offset still leads (top quintile 5.65 / 3.48 %).

### 2026-11-27 · top drone starts 2.5 m to the side instead (models not retrained yet)

User: drop the 2 m vertical start; start the top drone at its reference height, ≥ 2.5 m
sideways from the bottom drone (`ScenarioCfg.top_start_dxy`), flying in to its unchanged
reference. History fill kept.

Check (geometric+UDE): all 9 scenarios start with dxy ≥ 2.50 m, 0 % in the wake at t = 0,
0 % with a rotor below 0.2 over the first 4 steps. hover_over (2048 envs): top starts 2.06 m
from its reference, peak 2.04 m/s, peak tilt 25°, no overshoot, within 5 cm after 2.72 s
(p95 2.85); the bottom drone enters the wake at 0.84 s (p5 0.74), mean min-rotor ratio 1.00
(0.5 s), 0.90 (1 s), 0.79 (1.5 s). All 9 scenarios, 15 s: 0 crashes, 2.03 cm; encounters
unchanged (hover_over's arrival is before the 2 s settle time).

Current phase2_circles models on this start (crash_factors.py, 4 seeds × 4096, first 4 s):
π on ẑ 0.20 % (old start 0.67 %), true z 0.16 % (0.53 %); hover_over 0.02 / 0.00 %
(1.26 / 0.92 %); ẑ-only 10 episodes. Remaining crashes on the moving paths
(circle_opposite 0.42 / 0.37 %, shuttle_under 0.26 / 0.24 %), led by the lateral start
offset (AUC 0.81), no longer by the wake.

### 2026-11-28 · phase1_circles + phase2_circles retrained, 3000 + 3000 iterations (`main.ipynb`)

New env: top drone starts ≥ 2.5 m to the side, φ histories filled at reset; 100 / 50 Hz;
`--with-circles`. 93 min in total (GPU shared with the user's MARL jobs, ~2× idle time):
Phase 1 45 min, return 1437 (1000) → 1451 (1500) → 1460 (2950), no training crashes after
~100; Phase 2 40 min, MSE / Var(z) 2.26 (0) → 0.30 (500) → 0.22 (1000) → 0.17 (1500) →
0.156 (2000) → 0.140 (2950), deployed = training error.

Evaluation (4096 envs, 4 scenarios, seed 0). Position RMS cm; in brackets the previous
100 Hz run (1500 / 2000 its, old start):

| scenario | π on ẑ | π on true z | z = mean | z = 0 | geometric+UDE | ‖ẑ − z‖² |
|---|---|---|---|---|---|---|
| hover_over | 1.34 (2.23) | 1.36 (2.26) | 3.02 | 3.68 | 2.46 | 12.5 |
| pass_over | 0.62 (1.07) | 0.61 (1.06) | 2.55 | 3.38 | 1.29 | 3.8 |
| circle_opposite | 1.03 (1.92) | 0.95 (1.70) | 2.81 | 3.83 | 2.08 | 5.9 |
| shuttle_under (unseen) | 1.51 (2.85) | 1.01 (1.70) | 2.73 | 3.60 | 2.68 | 22.3 |
| all | 1.13 (2.02) | 0.99 (1.68) | 2.78 | 3.62 | 2.14 | 11.2 |
| crash % | 0.37 (0.76) | 0.34 (0.54) | 0.17 | 0.12 | 0 | |
| onset peak p95 [cm] | 3.71 (6.07) | 3.62 (5.52) | 6.15 | 8.16 | 6.52 | |
| recovery [s] (recovered) | 0.71 (91 %) | 0.21 (96 %) | 1.78 (18 %) | 2.10 (12 %) | 1.53 (32 %) | |

Wake bins, all (none / 0.9–1 / 0.8–0.9 / 0.7–0.8 / < 0.7): π on ẑ 0.92 / 1.22 / 1.15 / 1.64 /
2.29; true z 0.64 / 0.79 / 1.08 / 1.66 / 2.40; UDE 1.54 / 2.25 / 2.09 / 3.36 / 5.62 cm.

Findings:
- Tracking roughly halved against the previous 100 Hz run, and better than the 250 Hz
  phase2_circles_3000 models in all four scenarios (ẑ: hover 1.78, pass 0.77, circle_opp
  1.21, shuttle 1.71 cm there; other episode draws). π on ẑ beats the UDE in every
  scenario (shuttle 1.51 vs 2.68), every wake bin and per encounter (onset peak p95 3.7 vs
  6.5 cm, recovery 0.71 vs 1.53 s). φ closes 92 % of the z = mean → true z gap.
- Crashes halved; none in hover_over and pass_over (was 1.6 / 0.1 %). Left:
  circle_opposite 0.4 %, shuttle_under 1.0–1.1 % (unseen). crash_factors.py (4 seeds ×
  4096, first 4 s): ẑ 0.27 %, true z 0.18 %, all before 1.5 s, led by the lateral start
  offset (AUC 0.8; top quintile 0.88 / 0.52 %), not the wake. Flips start with an
  aggressive correction (max tilt in the first 0.3 s ~44°), then a 2.3 Hz oscillation
  with the motors saturated ~40 % of the last 0.2 s. π with z withheld crashes less
  (0.12–0.17 %).
- φ still generalizes worst to the unseen shuttle (‖ẑ − z‖² 22 vs 4–13; 1.51 vs 1.01 cm with
  the true z). In wake onsets π holds height within ~0.2 cm, the UDE sags ~3 cm.

### 2026-11-28 · phase1_default + phase2_default, 3000 + 3000 iterations (`main.ipynb`)

Changes against the previous run: shuttle_under in the training mix (hover / pass /
approach 0.175, far 0.1, circle_same / circle_opposite / shuttle 0.125, figure-8s 0; set
in `TopPathCfg.scenario_probs`), `RewardCfg.att` 50 → 250. 68 min on an idle GPU:
Phase 1 38 min, return 1367 (1000) → 1403 (1500) → 1423 (2000) → 1429 (2500) (not
comparable with earlier returns, att weight changed); Phase 2 26 min, MSE / Var(z) 1.73 (0)
→ 0.34 (500) → 0.25 (1000) → 0.20 (1500) → 0.18 (2000) → 0.154 (2950).

Evaluation (4096 envs, 4 scenarios, seed 0). Position RMS cm; in brackets the previous
run (phase2_circles, 2026-11-28):

| scenario | π on ẑ | π on true z | z = mean | z = 0 | geometric+UDE | ‖ẑ − z‖² |
|---|---|---|---|---|---|---|
| hover_over | 1.57 (1.34) | 1.68 (1.36) | 3.88 | 5.31 | 2.46 | 12.6 (12.5) |
| pass_over | 0.84 (0.62) | 0.86 (0.61) | 3.37 | 4.20 | 1.29 | 4.1 (3.8) |
| circle_opposite | 1.39 (1.03) | 1.31 (0.95) | 3.62 | 4.59 | 2.08 | 6.9 (5.9) |
| shuttle_under (now trained) | 1.19 (1.51) | 1.09 (1.01) | 3.44 | 4.42 | 2.68 | 9.0 (22.3) |
| all | 1.25 (1.13) | 1.24 (0.99) | 3.58 | 4.64 | 2.14 | 8.2 (11.2) |
| crash % | 2.1 (0.37) | 2.2 (0.34) | 2.2 | 1.9 | 0 | |
| onset peak p95 [cm] | 3.56 (3.71) | 3.70 (3.62) | 7.04 | 8.76 | 6.52 | |
| recovery [s] (recovered) | 0.69 (89 %) | 0.38 (93 %) | 2.18 (9 %) | 2.54 (2 %) | 1.53 (32 %) | |

Crash % of π on ẑ per scenario: hover 0.7, pass 2.0, circle_opposite 2.6, shuttle 3.4.
Wake bins, all (none / 0.9–1 / 0.8–0.9 / 0.7–0.8 / < 0.7): π on ẑ 1.08 / 1.10 / 1.25 / 1.81 /
2.63; true z 0.97 / 0.97 / 1.29 / 1.92 / 2.88; UDE 1.54 / 2.25 / 2.09 / 3.36 / 5.62 cm.

Findings:
- Crashes up ~6× (0.37 → 2.1 %), now in every scenario, the same with ẑ, true z, z = mean
  and z = 0, so not a φ problem. crash_factors.py (2 seeds × 4096, first 4 s): ẑ 2.09 %,
  true z 2.06 %, crashes at 0.2–1.8 s (median 0.57 s), led again by the lateral start
  offset (AUC 0.83; quintiles 0.18 → 6.65 %) and lateral start velocity (AUC 0.67); max
  tilt in the first 0.3 s median 46° (was 44°), then a 1.8 Hz oscillation. att = 250 did
  not soften the start correction.
- Phase 1 learned it late: training crash rate (per-iteration mean) 0.03 % (its 200–1000)
  → 0.19 % (1000–2000) → 0.58 % (2000–3000), rising in every scenario, while the
  position term per episode went −166 → −68 → −38 and the att term −7.5 → −9.6 → −11.3:
  the policy trades crash risk for faster offset correction. With γ = 0.99 at 100 Hz a
  crash costs only ~110 discounted (lost survival ~100 + crash 10).
- Shuttle in the mix fixed φ on the shuttle (‖ẑ − z‖² 22 → 9, π on ẑ 1.51 → 1.19 cm);
  φ closes ~100 % of the z = mean → true z gap (true z itself is worse than before).
  Tracking in the other three scenarios is 20–35 % worse than the previous run (att 250
  or seed; one run each, not separable). π on ẑ still beats the UDE in every scenario and
  wake bin, but the UDE never crashes.

### 2026-11-28 · phase1_default + phase2_default retrained: crash 100, att 50 (`main.ipynb`)

Changes against the previous run: `RewardCfg.crash` 10 → 100, `att` 250 → 50 (same mix,
shuttle included). 83 min (GPU shared with a MARL job): Phase 1 43 min, return 1383 (500)
→ 1416 (1000) → 1427 (1500) → 1440 (2000) → 1449 (2500); Phase 2 35 min, MSE / Var(z) 1.98
(0) → 0.35 (500) → 0.26 (1000) → 0.21 (1500–2000) → 0.18 (2500) → 0.17 (2950).

Evaluation (4096 envs, 4 scenarios, seed 0). Position RMS cm; in brackets crash 10 / att
250 (previous entry), then phase2_circles (circles-only mix, crash 10 / att 50):

| scenario | π on ẑ | π on true z | z = mean | z = 0 | geometric+UDE | ‖ẑ − z‖² |
|---|---|---|---|---|---|---|
| hover_over | 1.54 (1.57, 1.34) | 1.59 | 3.53 | 3.97 | 2.46 | 19.3 |
| pass_over | 0.90 (0.84, 0.62) | 0.90 | 3.29 | 3.80 | 1.29 | 6.7 |
| circle_opposite | 1.43 (1.39, 1.03) | 1.28 | 3.54 | 4.19 | 2.08 | 12.1 |
| shuttle_under | 1.33 (1.19, 1.51) | 1.09 | 3.30 | 3.89 | 2.68 | 15.1 |
| all | 1.30 (1.25, 1.13) | 1.22 | 3.42 | 3.96 | 2.14 | 13.4 |
| crash % | 0.9 (2.1, 0.37) | 0.6 | 0.6 | 0.2 | 0 | |
| onset peak p95 [cm] | 3.74 | 3.66 | 6.69 | 7.78 | 6.52 | |
| recovery [s] (recovered) | 0.85 (86 %) | 0.42 (92 %) | 1.97 (10 %) | 2.38 (7 %) | 1.53 (32 %) | |

‖ẑ − z‖² is not comparable across runs (z variance 85 here, 57 before); compare
MSE / Var(z): 0.17 here, 0.154 and 0.140 before. φ closes 96 % of the z = mean → true z gap.
Crash % of π on ẑ per scenario: hover 0.1, pass 1.0 (true z 0.2), circle_opposite 1.1,
shuttle 1.4. Wake bins, all (none / 0.9–1 / 0.8–0.9 / 0.7–0.8 / < 0.7): π on ẑ 1.13 / 1.22 /
1.33 / 1.80 / 2.36; true z 0.96 / 1.00 / 1.27 / 1.83 / 2.54; UDE 1.54 / 2.25 / 2.09 / 3.36 /
5.62 cm.

Findings:
- Crashes 2.1 → 0.9 %, still above the circles-only run (0.37 %). Still start
  transients from the lateral start offset: crash_factors.py (2 seeds × 4096, first 4 s)
  ẑ 0.87 %, true z 0.59 %, at 0.4–1.9 s (median 0.82 s, later than before); by lateral
  offset: < 0.20 m 0 %, 0.20–0.25 m 0.2 %, 0.25–0.30 m 0.9 %, 0.30–0.35 m 2.2 %,
  > 0.35 m 4.1 % (ẑ). Max tilt in the first 0.3 s 34° (was 46°), then a 2.5 Hz roll/pitch
  oscillation with the motors saturated 41 % of the last 0.2 s: a growing oscillation
  into saturation rather than one aggressive correction.
- The late rise in Phase 1 training crashes stayed and got steeper: 0.00 % (its
  200–1000) → 0.11 % (1000–2000) → 1.14 % (2000–3000), in every scenario including far
  (no wake), while the position term went −95 → −51 → −36. The crash term cost only
  −1.1 per episode, so the 10× penalty did not stop it; the reward-trade explanation does
  not hold. Fits a policy that gets stiffer with training until large start offsets drive
  it into saturation; untested.
- Tracking is the worst of the three 3000-iteration runs outside the shuttle; both runs
  with the shuttle in the mix track 10–40 % worse on hover / pass / circle than the
  circles-only run (one run each, not separable from seed variance).

### 2026-11-28/29 · Phase 1 snapshots; phase2_default from the 2000-iteration snapshot

Same config as the previous entry (crash 100, att 50, shuttle in the mix); new:
`Phase1Cfg.snapshot_interval` = 500 keeps `model_<it>.pt`. Phase 1 3000 its, then every
snapshot evaluated as π on the true z (`evaluate --phase 1 --no-baseline`, 4 scenarios,
seeds 0–3 × 4096 = 16 384 episodes; `runs/phase1_default/snapshot_eval/`). Position RMS
cm, mean over the seeds:

| Phase 1 it | crashes | all | hover | pass | circle_opp | shuttle | onset peak p95 |
|---|---|---|---|---|---|---|---|
| 500 | 0 | 4.56 | 4.49 | 3.29 | 5.61 | 4.86 | 12.1 |
| 1000 | 0 | 2.40 | 2.97 | 1.71 | 2.76 | 2.16 | 7.1 |
| 1500 | 0 | 1.66 | 2.22 | 1.14 | 1.78 | 1.50 | 5.3 |
| 2000 | 0 | 1.45 | 1.99 | 0.98 | 1.49 | 1.35 | 4.75 |
| 2500 | 3 (0.02 %) | 1.30 | 1.79 | 0.86 | 1.32 | 1.23 | 4.37 |
| 3000 | 7 (0.04 %) | 1.18 | 1.63 | 0.79 | 1.18 | 1.11 | 3.96 |

Training crash rate (per-iteration mean): 0 % up to iteration 2000, 0.006 % (2000–2500),
0.015 % (2500–3000); position term −80 → −46 → −39 → −36 → −34, att −5.6 → −10.5, ang_vel
−5.5 → −7.4 over the same bins. Picked 2000 (last snapshot without crashes; user: no
crashes ranks before tracking). `main.ipynb` `PHASE1_SNAPSHOT = 2000`; Phase 2 3000 its
from `model_2000.pt`, 39 min, MSE / Var(z) 1.48 (0) → 0.35 (500) → 0.25 (1000) → 0.20
(1500) → 0.18 (2000) → 0.17 (2500) → 0.165 (2950), no training crashes.

Evaluation (`main.ipynb`, 4096 envs, 4 scenarios, seed 0; position RMS cm):

| scenario | π on ẑ | π on true z | z = mean | z = 0 | geometric+UDE | ‖ẑ − z‖² |
|---|---|---|---|---|---|---|
| hover_over | 1.94 | 1.99 | 4.25 | 4.97 | 2.46 | 14.9 |
| pass_over | 0.98 | 1.00 | 3.78 | 4.33 | 1.29 | 4.5 |
| circle_opposite | 1.69 | 1.52 | 4.24 | 4.98 | 2.08 | 8.6 |
| shuttle_under | 1.54 | 1.34 | 3.94 | 4.66 | 2.68 | 10.8 |
| all (p95) | 1.54 (2.89) | 1.47 (2.94) | 4.05 | 4.74 | 2.14 (3.87) | 9.8 |
| crash % | 0 | 0 | 0 | 0 | 0 | |
| onset peak p95 [cm] | 4.57 | 4.68 | 8.57 | 10.47 | 6.52 | |
| recovery [s] (recovered) | 0.99 (85 %) | 0.63 (88 %) | 1.94 (8 %) | 2.14 (7 %) | 1.53 (32 %) | |

Wake bins, all (none / 0.9–1 / 0.8–0.9 / 0.7–0.8 / < 0.7): π on ẑ 1.27 / 1.41 / 1.60 / 2.29 /
3.15; true z 1.09 / 1.23 / 1.53 / 2.37 / 3.53; UDE 1.54 / 2.25 / 2.09 / 3.36 / 5.62 cm.
crash_factors.py (4 seeds × 4096, first 4 s, where every earlier crash happened): 0 / 16 384
for π on ẑ and on the true z.

Findings:
- First model with no crashes in any check (4096 full episodes, 16 384 starts per
  controller, plus 16 384 for the Phase 1 snapshot). Cost: 1.54 cm against 1.13–1.30 for
  the 3000-iteration models; still ahead of the UDE in every scenario (shuttle 1.54 vs
  2.68), in every wake bin of the "all" set, and per encounter (onset peak p95 4.6 vs 6.5
  cm, recovery 0.99 vs 1.53 s). UDE still better out of the wake in pass_over (0.36 vs
  0.58). φ closes 97 % of the z = mean → true z gap.
- The late crash rise is real but its size varies a lot between runs: same config,
  π on the true z at 3000 its crashed 0.04 % here and 0.6 % in the previous run. Crash
  comparisons between single runs (att 250, crash 10 vs 100) are within that spread.
- Phase 1 tracking still improves past 2000 (−19 % by 3000), Phase 2 converges by ~2000
  (0.18 → 0.165).

### 2026-11-29 · plain geometric baseline again (phase2_default re-evaluated)

User: compare against plain geometric for a clearer difference. `evaluate.py`,
`make_figures.py` and `view_episode.py` (its `--ude` flag removed) use `GeometricBaseline`;
`RobustGeometricBaseline` and `robust_controller` stay in the code, unused. Same checkpoint
and seed as the previous entry, so every π number is identical. Re-ran `main.ipynb`'s
evaluation (`evaluate --phase 2 --ablate-z`, 4096 envs, 4 scenarios), figures
(`docs/figures/phase2_default/`) and videos (`runs/phase2_default/videos/geometric_*.mp4`).
The UDE eval in `runs/phase2_default/eval/` was overwritten; its numbers are in the
previous entry. Position RMS cm:

| scenario | π on ẑ | geometric | geometric+UDE (previous entry) |
|---|---|---|---|
| hover_over | 1.94 | 35.5 | 2.46 |
| pass_over | 0.98 | 22.2 | 1.29 |
| circle_opposite | 1.69 | 20.5 | 2.08 |
| shuttle_under | 1.54 | 23.2 | 2.68 |
| all (p95) | 1.54 (2.89) | 25.5 (50.7) | 2.14 (3.87) |
| crash % | 0 | 0.12 (collisions; pass 0.2, circle_opp 0.3) | 0 |
| onset peak p95 [cm] | 4.57 | 50.2 | 6.52 |

Wake bins, geometric (none / 0.9–1 / 0.8–0.9 / 0.7–0.8 / < 0.7): 19.6 / 24.4 / 31.9 / 39.8 /
39.4 cm (π on ẑ 1.27 / 1.41 / 1.60 / 2.29 / 3.15).

Findings:
- Most of the gap is a steady offset, not the downwash: geometric is at 19.6 cm already
  out of the wake. With no integral term, the randomized mass, motors and gust leave an
  offset (as in the 2026-11-21 entries); the wake adds up to ~20 cm on top. The report
  should present it as a nominal, non-adaptive baseline; the downwash-specific comparison
  is the UDE one in the previous entry.
- Close to the earlier plain-geometric numbers (250 Hz: hover 35.3, pass 22.6,
  circle_opposite 20.3 cm), so 100 Hz and the new start barely change it.
- Recovery is not meaningful for geometric: its offset keeps it outside the recovery band
  (0 % of encounters recovered).
