# ProxQuad

RMA-style ([Kumar et al. 2021](../../Literature/RMA%20-%20Rapid%20Motor%20Adaptation%20for%20Legged%20Robots.pdf))
two-phase training of a policy for the **bottom** of two FSC X650 quadrotors flying in
close proximity, where the top drone's downwash costs the bottom drone thrust and tilts it.

| Phase | Trains | Inputs | Signal |
|---|---|---|---|
| 1 | env-factor encoder μ + base policy π | e_t (privileged), x̃_t, a_{t-K..t-1}, o_t^top | RL (algorithm TBD) |
| 2 | adaptation module φ (π, μ frozen) | bottom (x, a) history + top (state, command) history | regress ẑ_t onto z_t = μ(e_t) |

    Phase 1:  z_t = μ(e_t)                         a_t = π(x̃_t, a_{t-K..t-1}, o_t^top, z_t)
    Phase 2:  ẑ_t = φ(bottom hist, top hist)       a_t = π(x̃_t, a_{t-K..t-1}, o_t^top, ẑ_t)

x_t is the bottom drone's measured state (v, R, ω; `obs["proprio"]`), stored in φ's
history; x̃_t is its tracking error against the flat reference (`obs["tracking_err"]`),
π's input. π sees both drones: (x̃_t, its last K = 8 commands) of the bottom drone and
o_t^top, the top drone's current state + previous command. o_t^top is measured at
deployment (anticipation, collision avoidance), so it is not privileged. e_t (27 dims by
default: 25, + 1 with the rotor lag, + 1 with the wake transport delay) holds what cannot
be measured: the bottom drone's parameters, the wake's settings and the downwash over the
next step. φ reads both drones' histories: the top one
lets it tell "heavy" from "in the wake" and predict the downwash.

**Status:** environment built and smoke-tested; networks μ, π, critic, φ implemented
(`models/`). Phase 1 PPO (`algos/phase1.py` + `algos/storage.py`) trains; pilot and
circle runs evaluated (results log in `CLAUDE.md`). Phase 2 trainer around a `collect_and_update` stub.

## Layout

```
ProxQuad/
├── assets/two_x650.xml      MuJoCo model: floor + bottom (ego) + top (scripted) X650
├── configs/default.py       every tunable; [CONFIRM] = open, [dev_CCM] = sourced
├── envs/
│   ├── prox_quad_env.py     ProxQuadEnv: reset/step, auto-reset, obs dict, history
│   ├── drone.py             nominal X650 params + per-env random factors, state
│   ├── motor.py             rotor lag + quadratic thrust (port of dev_CCM)
│   ├── controller.py        geometric controller flying the top drone
│   ├── scenarios.py         per-episode reference paths + start states of both drones
│   ├── randomization.py     per-episode factors -> per-world MuJoCo fields
│   ├── observations.py      layouts of x_t, x̃_t, e_t, top obs (the spec)
│   ├── rewards.py           reward terms + terminations
│   ├── history.py           Phase 2 history buffers
│   ├── sensors.py           state estimates the controller sees: delay + white noise (off by default)
│   └── aero/                downwash: wake model + rotor model + drag + turbulence
├── models/                  μ, π (+ optional spectral norm) + critic, φ
├── algos/                   phase1.py + storage.py (PPO), phase2.py (stub)
├── eval/                    controllers, seeded rollouts, metrics, report (any phase)
├── utils/                   rotation math, running normalizer
└── scripts/                 smoke_test, inspect_downwash, view_episode, train_phase1/2, evaluate,
                             stress, measure_sensor_noise
```

Run from `code/`: `python -m ProxQuad.scripts.smoke_test`, `python -m ProxQuad.scripts.inspect_downwash`.
Watch an episode with the downwash drawn: `python -m ProxQuad.scripts.view_episode --scenario
hover_over` (live window), or add `--video runs/videos/hover.mp4` to record an MP4 (works
headless over SSH). The bottom drone is flown by the geometric controller, or by a trained
policy with `--checkpoint runs/<name>/model.pt`. Evaluate a checkpoint on all scenarios:
`python -m ProxQuad.scripts.evaluate --checkpoint runs/<name>/model.pt`.

## Decisions

Confirmed 2026-11-18 (simulation first; hardware questions deferred):
- MuJoCo-Warp on GPU (same stack as `code/quad`).
- Both drones are the FSC X650 from `fsc_PegasusSimulator` branch `dev_CCM`.
- Motors: the dev_CCM rotor lag is **on** since 2026-11-22 (`MotorCfg.rotor_lag`, was off:
  plain thrust curve). It adds λ to e_t. The rotor speeds left e_t on 2026-11-23 (user):
  π leaned on them through z and flipped when φ misjudged them, so (x_t, a_{t-1}) is now
  non-Markov for π. Both drones lag (the top drone's k_R = 20 was chosen for it).
  Checkpoints trained before 2026-11-22 (24-dim e_t: no rotor lag, no transport delay) do
  not run on this branch; they stay on `dev_enoch`, where both are off. The 31-dim
  `runs/phase*_hifi_circles` checkpoints (rotor speeds in e_t, z 12) run at commit
  `f4c609c`.
- Rates (2026-11-19, was 100 Hz / 10 Hz as in RMA): policy **250 Hz** (2 × 2 ms physics),
  adaptation module **125 Hz** (every 2 policy steps; 100 Hz is not a whole number of
  4 ms steps) with the policy reusing the latest ẑ in between, histories 0.5 s = 125
  steps. Rewards are per second × dt, so returns do not depend on the rate; rollouts 60
  steps; discount for the chosen algorithm: γ_250 = γ_100^0.4. Physics cost per simulated
  second is unchanged; the per-control-step work (aero, controller, obs, policy) runs 2.5×
  as often.
- Bottom drone: **pure RL**, no base controller. A residual mode on a geometric
  controller is planned (below).
- Bottom drone's task (2026-11-20): track a **flat-output reference** (`FlatRef`: pos,
  vel, acc, jerk, yaw, yaw_dot), for now **hover** at the target with yaw 0. Flatness
  gives the reference attitude and body rate (`controller.flat_attitude`: thrust along
  acc + g e₃, mass cancels). π's input x̃_t (`tracking_err`) holds the errors:
  p − p_ref, v − v_ref, R_refᵀR, ω − RᵀR_ref ω_ref (18 dims, the controller's e_R / e_ω
  pair); the reward scores the same errors. acc reaches π through R_ref, jerk and yaw
  rate through ω_ref, so π gets no separate feedforward inputs. In hover R_ref = I and
  ω_ref = 0: x̃_t and the reward equal the raw-state versions. A hover `FlatRef` leaves
  acc / jerk / yaw as None and the env skips the flatness computation (~50 small kernels,
  12 % of a step at 4096 envs).
- The reference enters only π's input and the reward. φ's bottom history stores the
  **true state** x_t (`proprio`: v, R, ω; 15 dims, entry [x_k, a_k] = 19): φ identifies
  the dynamics from the actual motion against thrust, which errors would hide once the
  reference moves. Absolute position is left out: the dynamics do not depend on it, the
  world origin is arbitrary on hardware, and the position relative to the wake is in
  the top history.
- Top drone: geometric controller on scripted paths, no disturbances. Since 2026-11-22 it
  flies on its measured state (sensor model) with the flight X650 gains (`ControllerCfg`).
- Scenarios (2026-11-20): `envs/scenarios.py` (`Scenarios`, `ScenarioCfg`) samples both
  drones' reference paths per episode. Both paths are **absolute** (placed around the
  fixed target). Start states: the top drone on its reference at t = 0; the bottom drone
  around its reference (±0.3 m, ±0.2 m/s per axis), level, zero body rate, rotors at
  hover speed. A bottom start inside the collision ellipsoid × `start_clearance` (1.25)
  is redrawn (fallback: start on the reference, which `dz ≥ 0.5 m` keeps clear). Before
  this, ~0.2 % of episodes started in collision and ended on their first step.
- Circle scenarios (2026-11-21, `CircleCfg`): `circle_same` and `circle_opposite`, the
  first moving bottom reference. Both drones circle the vertical axis through the target,
  the bottom drone at r ∈ 1.0–2.5 m and v ∈ 0.5–1.5 m/s (≤ 2.25 m/s² centripetal, ~13° tilt);
  the top drone dz higher on r + δr (δr ∈ ±0.4 m), with the same angular rate at an arc
  offset of ±0.8 m (continuous or partial wake: a rotating hover_over), or the opposite
  rate from a random phase (crossings every πr/v at a closing speed of 2v). Exact vel, acc and
  jerk, so π gets R_ref and ω_ref. No thrust-magnitude input (horizontal circles change
  |acc + g|/g by < 3 %), so the obs layout and the networks are unchanged. The bottom drone
  starts level (brief transient up to the reference tilt). Off by default (the default mix
  stays the 4 original scenarios); `train_phase1 --with-circles` uses hover_over /
  pass_over / approach_hover_leave 0.2, far 0.1, circle_same / circle_opposite 0.15. With
  no circle enabled, `bottom_reference` keeps the set-point path (acc = None).
- Figure-8 scenarios (2026-11-21, `Figure8Cfg`): `figure8_same` and `figure8_opposite`,
  set up like the circles but on a lemniscate of Gerono, x = a sin θ, y = (a/2) sin 2θ,
  θ = θ₀ + w t, centred on the target and turned to a random heading ψ (shared by both
  drones). Chosen over Bernoulli for its simple closed-form derivatives: pos, vel, acc and
  jerk are exact, so the flat reference gives R_ref and ω_ref directly. Bottom drone:
  a ∈ 1.5–3.0 m, w = ±v/a with v ∈ 0.5–1.2 m/s (v at the lobe tips, 1.41 v at the centre
  crossing, peak |acc| ≈ 2.1 v²/a ≤ 2.0 m/s²). Top drone: dz higher on half-width a + δa
  (δa ∈ ±0.4 m); same w with a lead of ±0.8 m / a in θ (≈ ±0.8 m along the path), or −w
  (the path flown backwards) from a random phase, meeting near the centre and on the lobes.
  Appended to `SCENARIOS`, so existing scenario indices are unchanged. Off by default;
  `train_phase1 --with-figure8` uses hover_over / pass_over / approach_hover_leave 0.15,
  far 0.1, circle_same / circle_opposite 0.1, figure8_same / figure8_opposite 0.125.
- Bottom baseline (2026-11-22): **geometric + UDE** (`RobustGeometricController`,
  `RobustControllerCfg` = `EnvCfg.robust_controller`), replacing the plain geometric
  controller in `evaluate.py`; the top drone keeps the plain one (`top_controller`). The UDE
  low-pass filters the nominal model's residual into a lumped force (inertial) and torque
  (body) estimate and subtracts it from the commanded force and torque: d̂ = G_f[ṗ − u],
  G_f = 1/(T s + 1), p = m v / J ω, u = nominal applied wrench from the commanded rotor
  speeds (after clipping) minus gravity / ω × Jω. Implemented without differentiating the
  state: d̂ = (p − ξ)/T, ξ̇ = (p + T u − ξ)/T. Uses only the drone's own state and commands
  (like φ), nominal parameters, ki = 0; estimates clamped to ±0.5 weight / ±2 N m; reset
  to 0 at episode start. T = 0.1 s (force) / 0.05 s (torque), confirmed 2026-11-22 (0.05 / 0.03 s tracked
  better without sensor noise; kept slower with hardware noise in mind). Rationale: a
  non-learned disturbance estimator is the fair counterpart of the adaptation module (the
  plain controller, 17–36 cm, only showed the cost of not estimating at all). It stays
  **unaware** of the rotor lag, the wake transport delay and the sensor latency (user,
  2026-11-22): u comes from the commanded rotor speeds, no delay compensation. The
  zero-delay gains (k_R 20, k_ω 4) are unstable with the rotor lag and ≥ 12 ms latency
  (linear phase margin 11° / −4° / −18° at 0 / 12 / 24 ms), so on 2026-11-22 the gains were
  replaced by the flight X650 tune (`ControllerCfg`, conversion in its docstring; no sweep,
  user). The full flight tune sags in the downwash (1024 episodes, sensors on: 91.1 %
  survival, 34.1 cm); the interim baseline keeps the flight attitude gains and UDE filters
  (T 0.5 / 0.75 s) with the earlier, stiffer sim position gains: 99.9 %, 15.4 cm (confirmed by the
  user). The plain geometric baseline (no UDE) was removed on 2026-11-22: no longer a
  meaningful comparison.
- Evaluation (2026-11-21, `eval/` + `scripts/evaluate.py`): every controller (policy,
  geometric baseline, z ablations; Phase 2's φ policy later) flies the same seeded episodes,
  one per env. Metrics per scenario: crashes, return, position / velocity / rate RMS,
  tilt and yaw error, action rate, saturation, and position / tilt error binned by the
  minimum rotor thrust ratio (wake strength, no single threshold). Tracking metrics skip
  the first 2 s (start transient). Results log: `CLAUDE.md`.
  Phase 2 (`--phase 2`, 2026-11-22): `Phase2Policy` flies π on ẑ at the deployment rates
  (π every step; φ every `adaptation_decimation` = 2 steps and at each episode's first
  step, ẑ held in between) and records ‖ẑ − μ(e_t)‖² per step; on the same episodes the
  same π flies with the true z ("z=true", RMA's Expert), plus z=0 / z=mean with `--ablate-z`.
- Crash definition (2026-11-29, user): a **crash is a flip** (R_zz < `min_upright`, i.e.
  tilt above ~78°), hitting the ground (`min_height`), getting lost (`max_pos_err`) or a
  NaN state. Contact between the drones is **not** a crash: they are meant to dock in the
  end. Not yet in the code: `compute_terminations` (`envs/rewards.py`) still ends the
  episode inside the collision ellipsoid and counts it as a crash, and the crash % in
  `evaluate` / `stress` / `crash_diag` follow it. Crash rates
  logged so far include collisions (≤ 0.2 % in the nominal evaluations; most of the losses
  in the small-gap stress condition).
- Evaluation metrics, added 2026-11-22 (`eval/metrics.py`, `ENC`). Episode RMS dilutes
  short wake encounters, so per encounter as well: an encounter is a span where the mean
  rotor thrust loss exceeds 2 % (gaps < 0.2 s merged) that reaches 5 %; onset = first step
  above 5 %, onsets before the 2 s settle time skipped. Metrics: onset peak (max position
  error over 1 s from the onset), exit peak (1 s after the wake leaves), recovery time (from
  the wake leaving until the error stays below 1 cm for 0.25 s; share recovered reported),
  and the lead of the collective command over the thrust loss: both averaged over the
  onsets (−0.5 to +1 s, `<scenario>_onset.png`), lead = difference of their 50 %-rise
  times (> 0: the command rises first; tests whether π acts before the sag). Plus the
  closest approach to the collision ellipsoid per episode, `margin_min` = √((dxy/r_xy)² +
  (dz/r_z)²) − 1 (0 = contact), reported as p5 over episodes.
- Sensor model (2026-11-22, `envs/sensors.py`, `SensorCfg` = `EnvCfg.sensors`, **on** by
  default on this branch). What the bottom drone's controller sees of both drones: the true state delayed
  by d control steps, d uniform in {3, …, 6} (12–24 ms), drawn per episode and per drone
  (one delay for a drone's whole state), plus white noise per axis on position, velocity,
  attitude (a small body-frame rotation) and body rate; `noise_scale` multiplies all four.
  π's inputs, φ's histories, the baselines (`env.measured_state`) and the top drone's own
  controller use it; rewards, terminations, e_t, the critic's inputs and evaluation metrics
  keep the true states. The bottom drone's delay is in e_t (`sensor_delay`, steps / 4.5,
  `SensorCfg.delay_norm_steps`, fixed so training and evaluation ranges encode a delay
  alike; 0 without the sensor model). Training (2026-11-23, user) draws the bottom drone's
  delay from {3, …, 8} (12–32 ms, `TRAIN_BOTTOM_DELAY_STEPS` in `Phase1Cfg.env` /
  `Phase2Cfg.env`) for margin: π flipped mostly at 6 steps. Evaluation keeps 3–6; the top
  drone stays at 3–6 (its delay showed no effect on crashes). A level in [0, 1] scales the noise and the drawn
  delays; Phase 1 ramps it linearly over `Phase1Cfg.sensor_ramp_iterations` = 500 (Phase 2
  and evaluation: 1). The noise has its own generator, seeded at each full reset from
  `torch.initial_seed()`, so the episodes do not depend on the sensor settings and every
  controller gets the same noise.
  Magnitudes from 12 X650 flights of Nov 2026 (`CCM_quad/bags/plots/x650_*_2026-11-*.npz`,
  `scripts/measure_sensor_noise.py`): the stream the controller flies on
  (`ccm_rotor_actuation/state`: OptiTrack fused by PX4 EKF2), medians over flights:

  | | measured | how |
  |---|---|---|
  | position | (2.9, 2.7, 1.8) mm | estimate − OptiTrack at the best lag, < 0.2 Hz removed; mostly slow: > 10 Hz < 0.1 mm |
  | velocity | (12, 12, 10.5) mm/s | estimate − OptiTrack derivative; > 10 Hz only 2–4 mm/s |
  | attitude | (0.15, 0.16, 0.11)° | estimate vs OptiTrack, after removing a constant tilt bias (median 2.0° roll, up to 4°) |
  | body rate | (0.028, 0.011, 0.012) rad/s | stream content > 10 Hz, mostly 30–100 Hz vibration |
  | latency | 12–24 ms | position / velocity: 100 Hz estimate held at 200 Hz; rates 6 ms behind the gyro, attitude 6 ms ahead of the OptiTrack arrival; state age at the command 5.8 ms (p95 10 ms) |

  White noise at these levels overstates the high-frequency content of position, velocity
  and attitude (their errors are mostly slow) and understates the body rate's vibration
  peak: a first model. Not modelled: the constant tilt bias (about 10× the white attitude
  noise; the ±4 % gust covers a similar tilt) and the 25–40 ms actuation dead time found in
  the CCM_quad system identification (belongs with the rotor lag).
- Stress tests (2026-11-22, `scripts/stress.py`, replaces the scratchpad OOD scripts):
  named conditions × controllers on paired episodes for a Phase 2 checkpoint: π on ẑ, π on
  the true z, geometric+UDE at several filter pairs (best one reported per condition).
  Conditions: nominal, randomization ×2, wake gain 2.5–3, gap 0.38–0.45 m, combined (gap
  0.5–0.8 m, wake gain 2–3, randomization ×1.5), latency only, latency + noise ×1 / ×2 / ×5.
- Shuttle scenario (2026-11-22, `ShuttleCfg`): `shuttle_under`, the top drone holds dz
  above a horizontal line through the target (offset ±0.3 m along, 0–0.4 m across, usual
  sway); the bottom drone flies a sin(θ₀ + ωt) along it, a ∈ 1.5–2.5 m, peak speed
  1.0–2.0 m/s at the crossing (peak acc ≤ 2.7 m/s², ~15°; 2–6 crossings per episode).
  The wake is steady, so the instantaneous wake model holds, but the encounters are
  sharp: ~0.75–1 s through the wake and ~0.2–0.35 s across a single rotor's jet edge,
  where the UDE's first-order filter cancels the least. Not in any training mix
  (evaluated unseen); run with `--no-downwash` too, so the wake's cost per controller is
  separated from tracking a faster path. Appended to `SCENARIOS` (indices unchanged).
- Downwash: analytic model.
- Rotor model (2026-11-20): **BEMT** (option B), not the linear efficiency law (option A,
  its linearization at hover). Same cost; BEMT gets the larger loss in a strong wake
  (8 points more thrust lost at inflow = v_h, directly under a top rotor) and the
  rotor-speed dependence (a rotor spinning up loses relatively less), and its random
  parameter (solidity) is measurable. Its linearized loss slope is only
  k_η = σa / (σa + 16 λ_h) = 0.30–0.39 over σ ∈ [0.08, 0.12], vs [0.3, 0.7] for option A,
  so the robustness margin moved to the wake: `WakeCfg.speed_gain` [0.8, 1.2] → [0.8, 2.0].
  Gain 2 is roughly a jet whose momentum flux equals the rotor thrust (σ0 = 0.7 R with
  w0 = v_h carries only ~25 % of it). The wake gain also scales drag, turbulence and,
  once added, the transport speed consistently, which a margin on the rotor side would
  not. At the midpoint (1.4) the lift loss is close to the old defaults'; over the range
  it spans ~0.6–1.8× that.
- Inertia randomization: two independent factors, roll/pitch (xx = yy) ×[0.85, 1.15] and
  yaw (zz) ×[0.85, 1.15]; both are in e_t.
- Nominal inertia = 1.5 × CAD on all three axes. The 2026-11-10 hardware ID measured
  roll/pitch ≈ 1.5× CAD, so the CAD values are not treated as ground truth. Yaw was not
  measured; scaling it by 1.5 too is an assumption.
- CoM offset randomization: uniform ±2 cm in body x, y and ±1 cm in z from the
  geometric center (body origin); in e_t as offset / arm. Inertia about the shifted CoM
  is unchanged. Air forces (drag, gust, wake) act at the geometric center: MuJoCo
  applies `xfrc_applied` at the CoM, so the env adds the moment (p_origin − p_com) × F.
- Wake turbulence (Ornstein–Uhlenbeck force / torque) acts on the drone but is **not in
  e_t**: no history can predict it, so φ could not reproduce it and π would learn to rely
  on information it loses in Phase 2. e_t keeps the deterministic wake drag; the downwash
  tilt torque is carried by the per-rotor thrust ratios.

**Wake transport delay** (`AeroCfg.transport_delay`, `envs/aero/transport.py`):
implemented and **on** since 2026-11-22 (was planned). In the jet model w ∝ 1/s far
downstream, so the travel time to distance s
is t(s) = s/w₀ + k s² / (2 w₀ σ₀) (w₀ ≈ 5.3 m/s at hover, σ₀ = 0.13 m): about 0.13 s at a
0.5 m gap, 0.35 s at 1 m and 1.0 s at 2 m (0.1–1.5 s over the randomization).
The delay is **randomized**: if the modelled timing were trusted and wrong, π (which sees
the top drone directly) would compensate for downwash that has not arrived yet. Design
(as implemented):
- Per-episode random scale τ = s_τ · t(s), s_τ ∈ `AeroCfg.transport_delay_scale`
  = [0.5, 2.0], so the policy cannot rely on one modelled delay. s_τ goes into e_t as
  `wake_delay_scale`; φ estimates it online by pairing wake emissions (top history)
  with their arrival (bottom history). Center the range on a delay measured in flight
  (top drone passes over a hovering bottom drone; time the onset of thrust loss).
- Ring buffer of the top drone's wake sources per control step (rotor hubs, wake axis,
  rotor thrusts), `transport_delay_max_s` = 3 s = 751 steps (~234 MB at 4096 envs);
  longer delays are clamped. A new episode fills it with its first state (steady wake, as
  if the top drone had always been there).
- Per evaluation point (4 bottom rotors + CoM) and per jet: τ from the closed form above
  (`GaussianJetWake.travel_time`, the jet's w₀ from its thrust, the episode's spread and
  gain) times s_τ, rounded to control steps; the jet is evaluated with its source position,
  axis and thrust at t − τ. `transport_delay_passes` = 1 fixed-point pass recomputes s and
  w₀ from that past source.
- Frozen wake in the ground frame: parcels keep their emission axis and do not follow
  the top drone after emission. Jets are merged by momentum: root-sum-square speed along
  the w²-weighted mean of their emission axes (equal to the common axis without a delay).
  (Wake skew behind a moving top drone is the other big timing error; candidate for
  randomization too.)
- e_t: the downwash entries are the delayed values.
- Consequence for φ (open, before Phase 2 retraining): the histories must cover the
  longest delay (~3 s = 750 steps at 250 Hz, or a downsampled window, or the GRU below);
  the 0.5 s RMA window is not enough.
- Validation (smoke test, pass_over, s_τ = 1, delay on vs off on the same episodes): the
  peak thrust loss arrives 464 ms later (median; p10–p90 192–848 ms) against a modelled
  delay at the peak of 459 ms (189–848 ms); peak loss unchanged (0.169 / 0.168). Still to
  do: the Phase 2 policy with s_τ outside the training range (e.g. 2.5): measure early
  compensation (climb before the wake arrives).

Networks (2026-11-20, `models/`, sizes in `PolicyCfg` / `CriticCfg` / `EncoderCfg` /
`AdaptationCfg`), following RMA; activations ELU (RMA does not state them):
- μ: e_t (24 in RMA terms; 27 on dev_RMA) → 256 → 128 → z (8), linear output.
- π: [x̃_t, a_{t-1} .. a_{t-8}, o_t^top] (72) + z (8) → 128 → 128 → 4. The command window
  (2026-11-23, `ObsCfg.action_history_len` K = 8, newest first, hover-filled at reset)
  replaces a_{t-1}: K = the longest training delay, so it holds every command sent since
  the delayed measurement, and it tells π about the rotor state now that the rotor speeds
  are out of e_t. Checkpoints from before read as K = 1 (a_{t-1} only). Diagonal Gaussian: the network
  gives the mean, log σ is a learned vector independent of the state (no variance
  network; PPO-style, as in `code/quad`), σ₀ = 0.2 throttle, clamped to e^[−5, 0.5].
  Phase 2 and deployment use the mean.
- Spectral normalization of π is a **switch**, `PolicyCfg.spectral_norm` (2026-11-20),
  **off** by default, kept for an ablation (tracking, action smoothness, measured slope
  with vs without). Any MLP with 1-Lipschitz activations is Lipschitz continuous; the
  switch only fixes the constant before training. Off: plain MLP, obs centered and
  scaled by the running mean / std, last-layer weights × `init_out_gain` (0.05) and zero
  bias so π starts at hover. Check after training: `BasePolicy.lipschitz_bound()`
  (product of the exact layer norms; certified but loose) and the largest
  |∂ mean / ∂ [obs, z]|₂ over visited states (what sets the noise sensitivity in flight;
  LipSDP if a tight certified number is needed). Without the switch the bound is in
  normalized units; in SI units it is × max 1/std, dominated by near-constant inputs: at
  init (normalizer fed reset states only, R = I exactly) max 1/std = 3000 and the
  measured slope in SI units is 26, vs 0.11 with the switch on.
- With the switch on, π is **Lipschitz** by construction: every layer is spectrally normalized
  (`torch.nn.utils.parametrizations.spectral_norm`, one power iteration per training
  forward) and scaled by K^(1/3), activations are 1-Lipschitz, so
  |mean(x) − mean(x')|₂ ≤ K |x − x'|₂ with K = `PolicyCfg.lipschitz` = 10. The bound also
  covers ẑ, so φ's estimation error moves the action by at most K |ẑ − z|.
  - Units: π's obs are only centered by a running mean, not divided by a running std, so
    the bound holds in the obs layout's SI units (m, m/s, rad/s, R entries) and does not
    move with the statistics. A std scaling would multiply it by 1/std of the quietest
    feature (R's diagonal in hover: std ~1e-3).
  - Choice of K: the geometric controller's Jacobian at hover in these units has
    singular values 1.4 (collective), 2.8 (roll / pitch), 28 (yaw: the drag-torque arm
    is 1.8 cm, so yaw needs large differential commands). The product-of-norms bound is
    loose (a random-init network reaches ~1/5 of it), so K = 10 leaves room for
    roll / pitch / thrust and softens yaw.
  - Output gain: spectral normalization undoes the usual small init of the last layer;
    with it the untrained mean was 0.6 (std per motor) off hover and 90 % of episodes
    crashed within 0.4 s. The output is multiplied by a learned g = tanh(ρ), |g| ≤ 1 (so
    the bound stays K), starting at 0.05: the untrained π then flies like hover + the
    exploration noise. `BasePolicy.lipschitz_bound()` reports |g| × the exact product of
    the layer norms (to log during training).
- Critic: separate MLP 256 → 256, asymmetric: [x̃_t, a_{t-1} .. a_{t-8}, o_t^top, e_t] with
  the raw e_t, not μ, so the value loss does not shape z. x̃_t and o_t^top come from the
  true states (`critic_inputs`: `tracking_err_true`, `top_true`), not the measured ones.
- z: 8 dims as in RMA (12 from 2026-11-22 to 11-23, while e_t held the rotor speeds).
- φ: per-step 2-layer MLP embedding (32) **per drone**, the two stacked as 64 channels,
  then RMA's 3 × 1-D conv → flatten → linear. Every conv layer mixes both drones at each
  time step (telling mass from wake needs their correlation). First conv kernel / stride
  8 / 4 → 20 / 10 keeps RMA's 80 ms / 40 ms at 250 Hz; 125 steps give RMA's lengths
  11 → 7 → 3. The histories start full (2026-11-23; zeros before): after a reset every slot
  holds the first step, the reset state with the hover command, as if the drone had
  hovered there for 0.5 s (on hardware the buffer is full when the policy engages).
  Two thirds of the z 8 model's flips came in the first 3 s, with ẑ from a zero-padded
  history.
- Normalizers (`utils.normalizer.RunningNorm`, an nn.Module) live inside each network, so
  checkpoints carry them. Phase 1 updates μ's, π's and the critic's from each rollout
  (`Phase1Trainer.update_norms`); Phase 2 freezes them and updates only φ's.
  - Order: update the statistics **after** the PPO update on a rollout, not between
    collecting it and updating. The rollout's old log-probs and values were computed with
    the old statistics; new ones would make the ratio ≠ 1 before any parameter changed.
  - Warm-up: one rollout that only feeds the statistics before the first update. The
    initial statistics are the identity map, so without it π's input map jumps after
    iteration 1.
  - Statistics are cumulative: each rollout weighs 1/k at iteration k (245 k samples per
    rollout at 4096 envs × 60 steps), so the input map settles within tens of iterations;
    early, crash-heavy data stays in the average. Stopping the updates after N iterations
    would make it fully stationary if needed.
- Sizes: μ 41 k, π 27 k, critic 92 k, φ 56 k parameters; μ + π + critic forward and
  sample at 4096 envs ≈ 1.8 ms.

Phase 1 training (2026-11-20): **PPO**, own code (not SB3 / TorchRL / rsl_rl), written
from `code/quad/train.py` and checked against rsl_rl's `ppo.py` (was installed via mjlab;
mjlab was removed from `code/pyproject.toml` on 2026-11-22, ProxQuad does not use it).
Synchronous on one GPU over the batched envs; distributed schemes such as Gorila (async
DQN over many machines) do not apply: discrete actions, off-policy, built for CPU-bound
simulators. Skeleton: `Phase1Trainer` (`algos/phase1.py`), `RolloutStorage`
(`algos/storage.py`), `PPOCfg`.
- Loop: warm-up rollout → normalizers; then rollout → update → normalizers → log / save.
- μ is in the actor's graph: the rollout stores e_t, the update recomputes z = μ(e_t)
  with gradients.
- Time-outs: the env resets inside `step()` and does not return the last obs, so the
  value is bootstrapped with V(s_t) (rsl_rl's approximation): r_t += γ V(s_t).
- One Adam over all parameters, gradients clipped per network: the critic's targets are
  ~100 at γ = 0.996 (0.4 per step in hover), so its gradients would dominate a shared norm.
- Defaults from rsl_rl (5 epochs × 4 minibatches, clip 0.2, lr 1e-3 adaptive on
  KL = 0.01, entropy 0.005, clipped value loss); γ = 0.99^0.4, λ = 0.95^0.4 for 250 Hz.
- Sanity run first: `train_phase1 --sanity` (aero off, top drone always far: plain hover).

Phase 2 training (2026-11-22): **RMA's method** (paper §III-B, §IV-B, supplement
Algorithm 1), `Phase2Trainer` (`algos/phase2.py`).
- On-policy, DAgger-style: π (frozen, `act_mean`) flies on ẑ from the current φ, starting
  from a random φ; each history is paired with the true z_t = μ(e_t).
- No stored histories. RMA stores (ẑ_t, z_t) with ẑ's graph and steps once per
  iteration; keeping a rollout's graphs alive would need ~8 GB here (20 steps × 4096).
  Instead each step's loss ‖φ(h_t) − z_t‖² / T is backpropagated at once and the
  gradients accumulate: the same update, with one step's graph in memory.
- One Adam step per rollout (Algorithm 1; lr 5e-4, RMA's). No minibatch split: the data is
  used once, in time order, so a split would only set the Adam step interval. The rollout
  is the batch: `rollout_steps` = 20 × 4096 envs = 82 k samples (RMA: 80 k); 1000
  iterations = 82 M env steps (RMA: 80 M).
- φ runs with grad at every step for the loss (as in RMA training); π acts on the ẑ held
  at φ's deployment rate (refreshed every 2 steps and for envs that just reset).
- φ's normalizers: updated every step from the newest history entry only (each step
  counted once), skipping envs that just reset (their newest entry is zero padding);
  cumulative, never frozen; one warm-up rollout without Adam steps. μ's and π's stay at
  their Phase 1 values.
- Logged: training MSE, the MSE of the ẑ π acted on (deployed error), both also relative
  to Var(z), and episode return / crashes under ẑ (Phase 1 with z: ~1440).
- Checkpoint is self-contained: φ, μ, π and both phases' configs. Teacher by default
  `runs/phase1_circles`; `train_phase2` takes the same scenario-mix flags as Phase 1
  (train φ on the teacher's mix).

**Training on this branch** (2026-11-22, user decisions): rotor lag, wake transport delay
and the sensor model on; sensor level ramped 0 → 1 over the first 500 Phase 1 iterations;
the bottom drone's latency in e_t (27 dims, no rotor speeds since 2026-11-23); the top
drone on its measured state with the flight gains; the critic on true states; z 8;
action-rate weight 0.05 → 0.1 (under the measured noise the old policy's |Δa| rose ~10×,
which at 0.05 already cost as much as its tracking error); circles mix; Phase 1 3000 iterations; Phase 2 keeps the 0.5 s window.
2026-11-23: π's command window (K = 8), bottom delay 3–8 steps in training, φ's histories
start full. Not done: actuation dead time (user: not needed), the spectral-norm ablation
under noise, ablations of the three 2026-11-23 changes (trained together).

Planned (not yet): **residual mode** (2026-11-20, deferred by the user). `ActionCfg.mode`
= "direct" | "residual". Residual: a geometric controller on the bottom drone with
nominal parameters (own `ControllerCfg`, ki = 0 so it holds no state π cannot see) gives
a_base,t at s_t; π outputs d_t and the env applies a_t = clip(a_base,t + s·d_t).
- Composed in the env, at the per-motor level: the RL action stays d ∈ [−1, 1]⁴ in both
  modes (same Gaussian, σ, clamping); a_{t-1}, φ's history and the action-rate penalty
  keep the applied command. π gets a_base,t as an extra input; its output starts at 0
  (= the controller) instead of hover; σ₀ in throttle units is divided by s.
- s = 0.5 (±184 rad/s): the default wake takes 33 % of the lift at 0.5 m directly below;
  with +15 % mass and −10 % motors the residual alone needs Δa ≈ 0.43, so 0.3 is too small.
- Optional reward term |d| to keep π close to the controller.
- Evaluation baseline: the controller alone (d = 0).

Planned (not yet): **bottom trajectory tracking**. The flat-reference plumbing is in
place; `Scenarios.bottom_reference(t)` returns hover, or the horizontal circles of the
circle scenarios (which need none of the items below). Before general trajectories train:
- Bottom path kinds in `Scenarios`. Top paths are absolute (placed around the fixed
  target); once the bottom drone moves, encounters must be placed on its path (e.g. a
  sampled crossing time), or the wake will mostly miss it.
- Thrust magnitude: R_ref holds the direction of acc_ref + g e₃ but not its length, so a
  vertical acceleration of the reference reaches π only through a growing vel_err. Add
  |acc_ref + g e₃| / g (1 dim, constant 1 in hover) to x̃_t.
- Reset around the reference at t = 0 including its attitude R_ref(0) (now: level).
- Yaw: the reference keeps yaw = 0. A nonzero yaw needs either a yaw-relative x̃_t or all
  observations of both drones in the reference heading frame.

Planned (not yet): **adaptation-module memory (GRU)**. Episode constants (the drone's
parameters, the wake's settings, the delay scale) need evidence accumulated over the
episode: a sliding-window CNN forgets the wake's settings once an encounter leaves its
window, and measuring the delay means pairing events seconds apart. Design:
- Each step's [bottom step, top step] → small per-step MLP embedding → **GRU**, hidden state
  carried across steps and reset at episode start → ẑ_t; optionally a short 1-D CNN over
  the recent window alongside, for the fast-changing downwash part of z. The GRU ingests
  every policy step (250 Hz, one GRU step each); ẑ is read out at φ's rate (125 Hz).
- If z is later split (e.g. drone vs wake heads, for ablations), the drone part must still
  be able to discount the wake (a sag is mass or wake): it needs the top drone's data or
  the wake estimate as input.
- Env: the long (~300-step) history buffers become unnecessary; the GRU needs the current
  step + its hidden state (and a short window if the CNN branch is used).
- Training: DAgger as before; store GRU hidden states in the rollouts and use truncated
  backpropagation through time over rollout chunks.
- Ablations: GRU vs RMA's 1-D CNN over a fixed window; φ with the bottom history only vs
  both histories (does identifying the drone need knowledge of the wake?).

Planned (not yet, next step): **contact between the drones** (2026-11-29, user), toward
docking. The bottom drone must stay stable at very close range and through contact.
- Physics: only the two frame boxes (0.30 × 0.30 × 0.16 m) collide in MuJoCo now; arms and
  rotors are visual only, and the collision ellipsoid ends the episode long before the
  frames can touch. Add collision geometry for the arms / rotor discs and drop the
  collision termination (crash = flip, above), so the drones can touch and push.
- Scenarios with gaps down to contact (training now starts at dz 0.5 m; `Scenarios`
  asserts dz > `start_clearance` × r_z), e.g. the top drone descending onto the bottom one.
- Open: the downwash model below a 0.5 m gap, the reward near and in contact (tracking vs
  holding still), whether e_t / φ need the contact force, `nconmax` / `njmax`.

Open (tagged `[CONFIRM]` in `configs/default.py`):
1. Action = per-motor normalized throttle, mapped linearly to rotor speed (as in PX4 direct
   actuator control). Hover ≈ −0.08.
2. 15 s episodes.
3. Nominal mass 3.25 kg / inertia 1.5 × CAD; randomized mass ×[0.85, 1.15], motor k_f ×[0.9, 1.1]
   per rotor, gust ±4 % weight.
4. Top-drone scenario ranges: vertical gap 0.5–2.0 m, lateral offset 0–0.8 m, speed 0.4–1.0 m/s.
5. Top-drone position gains (dev_CCM has none for X650); attitude gain lowered from the
   dev_CCM k_R = 30 to 20, needed when the rotor lag is on (see `ControllerCfg`).
6. Downwash calibration (below), reward weights.
7. Spectral norm on π (off; ablation) and its bound K = 10; the critic's inputs
   (asymmetric, raw e_t).
8. PPO hyperparameters (`PPOCfg`): rsl_rl defaults, to tune once training runs.

## X650 model (from dev_CCM)

| | Value | Source |
|---|---|---|
| Mass, inertia | 3.25 kg, diag(0.0867, 0.0961, 0.0975) kg m² = 1.5 × CAD | mass: `05_px4_single_drone_x650.py`; CAD inertia: `x650_params.py`; ×1.5: hardware ID 2026-11-10 |
| Rotors | (±0.2299, ±0.2299) m, PX4 Quad-X order, 0.131 m above CoM | `x650_params.py`, isaacflight `x650.yaml` |
| Thrust, yaw torque | f = 4.536e-5 ω², τ_z = 8.366e-7 ω² · dir | MN4014 + 15×5" bench fit |
| Rotor speed | 81.8 (idle) – 817.6 rad/s | bench fit |
| Rotor lag (off for now) | ω̇ = λ(ω_cmd − ω), λ = 10.51 1/s, exact ZOH per physics step | `lagged_thrust_curve.py` |
| Body drag | F = −diag(0.5, 0.3, 0) v_body | Pegasus default `LinearDrag` |

## Downwash model

Two swappable parts (`envs/aero/`), evaluated once per control step:
- **Wake** (`wake.py`): momentum-conserving Gaussian round jet from each top rotor (or one
  merged jet), axis along the top drone's thrust axis; random spread rate and speed gain.
- **Rotor** (`rotor.py`): thrust ratio of each bottom rotor under axial inflow. Default:
  option B, closed-form BEMT at the actual (lagged) rotor speed. Option A, a linear
  efficiency law, is kept for comparison.
- Plus airframe drag in the wake and Ornstein–Uhlenbeck turbulence scaled by wake strength.

Cost at 4096 envs: 0.8–1.0 ms per control step for any variant, vs 2.1 ms for physics.
CFD-grade models cannot run in the loop. They (or flight data) are for calibrating this
model or fitting the learned-surrogate stub (`surrogate.py`).

**Calibration needed.** `inspect_downwash` prints lift loss and tilt torque on a
separation grid. With current defaults (rotor jets, BEMT, random parameters at their
midpoints) the lift loss is still 13–16 % of weight at 3 m below and within 0.5 m
laterally (8–23 % on-axis over the speed-gain range), which is probably too long-ranged.
Needs reference data (published measurements or our own flights); the data should set
the `speed_gain` range, which is wide on purpose until then.
