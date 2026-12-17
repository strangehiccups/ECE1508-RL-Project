# ProxQuadRMA: Rapid Motor Adaptation for Close-proximity Quadrotor Flights

This project uses a rapid motor adaptation (RMA) framework to fly a drone that tracks a reference while another drone flies overhead and pushes air down onto it. A neural network flies the bottom drone directly using rotor thrust commands. It is trained with reinforcement learning in two phases:

- **Phase 1:** PPO trains the base policy π and an encoder μ. μ compresses privileged simulator values (mass, motors, gust, wake strength) into a short vector z.
- **Phase 2:** an adaptation module φ learns to estimate z from the last 0.5 s of both drones' states, so the policy can fly without privileged values.

<p align="center">
  <img src="docs/framework_overview.png" alt="RMA framework: in Phase 1 the encoder μ turns privileged values e into z for the policy π; in Phase 2 and deployment the adaptation module φ estimates z from the history of measured states" width="500">
</p>

Simulation runs on MuJoCo Warp, with thousands of environments in parallel on the GPU.

## Setup

```bash
cd code
uv sync                    # creates .venv (Python 3.14, PyTorch, MuJoCo Warp) from uv.lock
sudo apt install ffmpeg    # only needed for videos
```

If you don't use uv, run `pip install -r requirements.txt` in a Python 3.14 environment.

Training needs an NVIDIA GPU. Evaluation, figures and videos also run on CPU, just more slowly.

## Run

Open `code/main.ipynb` from `code/`, select the `.venv` kernel, and run all cells. The notebook runs the full pipeline: **Phase 1 → Phase 2 → evaluation → figures → reward curves → videos**.

- The trained weights are already in `code/runs/phase1_default/` and `code/runs/phase2_default/`, so the notebook skips both training steps by default and goes straight to evaluation.
- `QUICK = True` runs a tiny version of every step (a few minutes) to check that everything works. Its outputs go to `code/runs/quick_*`.
- `FORCE = True` redoes steps whose output already exists.

Each notebook step calls a script and prints the command it runs. 

## Code structure

```
code/
├── main.ipynb            runs the whole pipeline
├── runs/                 checkpoints, TensorBoard logs, evaluation results, figures, videos
└── ProxQuad/
    ├── configs/default.py    every setting (see "Tuning" below)
    ├── assets/               MuJoCo model of the two drones
    ├── envs/                 environment: drones, scenarios, randomization, downwash model, rewards
    ├── models/               networks: policy π, encoder μ, adaptation module φ
    ├── algos/                training: phase1.py (PPO), phase2.py (φ regression)
    ├── eval/                 evaluation rollouts, metrics, report figures, reward curves, geometric baseline
    ├── utils/                rotation math, running normalizer
    └── scripts/              entry points: train_phase1/2, evaluate, view_episode
```


## Tuning the configuration

All settings live in `code/ProxQuad/configs/default.py` as dataclasses. To change one, edit its default value there. The main groups:

| Class | What it controls |
|---|---|
| `TopPathCfg.scenario_probs` | training mix of scenarios (weight per scenario, 0 = not used) |
| `TopPathCfg`, `CircleCfg`, `ShuttleCfg`, `Figure8Cfg` | geometry and speed of each scenario |
| `RandomizationCfg` | domain randomization ranges: mass, inertia, motors, centre of mass, gust |
| `WakeCfg`, `RotorCfg`, `AeroCfg` | downwash strength and shape, turbulence, `enabled` switch |
| `RewardCfg` | reward weights: tracking, attitude, action smoothness, crash penalty |
| `TerminationCfg` | crash conditions: height, position error, tilt, drone-to-drone collision |
| `PPOCfg`, `Phase1Cfg` | PPO hyperparameters, z size, rollout length, snapshot interval |
| `Phase2Cfg`, `AdaptationCfg` | φ architecture, learning rate, history length |
| `PolicyCfg`, `CriticCfg`, `EncoderCfg` | network sizes and activations |
| `SimCfg` | number of environments, episode length, control rate |

Things to know when changing settings:

- **Use a new run folder.** Change `PHASE1` / `PHASE2` in the notebook's settings cell (e.g. `runs/phase1_bigwake`) so the provided weights are not overwritten.
- **Environment settings apply everywhere.** Phase 2, evaluation and `view_episode` all rebuild the environment from `default.py`. Keep environment settings the same as when Phase 1 was trained. If you change them, retrain both phases.
- **Phase 2 starts from a Phase 1 snapshot.** `PHASE1_SNAPSHOT` in the notebook chooses which one (`model_<it>.pt`, saved every 500 iterations). We pick the snapshot with the fewest crashes, not the last one.
- **Evaluation scenarios are set in the notebook.** `EVAL_SCENARIOS` and `VIDEO_SCENARIOS` override the training mix: evaluation weights its scenarios equally.

## Outputs

| What | Where |
|---|---|
| checkpoints, TensorBoard logs | `code/runs/<run>/` |
| evaluation numbers and plots | `code/runs/<phase 2 run>/eval/` |
| report figures | `code/runs/<phase 2 run>/result_analysis/` |
| videos | `code/runs/<phase 2 run>/videos/` |
