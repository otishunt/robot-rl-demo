# Toy world-action model: push-to-goal

An educational, CPU-only project: a small model that jointly **proposes an action
chunk** and **imagines the future** it will cause in a 2D pushing task, then
executes the same actions in the simulator and measures how far imagination was
from reality. The full brief is in [`docs/project_brief.md`](docs/project_brief.md);
the running research log is [`JOURNAL.md`](JOURNAL.md).

This is a state-based toy, not a video WAM, a benchmark result, or physical-robot evidence.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest                                  # environment tests (<1 s)
python scripts/rollout_demo.py          # scripted pusher demo -> outputs/m0/
python scripts/make_dataset.py          # dataset + splits -> data/push_v1/ (~2 s)
python scripts/train_models.py          # BC, dynamics, joint model -> checkpoints/v1/ (~20 s CPU)
python scripts/train_flow.py            # flow-matching WAM -> checkpoints/v1/flow.pt (~80 s CPU)
python scripts/evaluate.py              # tables + plots -> outputs/eval_v1/ (~35 s)
python scripts/export_explorer.py       # data for viz/explorer.html
```

`rollout_demo.py` flags: `--episodes N`, `--noise STD` (Gaussian action noise),
`--push-gain G` (contact parameter; `0.5` = heavy object), `--out DIR`.
It writes a trajectory PNG, an animated GIF and `summary.json` (config, success
rate, failed seeds, package versions).

## The environment (`wam/env.py`, dynamics `push2d-v1`)

| | |
|---|---|
| Arena | unit square, walls at 0 and 1 |
| State | agent (x, y), object (x, y), goal (x, y), step counter. No velocities: contact is quasi-static, so positions are the complete state. |
| Observation | `[agent_x, agent_y, object_x, object_y]`; goal passed separately |
| Action | agent displacement per step, each component clipped to ±0.03 |
| Contact | if agent overlaps object, object moves along the contact normal by `push_gain × penetration`; leftover overlap stops the agent at the surface |
| Success | object centre within 0.08 of goal → terminate; otherwise truncate at 120 steps |
| Randomness | only in `reset(seed)`; `step` is deterministic. `SimState.to_dict()` restores any condition exactly. |

One simulator step: **in** = current state + 2D action → **out** = next state, plus
`success`, `terminated`, `truncated`, `clipped`, `contact`, and the actually executed displacement.

The scripted policy (`wam/scripted.py`) is closed-loop: an *approach* phase
(detour around the object to the point behind it, opposite the goal) and a *push*
phase (drive through the object toward the goal, re-approaching if misaligned).

## Dataset (`wam/data.py`, `scripts/make_dataset.py`)

Scripted-policy demonstrations with action noise σ=0.01, split by **whole episode**
(each episode = one unique reset seed) before any windows are cut.

| split | episodes | push_gain | goals | shift | shift visible to model? |
|---|---|---|---|---|---|
| train | 600 | 1.0 | outside box | – | – |
| val | 100 | 1.0 | outside box | – | – |
| test_id | 100 | 1.0 | outside box | – | – |
| test_heavy | 100 | **0.5** | outside box | heavier object | **no** (hidden parameter) |
| test_heavy07 | 100 | **0.7** | outside box | somewhat heavier object | **no** |
| test_goal_region | 100 | 1.0 | **inside box** x>0.6, y>0.6 | unseen goal region | yes (goal is an input) |

Windows (horizon H=10): `obs (4)`, `goal (2)`, `actions (H,2)`, `future (H,4)` absolute
agent+object positions at t+1..t+H, and `mask (H)`. Windows that run past the end of an
episode are *hold-padded*: zero actions and repeated final state, mask 0. Zero action
genuinely leaves the state unchanged here, so the padded futures match the simulator.
Normalization (`normalizer.json`) is fit on train only; futures are normalized as
displacements from the current observation. `manifest.json` records seeds, config,
noise, git commit, shapes, NaN counts and success rate per split.

```python
from wam.data import load_windows
w = load_windows("data/push_v1", "train")   # dict of aligned arrays
```

## Layout

```
wam/env.py        environment, config, SimState
wam/scripted.py   scripted demonstration policy
wam/rollout.py    closed-loop episode recorder (states[t] --actions[t]--> states[t+1])
wam/render.py     trajectory plot + GIF
wam/data.py       collection, splits, windows, normalizer
wam/models.py     BC policy, dynamics model, joint WAM; training; physical-units Agent
wam/flow.py       flow-matching WAM; joint / dynamics / inverse / policy modes from one model
wam/stats.py      error metrics, episode-level bootstrap
viz/explorer.html interactive dataset explorer (data from scripts/export_explorer.py)
scripts/          runnable entry points
tests/            pytest suite
docs/             project brief
```

## Milestones

- [x] 0. Environment, renderer, scripted policy, reproducibility tests
- [x] 1. Dataset with episode-level splits and a shifted test split
- [x] 2. Baselines: behaviour cloning, action-conditioned dynamics, persistence
- [x] 3. Joint action + future model
- [x] 4. Prediction–execution discrepancy and closed-loop evaluation
- [x] 4b. Flow-matching joint model (UWM-style: policy / dynamics / inverse dynamics from one model)
- [ ] 5. Pre-execution consistency score as a risk signal

The previous RL demo (Hopper/Walker2d with PPO) is preserved on the local branch `archive/rl-demo`.
