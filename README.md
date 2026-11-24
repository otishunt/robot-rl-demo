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

## Layout

```
wam/env.py        environment, config, SimState
wam/scripted.py   scripted demonstration policy
wam/rollout.py    closed-loop episode recorder (states[t] --actions[t]--> states[t+1])
wam/render.py     trajectory plot + GIF
scripts/          runnable entry points
tests/            pytest suite
docs/             project brief
```

## Milestones

- [x] 0. Environment, renderer, scripted policy, reproducibility tests
- [ ] 1. Dataset with episode-level splits and a shifted test split
- [ ] 2. Baselines: behaviour cloning, action-conditioned dynamics, persistence
- [ ] 3. Joint action + future model
- [ ] 4. Prediction–execution discrepancy and closed-loop evaluation
- [ ] 5. Pre-execution consistency score as a risk signal

The previous RL demo (Hopper/Walker2d with PPO) is preserved on the local branch `archive/rl-demo`.
