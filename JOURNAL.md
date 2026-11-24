# Research journal

Each entry: question · intuition · experiment · result · alternative explanations · next question.
Evidence labels: **[toy result]** measured in this simulator; **[hypothesis]** not yet tested.

---

## 2026-11-23 — Milestone 0: environment and scripted demonstrations

**Setup.** Apple M4, 16 GB, Python 3.12.7, NumPy 2.5.4, PyTorch 2.15.0 (MPS available,
not needed), matplotlib 3.11.2. CPU-first throughout.

**Question.** Does the scripted pusher produce enough successful, varied demonstrations to train on?

**Intuition.** "Get behind the object, then push" should almost always work in a
frictionless, quasi-static world with no obstacles.

**Experiment.** `scripts/rollout_demo.py`, 500 seeds each, three settings.

**Result [toy result].**

| setting | success | mean steps (successes) |
|---|---|---|
| clean (`noise=0`, `push_gain=1`) | 500/500 | 27.9 |
| action noise σ=0.01 | 500/500 | 33.3 |
| heavy object (`push_gain=0.5`) | 500/500 | 38.1 |

First version of the controller succeeded on only 59% of clean seeds but 100% with
noise. Diagnosis from the failure plot (seed 1): the detour waypoint sat at exactly the
threshold that switches the controller to "go behind", so the agent parked at the
waypoint forever; noise knocked it off. Fixed by moving the waypoint past the
threshold. This was a controller bug, not a property of the task, and would have
been a misleading "failure mode" in the data.

**Alternative explanations / caveats.** 100% success means the demonstrations contain
no task failures. Later failure-prediction work will need failures from the *learned*
policies or from shifts, not from the demonstrator. The heavy-object shift slows
pushing but the closed-loop scripted policy compensates; an open-loop model trained on
`push_gain=1` would not, which is why it is a useful hidden-dynamics shift.

**Next question.** How to build the dataset and splits (Milestone 1): which shift to
hold out (spatial region of goals vs. `push_gain`), and whether to add action noise so
the dynamics model sees off-demonstration actions.
