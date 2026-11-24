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

---

## 2026-11-23 — Milestone 1: dataset and splits

**Decision (with Otis).** Build both shifts; analyse the **heavy object** first because
it is hidden from the model: inputs look in-distribution, yet the dynamics differ.
That is the case where an imagined future can be confidently wrong.

**Experiment.** `scripts/make_dataset.py` (σ=0.01 action noise, H=10, ~1.4 s on CPU).

**Result [toy result].**

| split | episodes | steps | windows | contact steps | demo success |
|---|---|---|---|---|---|
| train | 600 | 20,084 | 20,084 | 40.4% | 100% |
| val | 100 | 3,317 | 3,317 | 39.9% | 100% |
| test_id | 100 | 3,192 | 3,192 | 42.4% | 100% |
| test_heavy | 100 | 4,519 | 4,519 | 55.1% | 100% |
| test_goal_region | 100 | 3,586 | 3,586 | 41.6% | 100% |

No NaNs. Mean object displacement over a full 10-step window starting in the push
phase: train 0.266, heavy 0.140 (about half, as `push_gain=0.5` implies). For
approach-phase windows: 0.055 vs 0.028. These start with no contact, so the object only
moves if contact begins later in the window.

**Design notes.**
- Hold padding instead of dropping incomplete windows. Dropping would remove every
  state within 10 steps of success, which is exactly where a policy must learn to stop.
- Heavy episodes are longer (the demonstrator is closed-loop and compensates). A learned
  model that predicts *train* dynamics should overestimate object progress on heavy
  episodes during contact and be roughly right during approach **[hypothesis]**.
- In `test_goal_region`, only 1/100 objects start inside the box, versus 92/600 (15%) in
  train. This is a side effect of the 0.25 minimum object–goal distance, so this shift
  changes the object-start distribution as well as the goals.

**Next question.** Milestone 2: how much of a behaviour-cloning policy's closed-loop
success survives on each split, and how does a dynamics model's error grow with horizon
and phase compared with a "nothing moves" (persistence) baseline?
