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

---

## 2026-11-23 — Visualizing the splits and the hidden shift

**Tool.** `scripts/export_explorer.py` → `viz/explorer_data.json`, drawn by `viz/explorer.html`
(published privately as an interactive page). All numbers come from the Python simulator.
Every exported episode is checked to replay exactly before export.

**Otis's prediction (recorded before seeing the chart).** On `test_heavy`, dynamics-model
object error should concentrate later in the 10-step window, and during pushing.

**Experiment.** For every window in each test split, replay the same 10 actions from the
same start state with training physics (`push_gain=1`). This is a *perfect training-world
model*: an upper bound on how good any model trained on this data could be. Compare it with
persistence (nothing moves). Mean object-position error per step ahead, with 95% bootstrap
CIs that resample episodes.

**Result [toy result].** `test_heavy` (100 episodes):

| window starts in | windows | error at k=1 | k=5 | k=10 |
|---|---|---|---|---|
| push | 2,465 | 0.014 | 0.065 | 0.114 |
| approach | 2,054 | 0.000 | 0.007 | 0.034 |

On `test_id` and `test_goal_region` the perfect training-world model has zero error, by
construction (same physics), so any error a learned model makes there is its own.

- The prediction about phase holds: error is much larger in windows that start mid-push.
- "Concentrates later" is only half right. For push windows the error starts at the very
  first step and grows almost linearly (~0.011 per step), because every contact step adds
  the same overshoot. For approach windows it is near zero for the first steps and appears
  only once contact begins, so there it really is late.
- **Surprise.** On `test_heavy` the perfect model's mean error equals persistence's at every
  k. That is not a bug. With `push_gain=0.5`, training physics moves the object exactly 2×
  as far (median light/heavy displacement ratio 2.000, 5–95%: 2.000–2.000), so the model
  overshoots by the true displacement and persistence undershoots by the same amount.
  Per-window errors differ by ≤ 0.0035. This is specific to gain 0.5.

**Alternative explanations / caveats.** This is a bound for an *exact* model; a learned model
adds its own approximation error, which may be largest where training data is thin (e.g.
long contact sequences, wall contacts). The persistence tie means persistence is not a
useful contrast at gain 0.5. A second heavy level (e.g. 0.7) would separate them.

**Next question.** Does a learned dynamics model reach the perfect-model bound on `test_id`,
and on `test_heavy` does its error look like the bound, or worse?

---

## 2026-11-23 — Milestones 2–4 (first pass): BC, dynamics, joint model

**Setup.** Added `test_heavy07` (push_gain 0.7, 100 episodes; other splits unchanged).
Three MLPs (3×256, SiLU), Adam + cosine, 40 epochs, best-validation checkpoint, seed 0,
λ=1 for the joint model (not yet tuned). Training: 16 s total on CPU. Evaluation: 5 s.
Closed loop: plan H=10, execute E=5, replan; 100 episodes per split, same start states for
both policies. Futures predicted as deltas, all errors in arena units after de-normalization.

**Question.** Before running: the joint model's imagined future might be better, worse or no
different from a separate dynamics model, because nothing forces it to match its *own*
proposed actions. Task success might also be unaffected by the hidden shift, because replanning
corrects errors.

**Result [toy result], object error at k=10 steps (episode-bootstrap means).**

A. Dynamics model on demonstration actions (dataset windows):

| split | learned dynamics | perfect train-world | persistence |
|---|---|---|---|
| test_id | 0.017 | 0.000 | 0.118 |
| test_heavy07 | 0.040 | 0.038 | 0.090 |
| test_heavy | 0.074 | 0.077 | 0.077 |
| test_goal_region | 0.025 | 0.000 | 0.112 |

C. On the joint model's own closed-loop chunks (imagined future vs. what its proposed actions did):

| split | joint imagination | dynamics model, same actions | persistence | chunks |
|---|---|---|---|---|
| test_id | 0.015 | 0.038 | 0.110 | 671 |
| test_heavy07 | 0.029 | 0.055 | 0.084 | 830 |
| test_heavy | 0.051 | 0.083 | 0.071 | 952 |
| test_goal_region | 0.022 | 0.031 | 0.108 | 767 |

B. Closed-loop success: 100% for BC and joint on every split at E=5. At E=10, joint 99%
on test_heavy and BC 96% on test_goal_region; everything else 100%.

**Bug found and fixed.** The first evaluation replayed the whole 10-step chunk even when the goal
was reached mid-chunk, pushing the object past the goal. The model, trained on hold-padded
data, imagined "stop at the goal". That inflated test_id imagination error from 0.015 to 0.039.
The replay now holds the state after success (`replay_actions(..., hold_after_success=True)`),
the same convention as the dataset.

**Interpretation.**
- The learned dynamics model's heavy-split error is almost entirely the hidden physics
  (it tracks the perfect train-world bound).
- **Hypothesis rejected:** "joint imagination looks better on heavy because it under-predicts
  motion". On test_id its imagined object displacement / actual = 1.00 [0.99, 1.01]; no shrinkage.
- **Surprise:** on the joint model's own chunks, the *dynamics model* over-predicts object
  displacement by 25% even in-distribution (ratio 1.25 [1.21, 1.29]) and is worse than
  persistence on test_heavy. Likely cause **[hypothesis]**: the joint model's actions are smoother
  than the noisy demonstrations, so they are off-distribution inputs for the dynamics model.
  This matters for Milestone 5. "Imagination vs. dynamics-model agreement" compares two learned
  models, and here the reference model is the less accurate one.
- Task success is not a usable failure label in this toy: closed-loop replanning absorbs the
  shift. Chunk-level imagination error is (plenty of variation, ~670–950 chunks per split).

**Caveats.** One training seed; λ not tuned on validation; chunks within an episode are
correlated (intervals resample episodes); the joint model's closed-loop chunks visit different
states on each split, so columns in table C are not paired across splits.

**Next question.** Milestone 5: on held-out chunks, does a pre-execution score (imagination vs.
dynamics disagreement, imagined progress, action magnitude) rank which chunks will have
imagination error above a predeclared threshold? Predeclare the threshold and the splits first.

---

## 2026-11-23 — Milestone 4b: flow-matching WAM with separate noise clocks

**What was built.** `wam/flow.py`: one network (4×512 MLP, 862k params) predicts the flow
velocity for the packed vector [10 actions | 10 future deltas]. Following Unified World Models,
actions and future have separate flow times (t_a, t_s). Training draws each clock independently:
pinned to 1 with p=0.15 (given), to 0 with p=0.10 (ignored), else uniform. Sampling: Euler,
20 steps. One trained model gives four modes: joint, dynamics (t_a=1), inverse dynamics (t_s=1),
policy (t_s=0). Training: 300 epochs, 77 s CPU. Validation loss was still falling slowly at
epoch 300.

**Question.** Does a generative joint model with built-in dynamics behave differently from the
deterministic two-head model, and do its pre-execution signals warn under a hidden shift?

**Result [toy result], validation windows, object error at k=10.**
- Dynamics mode on demonstration actions: 0.014 (1 sample), 0.010 (mean of 8), vs. 0.016 for
  the dynamics MLP. Inverse mode: actions inferred from a recorded future reproduce it to 0.007.
- Joint mode: imagination vs. executing its own sampled actions 0.027 (MLP joint: 0.015).
  Fewer Euler steps lowered this error (5 steps: 0.021, 40 steps: 0.028).

**Result [toy result], closed loop (E=5, 100 episodes per split), object error at k=10:**

| split | flow: imagined vs actual | flow: imagined vs own dynamics mode | flow dyn-mode spread (K=4) | MLP joint: imagined vs actual |
|---|---|---|---|---|
| test_id | 0.028 | 0.014 | 0.009 | 0.015 |
| test_heavy07 | 0.043 | 0.014 | 0.009 | 0.029 |
| test_heavy | 0.064 | 0.014 | 0.009 | 0.051 |
| test_goal_region | 0.030 | 0.014 | 0.009 | 0.022 |

All CIs (episode bootstrap) are within ±0.003 of these means. Closed-loop success: 100% for
BC, MLP joint and flow on every split.

**Interpretation.**
- The flow model's imagination agrees with its own dynamics mode and with the separate dynamics
  MLP: three predictors give nearly the same error on its chunks. Its (action, future) pairs are
  *coupled* in the way a WAM should be. The deterministic joint model's imagination is closer to
  reality but *less* tied to an action-conditioned prediction of its own actions. "Better
  forecast" and "more self-consistent" are not the same property.
- **Deceptive consistency, measured on averages:** under the hidden heavy shift the flow model's
  actual error rises 0.028 → 0.064, while both pre-execution signals (self-consistency 0.014,
  sample spread 0.009) do not move at all. A model trained on one physics is confidently and
  consistently wrong about another. This matches the warning in the brief and the static-failure
  discussion in *Is the Future Compatible?* in spirit, but here it is a toy result.
- **Hypothesis:** the flow joint error is higher than the MLP joint error because each sample
  draws one noisy demonstrator-like plan, and the paired future is not perfectly coupled to that
  particular noise. Fewer Euler steps (more averaging) reduce the error, consistent with this.

**Caveats.** Aggregate means only. Milestone 5 asks whether these signals *rank* individual
chunks, which can work even when the averages don't move. One seed per model; flow undertrained
(loss still falling); dynamics-mode spread uses K=4 samples.

**Next question.** Milestone 5, with predeclared target and splits: on held-out chunks, does
self-consistency, sample spread, MLP-vs-flow disagreement, imagined progress or action magnitude
rank chunks whose imagination error exceeds a threshold? Separately for test_id and test_heavy.

---

## 2026-12-07 — Milestone 6 (pilot): a policy space

**Question.** If every policy becomes a point (a "fingerprint": its actions on a fixed set of
probe states), does nearness in that space predict nearness in closed-loop performance, well
enough to estimate a new policy's performance without running it? Does that still hold under
the hidden heavy shift?

**Why.** All three trained policies hit 100% success on every split, so success rate can't
tell them apart. The pilot builds a *population* of deliberately varied policies and uses a
continuous score: steps to goal, with failures counted as the 120-step limit (lower is better).

**Design (fixed before running).**
- Population: BC and joint models over a grid of training-data fraction × epochs × seed, plus
  the scripted demonstrator at three noise levels and the existing bc / joint / flow checkpoints.
- Ground truth: closed loop (plan 10, execute 5) from the same 100 start states per split, for
  test_id, test_heavy07, test_heavy and test_goal_region.
- Fingerprint: mean first action on 256 probe states drawn from test_id windows, and separately
  256 from test_heavy windows (deterministic models: the action; flow: mean of 8 samples;
  scripted: the noise-free action with the recorded phase).
- Evaluation: leave-one-*configuration*-out (all seeds of a configuration held out together,
  otherwise a seed twin is a trivial near neighbour). Predictors of each split's score: the
  population mean; offline validation loss; fingerprint distance to the scripted policy;
  k-nearest-neighbour regression on fingerprints. Metrics: RMSE and Spearman correlation.

**Predictions [hypothesis], written before running.**
1. In-distribution, kNN on ID fingerprints beats the population mean and offline validation loss.
2. On test_heavy, ID-probe fingerprints predict worse than they do on test_id, and heavy-probe
   fingerprints recover some of the gap.
3. A first-moment fingerprint cannot separate the scripted policy from its noisy versions, so
   their scores will differ while their fingerprints coincide.

**Experiment.** `scripts/policy_space.py` (56 s CPU). 54 policies: 48 grid (bc/joint ×
data fraction {0.03, 0.1, 0.3, 1.0} × epochs {2, 8, 30} × seed {0, 1}), scripted at noise
{0, 0.01, 0.02}, and bc_v1 / joint_v1 / flow_v1. Outputs in `outputs/policy_space/`.

**Result [toy result], whole population (48 grid policies, leave-one-configuration-out).**

| split | score range (steps) | kNN, ID fingerprint (Spearman) | offline val loss | distance to scripted |
|---|---|---|---|---|
| test_id | 26.9–120 | +0.96 | +0.96 | +0.97 |
| test_heavy | 38.2–120 | +0.96 | +0.97 | +0.97 |
| test_goal_region | 30.1–120 | +0.95 | +0.92 | +0.91 |

The population-mean baseline scores Spearman −0.99. This is a leave-one-out artefact: holding
out a high score lowers the mean of the rest, so its prediction moves opposite to the truth.

**Result [toy result], competent policies only (18 with ≥ 99% success on test_id).**

| split | kNN, ID fingerprint | kNN, heavy fingerprint | distance to scripted | val loss (grid only) |
|---|---|---|---|---|
| test_id | +0.05 | −0.01 | +0.54 | +0.82 |
| test_heavy | −0.13 | −0.15 | +0.54 | +0.84 |
| test_goal_region | +0.32 | +0.33 | +0.62 | +0.96 |

- Rank of competent policies across splits: Spearman(test_id, test_heavy) = +0.90. The heavy
  shift slows every policy by about 15 steps but barely reorders them.
- Noise in the ground truth: one policy's mean score has SE ≈ 1 step, while the learned
  competent policies span only 31.4–35.1. Paired differences on the shared start states are far
  more precise: joint_v1 − bc_v1 = −0.02 ± 0.09, flow_v1 − bc_v1 = +3.74 ± 0.31.
- Scripted noise 0 / 0.01 / 0.02: fingerprint distance exactly 0 between all three, scores
  26.9 / 31.9 / 44.4.

**Verdict on the predictions.**
1. *Partly true, but trivially.* The population has essentially one axis of variation
   (trained enough vs. not; PC1 = 65% of variance), and any proxy for "how trained" ranks it.
   Among competent policies fingerprint kNN carries no rank information (+0.05), while offline
   validation loss still does (+0.82).
2. *Not testable with this population.* The shift doesn't reorder the policies, so there is
   no reordering for heavy-state probes to detect.
3. *Confirmed.* A mean-action fingerprint is blind to action noise, which is worth 17 steps here.

**Alternative explanations.** The competent learned policies may differ by less than the
evaluation noise, so "fingerprints fail within the competent group" could partly be "there is
almost nothing to rank". The uniform average over probe states weights all states equally,
though only a few (near contact, during alignment) decide performance. 256 probes, one probe
seed, k = 3, a single draw of 100 start states.

**What this suggests [hypothesis].**
- **The population is the experiment.** A study of policy space needs policies that differ in
  ways that matter differently under shift: different strategies, policies trained on heavy
  data, conservative vs. aggressive pushers. Otherwise every metric looks good.
- **Weight the distance by consequence.** The performance difference lemma (Kakade & Langford,
  2002) says J(π′) − J(π) = (1/(1−γ)) E over s ~ d^{π′} of A^π(s, π′(s)): action differences
  matter in proportion to their advantage, on the states the policy actually visits. That
  suggests a fingerprint distance weighted by advantage or by a world-model estimate of
  consequence, rather than a uniform average.
- **Use distributional fingerprints** (mean + spread, or an energy distance between action
  samples) so stochastic policies aren't collapsed to their means.
- **Use paired comparisons** as ground truth, not separate per-policy means.

**Next question.** With a population built to contain shift-induced reorderings, does a
consequence-weighted policy distance predict paired performance differences better than a
uniform fingerprint and better than offline validation loss?

---

## 2026-12-07 — Milestone 7 (pilot): best-policy identification as a bandit problem

**Question.** Treat each policy as an arm and each closed-loop episode as a pull. How many
episodes does fixed-confidence ε-best identification need, and how much does pairing (running
all active arms from the same start state each round) save?

**Experiment.** `scripts/bandit_eval.py`, `wam/bandits.py`. Reward table: all 54 Milestone-6
policies × 1000 fresh in-distribution start states (seeds from 50,000,000, goals outside the
held-out box) at push_gain 1.0 and 0.5. Reward = 1 − steps/120. Successive elimination with
empirical-Bernstein bounds, union-bounded over arms and rounds, δ = 0.05; unpaired vs paired
(paired bounds on per-state differences to the empirical leader). 30 replications, pulls sampled
from the table with replacement.

**Result [toy result], median episodes to stop, id split (heavy split is similar).**

| arm set | K | ε = 2 steps: unpaired / paired | ε = 0.5 steps: unpaired / paired |
|---|---|---|---|
| all 54 (scripted is best by 5.3 steps) | 54 | 69,838 / 52,371 | 80,254 / 59,600 |
| learned only | 51 | 318,510 / 164,356 | 1,328,325 / 433,836 |
| learned, competent | 15 | 293,356 / 147,202 | 1,301,618 / 402,236 |

Every run returned an ε-best arm (100%). Some unpaired runs hit the 200k-round cap at ε = 0.5.

**Findings.**
1. Pairing saves 1.3× on the easy instance and 2–3.4× on the near-tied ones. The saving grows as
   the problem gets harder.
2. **The absolute numbers are absurd, and the confidence bound is the reason.** Scripted vs.
   scripted_n0.01 differ by 5.31 steps with paired-difference SD 3.11 steps. A plain paired
   z-test (α = 0.05, power 0.9) needs about 3 episodes per arm (unpaired: 53). The bandit run
   used ~1,000 per arm. At t = 500 rounds the empirical-Bernstein radius is 0.9 steps from the
   variance term and **30.3 steps from the range term** 3bL/t. The range term (rewards span
   0–120 steps, differences span ±120) and the union over rounds (L ≈ 21) dominate. Pairing
   shrinks only the variance term, which is why its saving is capped.
3. Near-ties are real. The best learned policies (joint_v1 33.97, joint_f1.0_e30_s1 33.97,
   bc_v1 34.03 steps) are effectively identical, so ε is essential.
4. **Flaw in my own baseline.** The "uniform" reference column in `results.json` checks the
   stopping rule repeatedly (every 50 episodes) with a δ/K bound that isn't corrected for
   peeking. It is not a valid procedure. It looks cheaper than elimination on the competent set
   only because its log factor is smaller. Don't use that column until it's fixed.

**Next question [hypothesis].** Replacing the empirical-Bernstein bound with tighter anytime-valid
confidence sequences (betting-based, Waudby-Smith & Ramdas; or asymptotic confidence sequences)
should cut the episode counts by one or more orders of magnitude, and should let pairing's
variance reduction show through. Measure: episodes to stop, and coverage/error rate over many
replications, against the oracle z-test sample size as a lower reference.

---

## 2026-12-07 — Quick measurement: selection bias when picking the best policy

**Question.** If you pick the policy with the best score from n trials each among K candidates,
how far is the chosen policy's true score from the score it was picked on?

**Experiment.** Reward table from Milestone 7 (51 learned policies × 1000 start states). Draw K
policies, estimate each from n random normal-weight start states, choose the fewest mean steps.
Compare with the chosen policy's true mean, on normal objects and on heavy ones. 3000 repetitions
per cell. Inline script; not yet a saved script.

**Result [toy result].** Bias = true steps − estimated steps for the chosen policy.

| K | n = 5 | n = 10 | n = 30 | n = 100 | regret at n = 5 | bias deployed heavy, n = 5 |
|---|---|---|---|---|---|---|
| 5 | +3.00 | +1.90 | +1.03 | +0.34 | 0.80 | +15.1 |
| 15 | +5.38 | +3.77 | +1.97 | +0.88 | 1.01 | +18.0 |
| 51 | +8.44 | +6.00 | +3.34 | +1.58 | 1.10 | +21.0 |

SE ≤ 0.15 steps everywhere.

**Interpretation.**
- The winner's curse is clearly measurable: the bias grows with K and shrinks roughly like 1/√n.
- **Selection damages the estimate far more than the choice.** The chosen policy is only about
  1 step worse than the true best (many near-ties), but its reported score is up to 8 steps too
  optimistic.
- Under the heavy shift, the shift itself (about +12 steps) and selection (up to +9 steps) add up.
- The proxy here is unbiased per policy, so this is the *noise-only* curse. A world-model proxy
  adds systematic errors that may correlate with the policies, which is the more interesting
  case to measure next.
