# Project brief: Build a small world-action model and test when its imagination is trustworthy

**Audience:** An LLM coding collaborator working with Otis, a statistics master's student learning world models, vision-language-action models, and robotics evaluation.

**How to use this document:** Treat it as a project brief and teaching guide, not as an existing repository. The user wants to build and understand the system while continuing to explore research directions. Collaborate interactively; make concrete progress rather than stopping at a plan. Do not assume access to a GPU, a robot, a dataset, or a specific repository. Inspect the available environment first. If compute or time constraints are unknown, start with the CPU-friendly defaults below and tell the user what is being assumed.

## The central idea

Build a small simulated pushing task and train a model that jointly proposes an action sequence and predicts what happens when it is executed. Then execute the *same proposed action sequence* from the same simulator state and measure the discrepancy between the model's imagined future and the actual simulated outcome.

The learning question is: **How do perception, actions, predictions, and feedback fit together in a world-action model?**

The exploratory research question is: **When do pre-execution signals associated with an imagined action–future pair predict actual execution discrepancy or task failure, especially on unfamiliar scenarios?**

This is an **educational, state-based toy WAM**, not a pretrained video foundation model, a modern benchmark result, or a claim about physical-robot performance. Its usefulness is that every stage is observable, inexpensive, and testable. Start small enough that a first run is achievable on a laptop, then offer a deliberate bridge to public datasets and published models.

## Working style for the LLM

- Teach as you build. Use short explanations, diagrams or plots where helpful; connect concepts to what the code is doing. Ask the user for their interpretation at natural checkpoints, without turning every implementation choice into a question.
- Otis knows statistics and is actively learning flow matching, VLAs, joint prediction, latent actions, and sim-to-real evaluation. Explain unfamiliar robotics and ML terms in context. Don't assume an extensive robotics background or oversimplify the statistics.
- Prefer incremental runnable changes. First produce a visual rollout, then data, then a baseline, then predictions and evaluation. Run meaningful smoke tests and show actual outputs. Never invent results, timings, or claims of novelty.
- Explicitly distinguish real evidence, toy results, and hypotheses. Keep a dated research journal: question, intuition, experiment, result, alternative explanations, and next question. A negative result is useful.
- If an existing repository is provided, inspect its conventions and instructions before making changes. Otherwise create a small project in an appropriate user-authorized workspace; do not download huge datasets or start paid GPU runs without checking cost and resources.

## The task: 2D push-to-goal

Use a small 2D simulator with an agent that pushes a movable object to a goal. The environment should be interpretable, resettable, deterministic by default, and render a simple visualization.

A practical CPU-first default is a lightweight custom NumPy environment: a circular agent moves in a bounded square; when it contacts a circular object, apply a documented simple contact rule; the goal is a target region. This is deliberately simplified contact, not a physics simulator. Actions are bounded 2D movement commands. Each transition returns the new state and a success indicator. Keep all dynamics explicit and versioned.

Define the state to include at least agent position, object position, goal position, and any variables the dynamics actually require (e.g., velocities if using inertia). If contact has no velocity or hidden state in this toy, document that assumption. The saved full simulator state must allow restoring the exact initial condition, including random state if applicable.

Implement a scripted behavior policy to produce demonstrations: move behind the object relative to the goal, then push toward the goal. It need not be perfect. Log successes and failures instead of silently treating all examples as expert successes. Validate the controller visually; if it does not produce enough successful data, fix or simplify it before training rather than reporting a failed setup as a model finding.

Optional more realistic stage: [Gymnasium-Robotics FetchPush](https://robotics.farama.org/envs/fetch/push/) uses a simulated robot arm and contact physics, but installation, rendering, and demo collection add complexity. The official [LeRobot PushT training example](https://github.com/huggingface/lerobot/blob/main/examples/training/train_policy.py) and [`lerobot/pusht`](https://huggingface.co/datasets/lerobot/pusht) are additional bridges. Verify current APIs, schemas, action units, image availability, simulator compatibility, and licenses before relying on them. Logged PushT actions alone do not give outcomes for newly generated counterfactual actions.

## Project milestones

### 0. Environment and understanding

1. Inspect Python, available accelerator, and available package versions. Default to Python, NumPy, PyTorch, and matplotlib; avoid GPU-only libraries. Set seeds and record versions.
2. Implement the environment, reset, step, and renderer. Save at least one successful or clearly diagnosed scripted rollout as a plot or animation.
3. Test reset reproducibility, action bounds, state completeness, contact response, success, and termination. Check the same initial state plus actions gives the same rollout in deterministic mode.
4. Explain observation, action, dynamics, state, policy, and closed-loop control using this task.

**Done when:** The user can see a simulated push and explain what inputs and outputs one simulator step has.

### 1. Generate a clean dataset

Collect several hundred episodes initially, increasing only if useful and affordable. Include variety in starting positions and goal positions. Save per episode:

- Full initial simulator state and seed; task goal and scenario metadata.
- At each robot time step: observation/state, action, next state, success and termination; record action units and clipping.
- Collection policy and environment configuration/version.

Split **whole episodes and scenario families before creating sliding windows**. Reserve separate training, validation, in-distribution test, and shifted test splits. Never let overlapping windows from the same episode cross splits. Use training-only normalization; log dimensions and missing values. Define a small action horizon H, initially H=5 or 10, and specify how truncated episode ends are handled (exclude incomplete windows or mask them consistently).

Add at least one defensible shift: e.g., held-out initial positions/goals or a changed contact parameter. Record whether the shift is observable to the model; hidden dynamics parameters make the problem partially observable and results must be interpreted accordingly.

**Done when:** A loader returns matched `(current observation, goal, action chunk, future states)` with verified alignment and no episode leakage.

### 2. Train simple baselines before the joint model

- **Behavior-cloning policy:** An MLP predicts the next action chunk from current observation and goal; train on demonstrations with a clear action loss. Report held-out imitation loss and actual closed-loop task success separately. Similarity to a recorded demonstration is not itself task success.
- **Action-conditioned dynamics:** A separate small model predicts the next state or future trajectory from the current state and a specified action sequence. Train and evaluate on dataset actions with one-step and multi-step errors. Include a persistence baseline that predicts no change.

Use these baselines to understand what changes when prediction and control are combined. Fix validation and evaluate a locked test set. Since pushing can admit multiple valid actions, do not assume low demonstration MSE is the unique route to success.

**Done when:** The baseline can be rolled out in the environment and its results, including failure cases, are saved.

### 3. Build the toy joint-prediction model

Train a compact shared-trunk, two-head network with inputs `(observation, goal)` and outputs `(action chunk, future state trajectory)`. Train with a weighted sum of supervised action loss and future-state loss using the matched dataset. Specify whether the outputs are absolute states or deltas; compute and compare in consistent physical units after de-normalization. Log action loss and state loss separately and vary the loss weight only on the validation set.

Important: a shared trunk and joint loss do **not** guarantee the two outputs are consistent. Nor is this deterministic MLP a modern video diffusion WAM. It is an understandable first system that exposes the coupling problem.

Compare it with the action-only baseline on the same episode conditions and budget. A predictive head might help, hurt, or do nothing. State those possibilities before running the experiment.

**Done when:** The model emits a paired action chunk and imagined future, and the same action chunk can be executed from the corresponding reset state.

### 4. Test prediction–execution discrepancy

For each held-out starting state and goal:

1. Save an ID, full simulator state, goal, and model version.
2. Generate a **paired** proposed action chunk and future trajectory. Store both before executing anything.
3. Reset the simulator to the same saved state. Execute exactly the proposed actions for the corresponding horizon, handling clipping and early termination explicitly.
4. Record the actual future at each matched time step. Compare predicted and actual object positions, agent positions, contact events where available, and final task success. Plot trajectories together and keep timings aligned.

Suggested metrics: mean and maximum object-position error per chunk; final error; contact-event mismatch; and a predeclared task-relevant error threshold. Show error by horizon and task phase (approach versus contact), not only an aggregate. Preserve invalid predictions and failures in the denominator. Explain that failure can occur even with accurate predictions and that static/no-op behavior can be accurately predicted but unhelpful.

**Controls:** (a) persistence/no-motion prediction, (b) randomly mismatched predicted-future/action pairs as a negative control, with an appropriate shuffling strategy and seed, and (c) exact simulator replay as an idealized same-environment reference, if applicable. Note that toy simulator ground truth cannot establish real-world validity.

Also evaluate full **closed-loop task success**: execute the specified portion of a chunk, observe the new state, and replan. Log only the actually executed actions and compare them with the corresponding forecast portion. Describe short open-loop forecast evaluation and closed-loop policy evaluation separately.

**Done when:** The user can inspect a plot or animation of an imagined path, the paired action, and the executed outcome for both a success and a failure.

### 5. Statistics and research exploration

Use the episode—not individual frames—as the primary unit for uncertainty; bootstrap by episode or scenario family as appropriate. Report the number of episodes, shifts, seeds, confidence intervals and effect sizes; do not assume a particular failure rate or promise statistical significance. Prefer paired scenario comparisons when feasible. Record that tuning and repeated exploration can overfit a test set.

Investigate one focused question first:

> Does a pre-execution consistency score distinguish action chunks that will have high prediction–execution discrepancy on held-out scenarios?

Construct a **pre-execution** proxy, for example the distance between the joint model's imagined future and the independent action-conditioned dynamics model's prediction for the same initial state and proposed action. This is agreement between two learned models, not ground truth; correlated errors or out-of-distribution inputs may make both wrong together. Compare with simple baselines, such as action magnitude, imagined progress, and a constant predictor. Use the actually executed simulation outcome for post-execution labels.

Define the target before fitting a risk model: e.g., whether the chunk's trajectory error exceeds a predeclared threshold. Train/calibrate only on training/validation episodes, then assess on held-out episodes and a distinct shift. Show reliability plots or Brier score for probability predictions, and precision–recall or recall at a fixed alert budget for ranking. Clearly distinguish calibration from ranking, provide uncertainty, and report class prevalence. Do not imply that retrospective error itself can warn before action.

Be careful with multimodal samples: jointly sampled futures may come with different actions, so their spread is not automatically uncertainty about the outcome of one fixed action. A fixed-action conditional predictor or carefully designed experiment is needed for that claim.

Keep a hypothesis notebook; explore ideas such as contact-weighted discrepancy, false reassurance on static predictions, miscalibration under shifted friction, and whether consistency adds information beyond predicted progress. These are candidates for investigation, not automatically novel contributions.

## Optional: learn flow matching by implementing it

Only after the deterministic setup works, add a small flow-matching version if compute and user interest permit. Pack a matched action chunk and future-state trajectory into one normalized vector `y1`; sample Gaussian noise `y0` of the same shape and independent `t ~ Uniform(0,1)`; form `yt = (1-t)y0 + t*y1`; train a conditional velocity network to predict `y1-y0` from `(yt, t, observation, goal)` using MSE. Generate a joint pair by starting at fresh noise and numerically integrating the learned velocity from t=0 to 1; keep the generated action and future in the same sample. Record the integration method and step count.

Explain that flow time is a generation coordinate, whereas the action horizon is physical/simulator time. Check shapes, normalization, deterministic seeds, timestep endpoints, and that outputs remain finite. The vector is an action/state toy representation; it is not a pretrained diffusion transformer or video WAM. Flow matching may not improve this toy experiment; compare it fairly, using the same held-out scenarios and recording compute.

## How to connect this to current research

Read papers as architecture and evaluation references, and verify any newer work before making a novelty claim:

- [Motus: A Unified Latent Action World Model](https://arxiv.org/abs/2512.13030): three experts, multiple modes, and motion-derived latent actions. Compare its pretrained video models with the toy's state vectors.
- [DreamZero: World Action Models are Zero-shot Policies](https://arxiv.org/abs/2602.15922): joint video/action prediction with a pretrained video backbone. Its [official repository](https://github.com/dreamzero0/dreamzero) documents multi-GPU requirements for its supplied setup. Do not promise it runs on a laptop.
- [BagelVLA](https://arxiv.org/abs/2602.09849): language planning, visual forecasting, and actions. Identify what is generated and in what sequence rather than assuming all WAMs share one architecture.
- [Is the Future Compatible?](https://arxiv.org/abs/2605.07514): direct prior work on action–state consistency and success; discuss the deceptively consistent static-failure case.
- [Seeing Through the Illusion](https://arxiv.org/abs/2611.03585): candidate selection with multiple scores; do not attribute its full performance gain to the consistency score alone.
- [WorldOracle](https://arxiv.org/abs/2610.18826): compares action-conditioned predictions with matched real executions. It is related but not automatically the same as testing jointly generated video and actions.
- [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747): original flow-matching formulation; the optional straight-line version is a pedagogical special case.
- [NVIDIA WAM overview](https://developer.nvidia.com/blog/pretrained-to-imagine-fine-tuned-to-act-the-rise-of-world-action-models/): use its categories as a reading map, not as proof of superiority.

At each reading session, record: input, outputs, architecture, training objective/data, evaluation setup, and what the paper does *not* establish. Distinguish perception quality, action–future consistency, actual task success, policy ranking, and real-world calibration.

## Deliverables and acceptance criteria

1. Runnable source with setup and a small CPU smoke-run command, a reproducible configuration, dependencies, and a README.
2. A generated episode with a visual rollout; a saved trajectory dataset and documented split manifest; baseline and joint-model checkpoints; evaluation outputs with tables/plots; and a short research journal.
3. Automated tests for reset/replay reproducibility, time alignment, split isolation, correct pairing of generated actions and futures, normalization, and metrics on hand-constructed cases.
4. A report clearly stating actual experimental results, uncertainty and sample sizes, where the data came from, task and compute limitations, and the next research question. Never label a toy result as state of the art or physical-robot evidence.

Keep these deliverables proportional: aim for a minimal vertical slice first, not a polished framework. The user requested a way to learn and explore, so explain the reason for each component as it appears.

## First interaction

Start by briefly explaining the 2D pushing idea, checking the available working directory and hardware, and proposing the first milestone: build and visualize the environment. If the user has a strong preference for a real robot, public data, or a particular framework, adapt the project. Otherwise proceed with the CPU-first default. Ask at most the most useful open question while continuing any independent setup work.
