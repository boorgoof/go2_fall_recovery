# Go2 Fall Recovery benchmark

A fall-recovery ("getup") policy for the Unitree Go2, trained with PPO in Isaac Lab, built from
scratch: Isaac Lab has no getup task, so the initial states, observations, reward, terminations,
success criterion and evaluation are all defined here.  It closes the loop with the companion
project `isaac-quadruped-robustness`: there, the stock walking policies were
measured falling; here, the robot learns to get back up, including from those simulated falls.

A second stage of training with domain randomization (friction, mass, motor strength, action
delay) makes the getup survive 80 ms of delay and friction 0.1, which break the first policies
([Domain randomization](#domain-randomization-p37)).

Everything is simulation. Nothing here was run on a robot, and no sim-to-real claim is made.

Every table below is generated from the CSV files in `results/` by `evaluation/plot.py` and
`scripts/update_readme.py`; none is typed by hand.

<!-- BEGIN:status -->
Evaluated: `dr`: 3 training seeds (0, 1, 2); `dr_gentle`: 3 training seeds (0, 1, 2); `priv`: 3 training seeds (0, 1, 2); `sym`: 3 training seeds (0, 1, 2); 282096 episodes in total. 3 training seeds per variant; the per-seed columns show the seed-to-seed spread.
<!-- END:status -->

## Setup

| | |
|---|---|
| Isaac Lab | tag `v3.0.0` (commit `e3f7d9ff`) |
| Physics | Newton 1.6.1 with the MuJoCo-Warp solver, not PhysX (Isaac Sim not installed) |
| Robot | Unitree Go2, Isaac Lab's asset with its DC-motor model (hip and thigh 23.7 N·m / 30.1 rad/s, calf 45.4 N·m / 15.7 rad/s) |
| RL | rsl-rl-lib 5.5.1, PPO; network sizes and hyperparameters from Isaac Lab's flat Go2 runner except where stated |
| Machine | i7-11700K, 15 GB RAM, RTX 3060 12 GB, Ubuntu 24.04 |

## The task (all of it defined in this repository)

**Physics for whole-body contact** ([results/env/probe_summary.md](results/env/probe_summary.md)).
Isaac Lab's Go2 is set up for walking: contact on the feet. Before writing any reward, a probe
dropped thousands of robots from random orientations: every body touches the ground, at most 52
contact constraints per world, no buffer overflow, no NaN.  Self-collision is switched on (it costs
nothing measurable) and the contact buffers are sized with margin.

**Initial states** ([scripts/make_fallen_poses.py](scripts/make_fallen_poses.py)). Robots dropped
from random orientations (uniform on SO(3)) with random joints and spin, then limp until they stop:
12 104 settled fallen poses.  A limp Go2 ends on its belly (57 %) or its back (43 %); on its side
almost never (4 of 12 104), because its body is wide and flat.  A test set of 200 belly + 200 back
poses was excluded from PPO training. Pilot comparisons used these poses to refine the task,
so they do not provide an independent final test of the design.

**A second test set: simulated falls.** The walking policies of the companion project were re-run in
its three hardest conditions (friction 0.3, 1.5 m/s push, +10 kg); the state 0.5 s after each fall
was captured and re-settled on flat ground: 906 poses, never used in training
([scripts/capture_p2_falls.py](scripts/capture_p2_falls.py)).

**Success** ([configs/task.yaml](configs/task.yaml), fixed before training): the robot is
standing (base ≥ 0.24 m, tilt ≤ 15°, all four feet in contact, base nearly still) for 1 s without
interruption, within a 6 s episode.  The standing reference is 0.270 m; the highest fallen pose is
0.225 m.

**Observations.** Actor: on-board sensors only (IMU angular rate and gravity direction, joint
positions and velocities, previous action), with Isaac Lab's noise levels; no base velocity, no
height.  Critic (variant `priv`): the same without noise, plus base velocity, base height and the
contact force on every body.  Variant `sym`: the critic reads the actor's observations.

**Actions.** Joint position targets, scale 0.5 rad, clipped to ±3 rad around the default pose, 50 Hz.

**Reward** ([getup/mdp.py](getup/mdp.py), [getup/env_cfg.py](getup/env_cfg.py)).  Progress
terms in [0, 1]: upright (1), base height × uprightness (1), posture close to standing, only when
upright (0.5), the instantaneous success criterion (2).  Regularization: torque², joint
acceleration², action rate², joint limits, joint speed above the motor limit, trunk impacts above
150 N.  Terminations: time-out, and invalid state (thrown above 1 m or NaN).

**Initial-state mix.** Half of the training episodes start from a settled pose of the training
set, half from a drop in mid-air (random orientation, 0.35–0.6 m).

### How the design got there

The pilots below show how each change affected recovery on the 400 synthetic test poses.

| version | change | success (back / belly) | what the pilot showed |
|---|---|---|---|
| v0 | first design, 400 iterations | 0.000 / 0.275 | reward hacking: upside down, the robot lifted its trunk on its legs ("bridge") to collect the height term |
| v1 | height × uprightness, 1000 iterations | 0.000 / 0.320 | no roll from the back; frozen on a side-leaning belly pose (not a physical trap: random flailing gets out of it) |
| v2 | half of the episodes start in mid-air | 0.995 / 0.705 | rolls over and stands in ~0.8 s; still frozen on the side-leaning pose |
| v2, 2500 iterations | longer training only | 1.000 / 1.000 | also 906 / 906 simulated falls |

The task was frozen at v2 with 2500 iterations before the main runs.

## Training

`scripts/train_all.sh`: 3 seeds × {`priv`, `sym`}, 4096 environments, 24 steps per environment per
iteration, 2500 iterations; the last checkpoint is used (no selection).

<!-- BEGIN:training -->
| policy | seed | iterations | environment steps | wall time [min] | final mean return | share of steps standing | first iteration with standing share ≥ 0.4 | final action std | invalid-state terminations |
|---|---|---|---|---|---|---|---|---|---|
| priv | 0 | 2500 | 246 M | 35 | 23.4 | 0.823 | 1670 | 0.053 | 0.0000 |
| priv | 1 | 2500 | 246 M | 36 | 24.0 | 0.855 | 1558 | 0.050 | 0.0002 |
| priv | 2 | 2500 | 246 M | 35 | 23.7 | 0.843 | 1014 | 0.051 | 0.0001 |
| sym | 0 | 2500 | 246 M | 33 | 23.4 | 0.831 | 904 | 0.054 | 0.0000 |
| sym | 1 | 2500 | 246 M | 34 | 23.6 | 0.840 | 738 | 0.053 | 0.0001 |
| sym | 2 | 2500 | 246 M | 33 | 23.2 | 0.826 | 977 | 0.053 | 0.0001 |
| dr | 0 | 2500 + 1500 | 147 M | 29 | 20.3 | 0.701 | 2521 | 0.065 | 0.0002 |
| dr | 1 | 2500 + 1500 | 147 M | 29 | 21.2 | 0.735 | 2519 | 0.061 | 0.0002 |
| dr | 2 | 2500 + 1500 | 147 M | 33 | 20.0 | 0.701 | 2519 | 0.064 | 0.0002 |
| dr_gentle | 0 | 2500 + 1500 | 147 M | 29 | 11.4 | 0.004 | 2521 | 0.350 | 0.0002 |
| dr_gentle | 1 | 2500 + 1500 | 147 M | 29 | 19.0 | 0.621 | 2519 | 0.077 | 0.0002 |
| dr_gentle | 2 | 2500 + 1500 | 147 M | 29 | 10.8 | 0.003 | 2519 | 0.367 | 0.0002 |

Share of steps standing: the standing reward term / its weight (2), in the training environment.  First iteration: of its 20-iteration moving average reaching 0.4.  `dr` / `dr_gentle`: 1500 iterations started from `priv` seed k at iteration 2500 (steps, time and the training metrics are those of this second stage); their standing share is measured under randomization and with the policy's action noise, so it is not comparable with `priv` (see the domain randomization section).
<!-- END:training -->

![training curves](media/fig_training.png)

## The benchmark

[evaluation/evaluate.py](evaluation/evaluate.py), separate from the training code; grid in
[configs/benchmark.yaml](configs/benchmark.yaml), written before the main runs were evaluated.
Every policy starts from the same poses; one factor at a time: friction of feet and ground
(0.3, 0.6; training 1.0), mass added to the base (2, 5 kg; training −1.4 to +1.7 kg), weaker
motors (90, 80, 70 % of the torque), action delay (1, 2 control steps of 20 ms).

**Stress extension (added afterwards, marked †).**  On the seed-0 policies the grid above was
saturated (success ≥ 0.991 in every condition, both variants, both test sets), so it could not
separate anything.  Harsher levels of the same four factors were added to `configs/benchmark.yaml`
before any policy was evaluated on them: friction 0.15, 0.1; +8, +12 kg; 50, 40 % torque; 3, 4
steps of delay.  They are reported separately and marked † in every table, because they were
chosen after seeing results.

Each perturbation is checked on the simulator ([scripts/verify_perturbations.py](scripts/verify_perturbations.py)).
The check caught a silent error: writing the joint effort limit is read back correctly but has
**no physical effect** with Newton's DC-motor actuators; the benchmark scales the motor model's
own saturation parameters instead, and a standing robot with 15 % of the torque collapses.

<!-- BEGIN:verify -->
```
[PASS] no mass / CoM randomization: base mass 6.9210..6.9210 kg
[PASS] added mass read back: base mass 6.921 -> 11.921 kg
[PASS] feet normal force grows by added mass x g: 147.8 -> 194.4 N (expected +49.1 N)
[PASS] friction 0.3 read back: {'friction of robot shapes': (0.30000001192092896, 0.30000001192092896), 'friction of static (terrain) shapes': (0.30000001192092896, 0.30000001192092896)}
[PASS] friction 0.6 read back: {'friction of robot shapes': (0.6000000238418579, 0.6000000238418579), 'friction of static (terrain) shapes': (0.6000000238418579, 0.6000000238418579)}
[PASS] motor effort parameters read back: saturation_effort, max_motor_effort = nominal x scale per environment; nominal max_motor_effort [23.7, 45.43]
[PASS] lower torque limit -> lower standing height (+5 kg): base height x1.00: 0.237 m, x0.70: 0.237 m, x0.40: 0.237 m, x0.15: 0.078 m
[PASS] applied torque within the scaled limit: max |tau| / nominal limit x1.00: 0.271, x0.70: 0.271, x0.40: 0.271, x0.15: 0.150
[PASS] joint effort limit alone has no effect (known, not used): joint limit x0.15 -> base height 0.237 m vs 0.237 m nominal
9/9 checks passed
```
<!-- END:verify -->

## Results

Success rate, `priv` minus `sym`. The interval covers episode sampling only; the per-seed columns
are the evidence about the two training recipes.

<!-- BEGIN:comparison -->
| dataset | condition | priv | sym | difference [95 % CI] | CI excludes 0 | priv, per seed | sym, per seed | per-seed values separate |
|---|---|---|---|---|---|---|---|---|
| test | nominal | 1.000 | 1.000 | +0.000 [-0.003, +0.003] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| test | friction_0.3 | 1.000 | 0.998 | +0.002 [-0.002, +0.006] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 0.995 | no (overlap) |
| test | friction_0.6 | 1.000 | 1.000 | +0.000 [-0.003, +0.003] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| test | mass_2kg | 0.999 | 1.000 | -0.001 [-0.005, +0.002] | no | 1.000 / 0.998 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| test | mass_5kg | 0.997 | 0.993 | +0.004 [-0.002, +0.011] | no | 1.000 / 0.993 / 0.998 | 0.998 / 0.980 / 1.000 | no (overlap) |
| test | torque_0.9 | 1.000 | 1.000 | +0.000 [-0.003, +0.003] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| test | torque_0.8 | 1.000 | 1.000 | +0.000 [-0.003, +0.003] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| test | torque_0.7 | 1.000 | 1.000 | +0.000 [-0.003, +0.003] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| test | delay_1 | 1.000 | 1.000 | +0.000 [-0.003, +0.003] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| test | delay_2 | 0.949 | 0.994 | -0.045 [-0.059, -0.032] | yes | 0.998 / 1.000 / 0.850 | 0.998 / 1.000 / 0.985 | no (overlap) |
| test | friction_0.15 † | 0.913 | 0.873 | +0.041 [+0.016, +0.066] | yes | 0.815 / 0.940 / 0.985 | 0.935 / 0.945 / 0.738 | no (overlap) |
| test | friction_0.1 † | 0.236 | 0.243 | -0.008 [-0.042, +0.027] | no | 0.080 / 0.203 / 0.425 | 0.403 / 0.193 / 0.135 | no (overlap) |
| test | mass_8kg † | 0.963 | 0.965 | -0.002 [-0.017, +0.013] | no | 0.958 / 0.963 / 0.970 | 0.978 / 0.943 / 0.975 | no (overlap) |
| test | mass_12kg † | 0.320 | 0.611 | -0.291 [-0.328, -0.252] | yes | 0.007 / 0.865 / 0.087 | 0.555 / 0.497 / 0.780 | no (overlap) |
| test | torque_0.5 † | 0.992 | 0.990 | +0.002 [-0.006, +0.010] | no | 1.000 / 0.983 / 0.993 | 1.000 / 0.983 / 0.988 | no (overlap) |
| test | torque_0.4 † | 0.961 | 0.929 | +0.032 [+0.013, +0.050] | yes | 0.983 / 0.953 / 0.948 | 0.980 / 0.963 / 0.845 | no (overlap) |
| test | delay_3 † | 0.123 | 0.224 | -0.101 [-0.131, -0.071] | yes | 0.145 / 0.130 / 0.095 | 0.613 / 0.015 / 0.045 | no (overlap) |
| test | delay_4 † | 0.002 | 0.003 | -0.001 [-0.006, +0.004] | no | 0.000 / 0.003 / 0.003 | 0.005 / 0.000 / 0.003 | no (overlap) |
| p2 | nominal | 1.000 | 1.000 | +0.000 [-0.001, +0.001] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| p2 | friction_0.3 | 1.000 | 1.000 | +0.000 [-0.001, +0.001] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| p2 | friction_0.6 | 1.000 | 1.000 | +0.000 [-0.001, +0.001] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| p2 | mass_2kg | 1.000 | 1.000 | +0.000 [-0.001, +0.002] | no | 1.000 / 1.000 / 1.000 | 1.000 / 0.999 / 1.000 | no (overlap) |
| p2 | mass_5kg | 0.997 | 0.993 | +0.005 [+0.001, +0.009] | yes | 1.000 / 0.994 / 0.998 | 1.000 / 0.978 / 1.000 | no (overlap) |
| p2 | torque_0.9 | 1.000 | 1.000 | +0.000 [-0.001, +0.001] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| p2 | torque_0.8 | 1.000 | 1.000 | +0.000 [-0.001, +0.001] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| p2 | torque_0.7 | 1.000 | 1.000 | +0.000 [-0.001, +0.002] | no | 1.000 / 1.000 / 1.000 | 1.000 / 0.999 / 1.000 | no (overlap) |
| p2 | delay_1 | 1.000 | 1.000 | +0.000 [-0.001, +0.001] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| p2 | delay_2 | 0.944 | 0.997 | -0.053 [-0.062, -0.044] | yes | 0.991 / 1.000 / 0.841 | 0.998 / 1.000 / 0.992 | no (overlap) |
| p2 | friction_0.15 † | 0.915 | 0.834 | +0.082 [+0.064, +0.099] | yes | 0.830 / 0.924 / 0.992 | 0.904 / 0.900 / 0.698 | no (overlap) |
| p2 | friction_0.1 † | 0.258 | 0.249 | +0.008 [-0.015, +0.031] | no | 0.086 / 0.217 / 0.469 | 0.416 / 0.179 / 0.153 | no (overlap) |
| p2 | mass_8kg † | 0.959 | 0.968 | -0.009 [-0.019, +0.001] | no | 0.967 / 0.959 / 0.950 | 0.978 / 0.933 / 0.993 | no (overlap) |
| p2 | mass_12kg † | 0.316 | 0.630 | -0.313 [-0.338, -0.288] | yes | 0.000 / 0.876 / 0.073 | 0.501 / 0.620 / 0.767 | no (overlap) |
| p2 | torque_0.5 † | 0.988 | 0.989 | -0.001 [-0.007, +0.005] | no | 1.000 / 0.975 / 0.989 | 0.999 / 0.975 / 0.993 | no (overlap) |
| p2 | torque_0.4 † | 0.965 | 0.944 | +0.020 [+0.009, +0.031] | yes | 0.999 / 0.949 / 0.946 | 0.998 / 0.965 / 0.871 | no (overlap) |
| p2 | delay_3 † | 0.109 | 0.221 | -0.113 [-0.132, -0.093] | yes | 0.130 / 0.116 / 0.079 | 0.635 / 0.010 / 0.019 | no (overlap) |
| p2 | delay_4 † | 0.000 | 0.001 | -0.001 [-0.003, +0.001] | no | 0.000 / 0.000 / 0.001 | 0.003 / 0.000 / 0.000 | no (overlap) |

† stress extension: added after the pre-registered grid saturated on seed 0 (see configs/benchmark.yaml).
<!-- END:comparison -->

![success, test poses](media/fig_success_vs_perturbation_test.png)
![success, simulated falls](media/fig_success_vs_perturbation_p2.png)
![effort](media/fig_effort.png)

Full table:

<!-- BEGIN:summary -->
| dataset | condition | policy | episodes (seeds) | success [95 % CI] | per-seed range | back / belly | time to stand, median / p95 [s] | peak joint speed / limit, p95 | peak trunk force p95 [N] | invalid |
|---|---|---|---|---|---|---|---|---|---|---|
| p2 | nominal | dr | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.70 / 1.06 | 1.84 | 447 | 0 |
| p2 | nominal | dr_gentle | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.88 / 1.18 | 1.60 | 150 | 0 |
| p2 | nominal | priv | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.62 / 0.88 | 1.47 | 496 | 0 |
| p2 | nominal | sym | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.62 / 0.72 | 1.33 | 379 | 0 |
| p2 | friction_0.3 | dr | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.78 / 1.44 | 2.49 | 471 | 0 |
| p2 | friction_0.3 | dr_gentle | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.82 / 1.38 | 1.60 | 132 | 0 |
| p2 | friction_0.3 | priv | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.88 / 2.30 | 1.71 | 826 | 0 |
| p2 | friction_0.3 | sym | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 1.18 / 2.62 | 1.47 | 345 | 0 |
| p2 | friction_0.6 | dr | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.70 / 1.14 | 2.25 | 436 | 0 |
| p2 | friction_0.6 | dr_gentle | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.86 / 1.20 | 1.69 | 129 | 0 |
| p2 | friction_0.6 | priv | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.64 / 1.04 | 1.56 | 663 | 0 |
| p2 | friction_0.6 | sym | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.66 / 1.08 | 1.37 | 371 | 0 |
| p2 | mass_2kg | dr | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.72 / 1.04 | 1.79 | 534 | 0 |
| p2 | mass_2kg | dr_gentle | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.90 / 1.18 | 1.56 | 270 | 0 |
| p2 | mass_2kg | priv | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.62 / 0.88 | 1.33 | 345 | 0 |
| p2 | mass_2kg | sym | 2718 (3) | 1.000 [0.998, 1.000] | 0.999–1.000 | 1.000 / 0.999 | 0.64 / 0.72 | 1.35 | 544 | 0 |
| p2 | mass_5kg | dr | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.80 / 1.08 | 1.70 | 501 | 0 |
| p2 | mass_5kg | dr_gentle | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.92 / 1.22 | 1.47 | 385 | 0 |
| p2 | mass_5kg | priv | 2718 (3) | 0.997 [0.995, 0.999] | 0.994–1.000 | 1.000 / 0.993 | 0.70 / 1.03 | 1.36 | 571 | 0 |
| p2 | mass_5kg | sym | 2718 (3) | 0.993 [0.989, 0.995] | 0.978–1.000 | 1.000 / 0.981 | 0.68 / 0.90 | 1.34 | 702 | 0 |
| p2 | torque_0.9 | dr | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.70 / 1.06 | 1.57 | 393 | 0 |
| p2 | torque_0.9 | dr_gentle | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.88 / 1.16 | 1.43 | 135 | 0 |
| p2 | torque_0.9 | priv | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.62 / 0.86 | 1.36 | 406 | 0 |
| p2 | torque_0.9 | sym | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.64 / 0.74 | 1.30 | 364 | 0 |
| p2 | torque_0.8 | dr | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.72 / 1.06 | 1.39 | 424 | 0 |
| p2 | torque_0.8 | dr_gentle | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.90 / 1.18 | 1.32 | 158 | 0 |
| p2 | torque_0.8 | priv | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.64 / 0.90 | 1.29 | 434 | 0 |
| p2 | torque_0.8 | sym | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.64 / 0.76 | 1.25 | 372 | 0 |
| p2 | torque_0.7 | dr | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.78 / 1.08 | 1.36 | 373 | 0 |
| p2 | torque_0.7 | dr_gentle | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.92 / 1.20 | 1.24 | 163 | 0 |
| p2 | torque_0.7 | priv | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.68 / 1.00 | 1.30 | 535 | 0 |
| p2 | torque_0.7 | sym | 2718 (3) | 1.000 [0.998, 1.000] | 0.999–1.000 | 1.000 / 0.999 | 0.68 / 0.84 | 1.21 | 352 | 0 |
| p2 | delay_1 | dr | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.82 / 1.12 | 1.47 | 842 | 0 |
| p2 | delay_1 | dr_gentle | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.88 / 1.22 | 1.35 | 840 | 0 |
| p2 | delay_1 | priv | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 1.16 / 1.66 | 3.19 | 919 | 0 |
| p2 | delay_1 | sym | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 1.02 / 1.32 | 1.40 | 1127 | 0 |
| p2 | delay_2 | dr | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 1.10 / 1.70 | 1.33 | 860 | 0 |
| p2 | delay_2 | dr_gentle | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 1.04 / 1.74 | 1.41 | 855 | 0 |
| p2 | delay_2 | priv | 2718 (3) | 0.944 [0.935, 0.952] | 0.841–1.000 | 0.911 / 0.999 | 1.78 / 4.02 | 2.93 | 1709 | 0 |
| p2 | delay_2 | sym | 2718 (3) | 0.997 [0.994, 0.998] | 0.992–1.000 | 0.996 / 0.997 | 1.68 / 2.52 | 2.13 | 1168 | 0 |
| p2 | friction_0.15 † | dr | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 1.06 / 2.16 | 2.66 | 507 | 0 |
| p2 | friction_0.15 † | dr_gentle | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.96 / 1.88 | 1.58 | 121 | 0 |
| p2 | friction_0.15 † | priv | 2718 (3) | 0.915 [0.904, 0.925] | 0.830–0.992 | 0.911 / 0.922 | 1.86 / 4.23 | 1.79 | 773 | 0 |
| p2 | friction_0.15 † | sym | 2718 (3) | 0.834 [0.819, 0.847] | 0.698–0.904 | 0.822 / 0.853 | 2.58 / 4.64 | 1.50 | 524 | 0 |
| p2 | friction_0.1 † ‡ | dr | 2718 (3) | 0.976 [0.969, 0.981] | 0.957–0.986 | 0.972 / 0.982 | 1.62 / 3.82 | 2.74 | 515 | 0 |
| p2 | friction_0.1 † ‡ | dr_gentle | 2718 (3) | 0.979 [0.973, 0.984] | 0.960–0.996 | 0.978 / 0.981 | 1.34 / 3.54 | 1.63 | 112 | 0 |
| p2 | friction_0.1 † ‡ | priv | 2718 (3) | 0.258 [0.241, 0.274] | 0.086–0.469 | 0.247 / 0.275 | 2.72 / 4.82 | 1.83 | 717 | 0 |
| p2 | friction_0.1 † ‡ | sym | 2718 (3) | 0.249 [0.234, 0.266] | 0.153–0.416 | 0.234 / 0.274 | 3.08 / 4.76 | 1.61 | 642 | 0 |
| p2 | mass_8kg † | dr | 2718 (3) | 0.994 [0.990, 0.996] | 0.990–1.000 | 1.000 / 0.983 | 1.00 / 2.02 | 1.78 | 676 | 0 |
| p2 | mass_8kg † | dr_gentle | 2718 (3) | 0.986 [0.981, 0.990] | 0.959–1.000 | 1.000 / 0.964 | 1.04 / 2.22 | 1.46 | 441 | 0 |
| p2 | mass_8kg † | priv | 2718 (3) | 0.959 [0.951, 0.966] | 0.950–0.967 | 1.000 / 0.891 | 0.78 / 1.30 | 1.30 | 1346 | 0 |
| p2 | mass_8kg † | sym | 2718 (3) | 0.968 [0.961, 0.974] | 0.933–0.993 | 0.999 / 0.916 | 0.90 / 1.40 | 1.35 | 1148 | 0 |
| p2 | mass_12kg † ‡ | dr | 2718 (3) | 0.084 [0.074, 0.095] | 0.000–0.252 | 0.063 / 0.119 | 3.36 / 4.88 | 1.52 | 1205 | 0 |
| p2 | mass_12kg † ‡ | dr_gentle | 2718 (3) | 0.666 [0.648, 0.683] | 0.000–1.000 | 0.667 / 0.664 | 1.16 / 1.68 | 1.45 | 462 | 0 |
| p2 | mass_12kg † ‡ | priv | 2718 (3) | 0.316 [0.299, 0.334] | 0.000–0.876 | 0.322 / 0.307 | 2.68 / 4.34 | 1.44 | 2482 | 0 |
| p2 | mass_12kg † ‡ | sym | 2718 (3) | 0.630 [0.611, 0.647] | 0.501–0.767 | 0.731 / 0.463 | 1.50 / 3.60 | 1.44 | 1544 | 0 |
| p2 | torque_0.5 † ‡ | dr | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.94 / 1.28 | 1.20 | 522 | 0 |
| p2 | torque_0.5 † ‡ | dr_gentle | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 1.00 / 1.40 | 1.11 | 211 | 0 |
| p2 | torque_0.5 † ‡ | priv | 2718 (3) | 0.988 [0.983, 0.991] | 0.975–1.000 | 1.000 / 0.968 | 0.96 / 1.68 | 1.22 | 664 | 0 |
| p2 | torque_0.5 † ‡ | sym | 2718 (3) | 0.989 [0.984, 0.992] | 0.975–0.999 | 1.000 / 0.971 | 0.90 / 1.70 | 1.18 | 605 | 0 |
| p2 | torque_0.4 † ‡ | dr | 2718 (3) | 0.996 [0.993, 0.998] | 0.989–1.000 | 0.998 / 0.994 | 1.04 / 2.18 | 1.21 | 381 | 0 |
| p2 | torque_0.4 † ‡ | dr_gentle | 2718 (3) | 0.984 [0.979, 0.988] | 0.955–1.000 | 0.995 / 0.967 | 1.08 / 1.87 | 1.08 | 221 | 0 |
| p2 | torque_0.4 † ‡ | priv | 2718 (3) | 0.965 [0.957, 0.971] | 0.946–0.999 | 1.000 / 0.907 | 1.32 / 2.32 | 1.11 | 648 | 0 |
| p2 | torque_0.4 † ‡ | sym | 2718 (3) | 0.944 [0.935, 0.952] | 0.871–0.998 | 0.987 / 0.875 | 1.20 / 3.54 | 1.20 | 784 | 0 |
| p2 | delay_3 † | dr | 2718 (3) | 0.999 [0.997, 1.000] | 0.997–1.000 | 1.000 / 0.997 | 1.48 / 2.20 | 1.62 | 1237 | 0 |
| p2 | delay_3 † | dr_gentle | 2718 (3) | 0.989 [0.984, 0.992] | 0.978–1.000 | 1.000 / 0.971 | 1.22 / 2.26 | 1.54 | 1044 | 0 |
| p2 | delay_3 † | priv | 2718 (3) | 0.109 [0.097, 0.121] | 0.079–0.130 | 0.103 / 0.118 | 2.98 / 4.76 | 3.51 | 1804 | 0 |
| p2 | delay_3 † | sym | 2718 (3) | 0.221 [0.206, 0.237] | 0.010–0.635 | 0.230 / 0.206 | 3.32 / 4.82 | 3.61 | 1349 | 0 |
| p2 | delay_4 † ‡ | dr | 2718 (3) | 1.000 [0.999, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 1.86 / 2.82 | 3.45 | 1931 | 0 |
| p2 | delay_4 † ‡ | dr_gentle | 2718 (3) | 0.961 [0.953, 0.968] | 0.937–1.000 | 0.993 / 0.908 | 1.56 / 2.86 | 1.77 | 1120 | 0 |
| p2 | delay_4 † ‡ | priv | 2718 (3) | 0.000 [0.000, 0.002] | 0.000–0.001 | 0.001 / 0.000 | 3.82 / 3.82 | 3.99 | 2095 | 0 |
| p2 | delay_4 † ‡ | sym | 2718 (3) | 0.001 [0.000, 0.003] | 0.000–0.003 | 0.001 / 0.002 | 2.56 / 4.43 | 4.51 | 1697 | 0 |
| test | nominal | dr | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.68 / 1.06 | 1.62 | 249 | 0 |
| test | nominal | dr_gentle | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.86 / 1.24 | 1.33 | 0 | 0 |
| test | nominal | priv | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.60 / 0.88 | 1.41 | 294 | 0 |
| test | nominal | sym | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.62 / 0.76 | 1.28 | 74 | 0 |
| test | friction_0.3 | dr | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.76 / 1.44 | 2.27 | 368 | 0 |
| test | friction_0.3 | dr_gentle | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.78 / 1.34 | 1.36 | 0 | 0 |
| test | friction_0.3 | priv | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.86 / 2.34 | 1.61 | 547 | 0 |
| test | friction_0.3 | sym | 1200 (3) | 0.998 [0.994, 1.000] | 0.995–1.000 | 1.000 / 0.997 | 1.14 / 2.70 | 1.41 | 236 | 0 |
| test | friction_0.6 | dr | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.68 / 1.16 | 1.78 | 351 | 0 |
| test | friction_0.6 | dr_gentle | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.82 / 1.18 | 1.37 | 0 | 0 |
| test | friction_0.6 | priv | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.62 / 1.02 | 1.50 | 552 | 0 |
| test | friction_0.6 | sym | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.64 / 1.16 | 1.32 | 93 | 0 |
| test | mass_2kg | dr | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.70 / 1.04 | 1.60 | 247 | 0 |
| test | mass_2kg | dr_gentle | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.88 / 1.20 | 1.32 | 0 | 0 |
| test | mass_2kg | priv | 1200 (3) | 0.999 [0.995, 1.000] | 0.998–1.000 | 1.000 / 0.998 | 0.62 / 0.88 | 1.33 | 256 | 0 |
| test | mass_2kg | sym | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.64 / 0.76 | 1.27 | 201 | 0 |
| test | mass_5kg | dr | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.76 / 1.12 | 1.69 | 320 | 0 |
| test | mass_5kg | dr_gentle | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.90 / 1.30 | 1.24 | 0 | 0 |
| test | mass_5kg | priv | 1200 (3) | 0.997 [0.991, 0.999] | 0.993–1.000 | 1.000 / 0.993 | 0.68 / 1.00 | 1.29 | 376 | 0 |
| test | mass_5kg | sym | 1200 (3) | 0.993 [0.986, 0.996] | 0.980–1.000 | 1.000 / 0.985 | 0.68 / 0.96 | 1.28 | 516 | 0 |
| test | torque_0.9 | dr | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.68 / 1.06 | 1.47 | 232 | 0 |
| test | torque_0.9 | dr_gentle | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.86 / 1.18 | 1.23 | 0 | 0 |
| test | torque_0.9 | priv | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.62 / 0.88 | 1.29 | 247 | 0 |
| test | torque_0.9 | sym | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.62 / 0.76 | 1.24 | 66 | 0 |
| test | torque_0.8 | dr | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.70 / 1.06 | 1.34 | 195 | 0 |
| test | torque_0.8 | dr_gentle | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.88 / 1.18 | 1.27 | 0 | 0 |
| test | torque_0.8 | priv | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.62 / 0.90 | 1.28 | 233 | 0 |
| test | torque_0.8 | sym | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.64 / 0.80 | 1.22 | 208 | 0 |
| test | torque_0.7 | dr | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.74 / 1.10 | 1.29 | 236 | 0 |
| test | torque_0.7 | dr_gentle | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.90 / 1.20 | 1.19 | 0 | 0 |
| test | torque_0.7 | priv | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.64 / 1.00 | 1.24 | 193 | 0 |
| test | torque_0.7 | sym | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.66 / 0.84 | 1.18 | 266 | 0 |
| test | delay_1 | dr | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.80 / 1.14 | 1.48 | 821 | 0 |
| test | delay_1 | dr_gentle | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.88 / 1.42 | 1.26 | 814 | 0 |
| test | delay_1 | priv | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 1.08 / 1.64 | 2.79 | 864 | 0 |
| test | delay_1 | sym | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 1.00 / 1.34 | 1.36 | 1034 | 0 |
| test | delay_2 | dr | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 1.10 / 1.78 | 1.35 | 855 | 0 |
| test | delay_2 | dr_gentle | 1200 (3) | 0.999 [0.995, 1.000] | 0.998–1.000 | 1.000 / 0.998 | 1.06 / 1.88 | 1.25 | 844 | 0 |
| test | delay_2 | priv | 1200 (3) | 0.949 [0.935, 0.960] | 0.850–1.000 | 0.902 / 0.997 | 1.72 / 3.84 | 3.07 | 1784 | 0 |
| test | delay_2 | sym | 1200 (3) | 0.994 [0.988, 0.997] | 0.985–1.000 | 0.990 / 0.998 | 1.66 / 2.68 | 2.60 | 1153 | 0 |
| test | friction_0.15 † | dr | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 1.06 / 2.20 | 2.35 | 273 | 0 |
| test | friction_0.15 † | dr_gentle | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 0.92 / 1.88 | 1.32 | 0 | 0 |
| test | friction_0.15 † | priv | 1200 (3) | 0.913 [0.896, 0.928] | 0.815–0.985 | 0.903 / 0.923 | 1.80 / 4.12 | 1.67 | 542 | 0 |
| test | friction_0.15 † | sym | 1200 (3) | 0.873 [0.852, 0.890] | 0.738–0.945 | 0.860 / 0.885 | 2.52 / 4.52 | 1.44 | 350 | 0 |
| test | friction_0.1 † ‡ | dr | 1200 (3) | 0.972 [0.961, 0.980] | 0.955–0.983 | 0.967 / 0.977 | 1.58 / 3.74 | 2.43 | 179 | 0 |
| test | friction_0.1 † ‡ | dr_gentle | 1200 (3) | 0.984 [0.975, 0.990] | 0.970–0.998 | 0.983 / 0.985 | 1.38 / 3.56 | 1.33 | 0 | 0 |
| test | friction_0.1 † ‡ | priv | 1200 (3) | 0.236 [0.213, 0.261] | 0.080–0.425 | 0.218 / 0.253 | 2.62 / 4.62 | 1.71 | 616 | 0 |
| test | friction_0.1 † ‡ | sym | 1200 (3) | 0.243 [0.220, 0.268] | 0.135–0.403 | 0.258 / 0.228 | 3.17 / 4.80 | 1.53 | 434 | 0 |
| test | mass_8kg † | dr | 1200 (3) | 0.995 [0.989, 0.998] | 0.993–1.000 | 1.000 / 0.990 | 1.00 / 2.04 | 1.63 | 481 | 0 |
| test | mass_8kg † | dr_gentle | 1200 (3) | 0.987 [0.978, 0.992] | 0.960–1.000 | 1.000 / 0.973 | 1.04 / 3.19 | 1.21 | 49 | 0 |
| test | mass_8kg † | priv | 1200 (3) | 0.963 [0.951, 0.973] | 0.958–0.970 | 1.000 / 0.927 | 0.76 / 1.30 | 1.29 | 838 | 0 |
| test | mass_8kg † | sym | 1200 (3) | 0.965 [0.953, 0.974] | 0.943–0.978 | 1.000 / 0.930 | 0.84 / 1.48 | 1.28 | 1124 | 0 |
| test | mass_12kg † ‡ | dr | 1200 (3) | 0.107 [0.090, 0.125] | 0.000–0.320 | 0.065 / 0.148 | 2.91 / 4.79 | 1.43 | 892 | 0 |
| test | mass_12kg † ‡ | dr_gentle | 1200 (3) | 0.666 [0.639, 0.692] | 0.000–1.000 | 0.667 / 0.665 | 1.14 / 1.62 | 1.22 | 292 | 0 |
| test | mass_12kg † ‡ | priv | 1200 (3) | 0.320 [0.294, 0.347] | 0.007–0.865 | 0.335 / 0.305 | 1.88 / 4.20 | 1.37 | 1308 | 0 |
| test | mass_12kg † ‡ | sym | 1200 (3) | 0.611 [0.583, 0.638] | 0.497–0.780 | 0.735 / 0.487 | 1.38 / 3.66 | 1.29 | 1454 | 0 |
| test | torque_0.5 † ‡ | dr | 1200 (3) | 0.999 [0.995, 1.000] | 0.998–1.000 | 1.000 / 0.998 | 0.90 / 1.26 | 1.18 | 270 | 0 |
| test | torque_0.5 † ‡ | dr_gentle | 1200 (3) | 0.999 [0.995, 1.000] | 0.998–1.000 | 1.000 / 0.998 | 1.00 / 1.42 | 1.08 | 0 | 0 |
| test | torque_0.5 † ‡ | priv | 1200 (3) | 0.992 [0.985, 0.995] | 0.983–1.000 | 1.000 / 0.983 | 0.89 / 1.67 | 1.20 | 266 | 0 |
| test | torque_0.5 † ‡ | sym | 1200 (3) | 0.990 [0.983, 0.994] | 0.983–1.000 | 1.000 / 0.980 | 0.86 / 1.73 | 1.14 | 389 | 0 |
| test | torque_0.4 † ‡ | dr | 1200 (3) | 0.987 [0.978, 0.992] | 0.985–0.990 | 0.997 / 0.977 | 1.02 / 2.10 | 1.20 | 323 | 0 |
| test | torque_0.4 † ‡ | dr_gentle | 1200 (3) | 0.979 [0.969, 0.986] | 0.960–0.993 | 0.992 / 0.967 | 1.08 / 1.96 | 1.05 | 51 | 0 |
| test | torque_0.4 † ‡ | priv | 1200 (3) | 0.961 [0.948, 0.970] | 0.948–0.983 | 0.998 / 0.923 | 1.24 / 2.32 | 1.11 | 545 | 0 |
| test | torque_0.4 † ‡ | sym | 1200 (3) | 0.929 [0.913, 0.942] | 0.845–0.980 | 0.990 / 0.868 | 1.14 / 3.38 | 1.19 | 758 | 0 |
| test | delay_3 † | dr | 1200 (3) | 0.997 [0.991, 0.999] | 0.993–1.000 | 1.000 / 0.993 | 1.48 / 2.22 | 2.27 | 1448 | 0 |
| test | delay_3 † | dr_gentle | 1200 (3) | 0.988 [0.981, 0.993] | 0.980–1.000 | 1.000 / 0.977 | 1.26 / 2.32 | 1.40 | 873 | 0 |
| test | delay_3 † | priv | 1200 (3) | 0.123 [0.106, 0.143] | 0.095–0.145 | 0.107 / 0.140 | 3.04 / 4.73 | 3.57 | 1793 | 0 |
| test | delay_3 † | sym | 1200 (3) | 0.224 [0.201, 0.249] | 0.015–0.613 | 0.213 / 0.235 | 3.32 / 4.74 | 3.38 | 1385 | 0 |
| test | delay_4 † ‡ | dr | 1200 (3) | 1.000 [0.997, 1.000] | 1.000–1.000 | 1.000 / 1.000 | 1.86 / 3.02 | 3.29 | 1922 | 0 |
| test | delay_4 † ‡ | dr_gentle | 1200 (3) | 0.947 [0.932, 0.958] | 0.902–1.000 | 0.987 / 0.907 | 1.58 / 2.81 | 1.53 | 1336 | 0 |
| test | delay_4 † ‡ | priv | 1200 (3) | 0.002 [0.000, 0.006] | 0.000–0.003 | 0.000 / 0.003 | 1.70 / 1.77 | 4.09 | 2212 | 0 |
| test | delay_4 † ‡ | sym | 1200 (3) | 0.003 [0.001, 0.007] | 0.000–0.005 | 0.000 / 0.005 | 3.08 / 4.18 | 4.50 | 1884 | 0 |

† stress extension: added after the pre-registered grid saturated on seed 0 (see configs/benchmark.yaml).

‡ outside the randomization ranges of dr / dr_gentle (docs/dr_plan.md): extrapolation.
<!-- END:summary -->

### What the data support

3 training seeds per variant; every number below is in the tables above or in `results/*.csv`.

1. **The task is learned, and transfers to simulated falls it never saw.**  In the nominal condition all
   six policies (3 seeds × 2 variants) stand up from every one of the 400 held-out synthetic poses
   and every one of the 906 falls of Project 2's walking policies: success 1.000.  Median time to
   stand 0.60–0.62 s, 95th percentile 0.72–0.88 s.
2. **The pre-registered robustness grid is too mild to separate anything.**  Every policy reaches
   ≥ 0.978 in every condition except the 2-step (40 ms) delay; there, five policies stay ≥ 0.985
   and one (priv, seed 2) drops to 0.85 (test) / 0.84 (simulated falls).
3. **Where it breaks (stress extension †).**  Weaker motors are tolerated: with 40 % of the torque
   every policy still succeeds in ≥ 0.845 of the episodes.  Latency, slipperiness and heavy loads
   are not: 3 steps of delay 0.01–0.64 per policy, 4 steps ≤ 0.005; friction 0.1 0.08–0.47;
   +12 kg 0.00–0.88.  Between those levels and the mild ones the drop is steep (figures).
4. **Privileged vs. symmetric critic: no reliable difference in what the policies can do.**  In
   every one of the 36 (test set, condition) cells the per-seed success rates of the two variants
   overlap.  The pooled intervals that exclude zero (e.g. +12 kg: priv 0.32, sym 0.61) come from
   one or two seeds: priv's seeds score 0.007 / 0.865 / 0.087 there.  In the hard conditions the
   training seed matters more than the critic's inputs.
5. **The symmetric critic learned faster in all three seeds.**  The share of steps standing
   reached 0.4 after 738–977 iterations for `sym` and 1014–1670 for `priv` (training table); the
   final level is the same.  Three seeds against three: a complete separation happens by chance
   with probability 1/20, so this is consistent, not conclusive.  A plausible reason, not tested:
   the privileged critic has more inputs (contact forces on 19 bodies) to fit before its value
   estimates become useful.
6. **The motions are violent.**  Peak joint speed exceeds the motor's rated speed: 95th percentile
   1.28–1.47 × the limit.  The median episode reaches 90–93 % of the torque limit.  The trunk hits
   the ground with up to 74–496 N (95th percentile, depending on variant and test set).  These are
   not penalized away: they are measured, and listed under Limitations.

### Repeatability

<!-- BEGIN:repeatability -->
Run-to-run repeatability: the same checkpoints evaluated twice (the GPU physics is not bit-reproducible).

| critic | seed | dataset | condition | episodes | success run 1 | run 2 | episodes whose outcome differs | median |Δ time to stand| [s] |
|---|---|---|---|---|---|---|---|---|
| priv | 0 | test | delay_2 | 400 | 0.998 | 0.993 | 4 | 0.060 |
| priv | 0 | test | friction_0.15 † | 400 | 0.815 | 0.830 | 102 | 0.710 |
| priv | 0 | test | mass_12kg † | 400 | 0.007 | 0.007 | 0 | 0.000 |
| priv | 1 | test | delay_2 | 400 | 1.000 | 1.000 | 0 | 0.120 |
| priv | 1 | test | friction_0.15 † | 400 | 0.940 | 0.953 | 43 | 1.040 |
| priv | 1 | test | mass_12kg † | 400 | 0.865 | 0.858 | 25 | 0.400 |
| priv | 2 | test | delay_2 | 400 | 0.850 | 0.863 | 79 | 0.200 |
| priv | 2 | test | friction_0.15 † | 400 | 0.985 | 0.990 | 10 | 0.680 |
| priv | 2 | test | mass_12kg † | 400 | 0.087 | 0.100 | 31 | 0.330 |
| sym | 0 | test | delay_2 | 400 | 0.998 | 1.000 | 1 | 0.080 |
| sym | 0 | test | friction_0.15 † | 400 | 0.935 | 0.915 | 48 | 1.000 |
| sym | 0 | test | mass_12kg † | 400 | 0.555 | 0.547 | 133 | 0.210 |
| sym | 1 | test | delay_2 | 400 | 1.000 | 1.000 | 0 | 0.140 |
| sym | 1 | test | friction_0.15 † | 400 | 0.945 | 0.930 | 48 | 1.020 |
| sym | 1 | test | mass_12kg † | 400 | 0.497 | 0.555 | 93 | 0.320 |
| sym | 2 | test | delay_2 | 400 | 0.985 | 0.990 | 10 | 0.160 |
| sym | 2 | test | friction_0.15 † | 400 | 0.738 | 0.695 | 155 | 1.200 |
| sym | 2 | test | mass_12kg † | 400 | 0.780 | 0.770 | 58 | 0.260 |
<!-- END:repeatability -->

## Domain randomization (P3.7)

The benchmark above showed where the `priv` / `sym` policies break: action delay, low friction,
and heavy loads. The baseline already varied base mass and centre of mass at startup.
P3.7 adds two variants with the privileged critic.

- **`dr`**: every episode samples, per robot, foot-ground friction 0.15–1.0, mass added to the base
  −1 to +8 kg, motor strength 60–100 % and an action delay of 0–3 control steps (0–60 ms).  The
  harshest benchmark levels stay **outside** these ranges (friction 0.1, +12 kg, 50 % and 40 % torque,
  4 steps of delay, marked ‡), so the benchmark also measures extrapolation.  The randomization is
  read back in the simulator ([scripts/verify_dr.py](scripts/verify_dr.py),
  [results/env/verify_dr.txt](results/env/verify_dr.txt)).
- **`dr_gentle`**: `dr` with the two task-specific penalties 10× stronger (joint speed above the
  motor limit, trunk/head contact force above 150 N).

**From scratch, it did not learn.**  `dr` seed 0 trained from scratch with all four
randomizations reached a standing share of 0.001 after 2500 iterations (`priv`: 0.82); evaluated
once in the nominal condition it stood up from 0.000 of the back poses and 0.315 of the belly
poses: it never learned to roll over, the failure of pilot v1.  `dr_gentle` seed 0 from scratch
ended at 0.029.  The other from-scratch runs were cancelled; these two are kept in `logs/dr_scratch/`.

**Two stages.**  Each `dr` / `dr_gentle` seed k starts from the final `priv` seed k and trains 1500
more iterations with the randomization (the change is dated in the plan).  Caveat: these policies
have 1500 more iterations than `priv`; a `priv` trained 1500 more iterations without randomization
was not run.

Rule fixed in the plan: an improvement is claimed only where the three per-seed values of one
variant are all above (or all below) those of the other ("per-seed values separate").

<!-- BEGIN:comparison_dr -->
| dataset | condition | dr | priv | difference [95 % CI] | CI excludes 0 | dr, per seed | priv, per seed | per-seed values separate |
|---|---|---|---|---|---|---|---|---|
| test | nominal | 1.000 | 1.000 | +0.000 [-0.003, +0.003] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| test | friction_0.3 | 1.000 | 1.000 | +0.000 [-0.003, +0.003] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| test | friction_0.6 | 1.000 | 1.000 | +0.000 [-0.003, +0.003] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| test | mass_2kg | 1.000 | 0.999 | +0.001 [-0.002, +0.005] | no | 1.000 / 1.000 / 1.000 | 1.000 / 0.998 / 1.000 | no (overlap) |
| test | mass_5kg | 1.000 | 0.997 | +0.003 [-0.000, +0.009] | no | 1.000 / 1.000 / 1.000 | 1.000 / 0.993 / 0.998 | no (overlap) |
| test | torque_0.9 | 1.000 | 1.000 | +0.000 [-0.003, +0.003] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| test | torque_0.8 | 1.000 | 1.000 | +0.000 [-0.003, +0.003] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| test | torque_0.7 | 1.000 | 1.000 | +0.000 [-0.003, +0.003] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| test | delay_1 | 1.000 | 1.000 | +0.000 [-0.003, +0.003] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| test | delay_2 | 1.000 | 0.949 | +0.051 [+0.039, +0.065] | yes | 1.000 / 1.000 / 1.000 | 0.998 / 1.000 / 0.850 | no (overlap) |
| test | friction_0.15 † | 1.000 | 0.913 | +0.087 [+0.072, +0.104] | yes | 1.000 / 1.000 / 1.000 | 0.815 / 0.940 / 0.985 | dr higher |
| test | friction_0.1 † ‡ | 0.972 | 0.236 | +0.736 [+0.709, +0.760] | yes | 0.955 / 0.983 / 0.978 | 0.080 / 0.203 / 0.425 | dr higher |
| test | mass_8kg † | 0.995 | 0.963 | +0.032 [+0.021, +0.044] | yes | 1.000 / 0.993 / 0.993 | 0.958 / 0.963 / 0.970 | dr higher |
| test | mass_12kg † ‡ | 0.107 | 0.320 | -0.213 [-0.245, -0.181] | yes | 0.320 / 0.000 / 0.000 | 0.007 / 0.865 / 0.087 | no (overlap) |
| test | torque_0.5 † ‡ | 0.999 | 0.992 | +0.007 [+0.002, +0.014] | yes | 0.998 / 1.000 / 1.000 | 1.000 / 0.983 / 0.993 | no (overlap) |
| test | torque_0.4 † ‡ | 0.987 | 0.961 | +0.026 [+0.013, +0.039] | yes | 0.990 / 0.985 / 0.985 | 0.983 / 0.953 / 0.948 | dr higher |
| test | delay_3 † | 0.997 | 0.123 | +0.873 [+0.853, +0.891] | yes | 0.993 / 0.998 / 1.000 | 0.145 / 0.130 / 0.095 | dr higher |
| test | delay_4 † ‡ | 1.000 | 0.002 | +0.998 [+0.993, +1.000] | yes | 1.000 / 1.000 / 1.000 | 0.000 / 0.003 / 0.003 | dr higher |
| p2 | nominal | 1.000 | 1.000 | +0.000 [-0.001, +0.001] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| p2 | friction_0.3 | 1.000 | 1.000 | +0.000 [-0.001, +0.001] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| p2 | friction_0.6 | 1.000 | 1.000 | +0.000 [-0.001, +0.001] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| p2 | mass_2kg | 1.000 | 1.000 | +0.000 [-0.001, +0.001] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| p2 | mass_5kg | 1.000 | 0.997 | +0.003 [+0.001, +0.005] | yes | 1.000 / 1.000 / 1.000 | 1.000 / 0.994 / 0.998 | no (overlap) |
| p2 | torque_0.9 | 1.000 | 1.000 | +0.000 [-0.001, +0.001] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| p2 | torque_0.8 | 1.000 | 1.000 | +0.000 [-0.001, +0.001] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| p2 | torque_0.7 | 1.000 | 1.000 | +0.000 [-0.001, +0.001] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| p2 | delay_1 | 1.000 | 1.000 | +0.000 [-0.001, +0.001] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| p2 | delay_2 | 1.000 | 0.944 | +0.056 [+0.048, +0.065] | yes | 1.000 / 1.000 / 1.000 | 0.991 / 1.000 / 0.841 | no (overlap) |
| p2 | friction_0.15 † | 1.000 | 0.915 | +0.085 [+0.075, +0.096] | yes | 1.000 / 1.000 / 1.000 | 0.830 / 0.924 / 0.992 | dr higher |
| p2 | friction_0.1 † ‡ | 0.976 | 0.258 | +0.718 [+0.700, +0.735] | yes | 0.957 / 0.986 / 0.985 | 0.086 / 0.217 / 0.469 | dr higher |
| p2 | mass_8kg † | 0.994 | 0.959 | +0.035 [+0.027, +0.043] | yes | 1.000 / 0.991 / 0.990 | 0.967 / 0.959 / 0.950 | dr higher |
| p2 | mass_12kg † ‡ | 0.084 | 0.316 | -0.233 [-0.253, -0.212] | yes | 0.252 / 0.000 / 0.000 | 0.000 / 0.876 / 0.073 | no (overlap) |
| p2 | torque_0.5 † ‡ | 1.000 | 0.988 | +0.012 [+0.008, +0.017] | yes | 1.000 / 1.000 / 1.000 | 1.000 / 0.975 / 0.989 | no (overlap) |
| p2 | torque_0.4 † ‡ | 0.996 | 0.965 | +0.032 [+0.025, +0.039] | yes | 1.000 / 1.000 / 0.989 | 0.999 / 0.949 / 0.946 | no (overlap) |
| p2 | delay_3 † | 0.999 | 0.109 | +0.890 [+0.878, +0.902] | yes | 0.997 / 1.000 / 1.000 | 0.130 / 0.116 / 0.079 | dr higher |
| p2 | delay_4 † ‡ | 1.000 | 0.000 | +1.000 [+0.997, +1.000] | yes | 1.000 / 1.000 / 1.000 | 0.000 / 0.000 / 0.001 | dr higher |

† stress extension: added after the pre-registered grid saturated on seed 0 (see configs/benchmark.yaml).

‡ outside the randomization ranges of dr / dr_gentle (docs/dr_plan.md): extrapolation.
<!-- END:comparison_dr -->

![success vs perturbation, test poses, with randomization](media/fig_success_vs_perturbation_test_dr.png)
![success vs perturbation, simulated falls, with randomization](media/fig_success_vs_perturbation_p2_dr.png)

`dr_gentle` against `dr`:

<!-- BEGIN:comparison_gentle -->
| dataset | condition | dr_gentle | dr | difference [95 % CI] | CI excludes 0 | dr_gentle, per seed | dr, per seed | per-seed values separate |
|---|---|---|---|---|---|---|---|---|
| test | nominal | 1.000 | 1.000 | +0.000 [-0.003, +0.003] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| test | friction_0.3 | 1.000 | 1.000 | +0.000 [-0.003, +0.003] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| test | friction_0.6 | 1.000 | 1.000 | +0.000 [-0.003, +0.003] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| test | mass_2kg | 1.000 | 1.000 | +0.000 [-0.003, +0.003] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| test | mass_5kg | 1.000 | 1.000 | +0.000 [-0.003, +0.003] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| test | torque_0.9 | 1.000 | 1.000 | +0.000 [-0.003, +0.003] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| test | torque_0.8 | 1.000 | 1.000 | +0.000 [-0.003, +0.003] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| test | torque_0.7 | 1.000 | 1.000 | +0.000 [-0.003, +0.003] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| test | delay_1 | 1.000 | 1.000 | +0.000 [-0.003, +0.003] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| test | delay_2 | 0.999 | 1.000 | -0.001 [-0.005, +0.002] | no | 1.000 / 0.998 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| test | friction_0.15 † | 1.000 | 1.000 | +0.000 [-0.003, +0.003] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| test | friction_0.1 † ‡ | 0.984 | 0.972 | +0.012 [+0.001, +0.025] | yes | 0.998 / 0.985 / 0.970 | 0.955 / 0.983 / 0.978 | no (overlap) |
| test | mass_8kg † | 0.987 | 0.995 | -0.008 [-0.017, -0.001] | yes | 1.000 / 0.960 / 1.000 | 1.000 / 0.993 / 0.993 | no (overlap) |
| test | mass_12kg † ‡ | 0.666 | 0.107 | +0.559 [+0.526, +0.590] | yes | 0.998 / 0.000 / 1.000 | 0.320 / 0.000 / 0.000 | no (overlap) |
| test | torque_0.5 † ‡ | 0.999 | 0.999 | +0.000 [-0.004, +0.004] | no | 0.998 / 1.000 / 1.000 | 0.998 / 1.000 / 1.000 | no (overlap) |
| test | torque_0.4 † ‡ | 0.979 | 0.987 | -0.008 [-0.018, +0.003] | no | 0.985 / 0.993 / 0.960 | 0.990 / 0.985 / 0.985 | no (overlap) |
| test | delay_3 † | 0.988 | 0.997 | -0.008 [-0.016, -0.001] | yes | 0.980 / 1.000 / 0.985 | 0.993 / 0.998 / 1.000 | no (overlap) |
| test | delay_4 † ‡ | 0.947 | 1.000 | -0.053 [-0.068, -0.042] | yes | 0.938 / 1.000 / 0.902 | 1.000 / 1.000 / 1.000 | no (overlap) |
| p2 | nominal | 1.000 | 1.000 | +0.000 [-0.001, +0.001] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| p2 | friction_0.3 | 1.000 | 1.000 | +0.000 [-0.001, +0.001] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| p2 | friction_0.6 | 1.000 | 1.000 | +0.000 [-0.001, +0.001] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| p2 | mass_2kg | 1.000 | 1.000 | +0.000 [-0.001, +0.001] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| p2 | mass_5kg | 1.000 | 1.000 | +0.000 [-0.001, +0.001] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| p2 | torque_0.9 | 1.000 | 1.000 | +0.000 [-0.001, +0.001] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| p2 | torque_0.8 | 1.000 | 1.000 | +0.000 [-0.001, +0.001] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| p2 | torque_0.7 | 1.000 | 1.000 | +0.000 [-0.001, +0.001] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| p2 | delay_1 | 1.000 | 1.000 | +0.000 [-0.001, +0.001] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| p2 | delay_2 | 1.000 | 1.000 | +0.000 [-0.001, +0.001] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| p2 | friction_0.15 † | 1.000 | 1.000 | +0.000 [-0.001, +0.001] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| p2 | friction_0.1 † ‡ | 0.979 | 0.976 | +0.003 [-0.005, +0.011] | no | 0.996 / 0.981 / 0.960 | 0.957 / 0.986 / 0.985 | no (overlap) |
| p2 | mass_8kg † | 0.986 | 0.994 | -0.007 [-0.013, -0.002] | yes | 1.000 / 0.959 / 1.000 | 1.000 / 0.991 / 0.990 | no (overlap) |
| p2 | mass_12kg † ‡ | 0.666 | 0.084 | +0.582 [+0.561, +0.602] | yes | 0.997 / 0.000 / 1.000 | 0.252 / 0.000 / 0.000 | no (overlap) |
| p2 | torque_0.5 † ‡ | 1.000 | 1.000 | +0.000 [-0.001, +0.001] | no | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | no (overlap) |
| p2 | torque_0.4 † ‡ | 0.984 | 0.996 | -0.012 [-0.018, -0.007] | yes | 1.000 / 0.998 / 0.955 | 1.000 / 1.000 / 0.989 | no (overlap) |
| p2 | delay_3 † | 0.989 | 0.999 | -0.010 [-0.015, -0.006] | yes | 0.989 / 1.000 / 0.978 | 0.997 / 1.000 / 1.000 | no (overlap) |
| p2 | delay_4 † ‡ | 0.961 | 1.000 | -0.039 [-0.047, -0.032] | yes | 0.946 / 1.000 / 0.937 | 1.000 / 1.000 / 1.000 | no (overlap) |

† stress extension: added after the pre-registered grid saturated on seed 0 (see configs/benchmark.yaml).

‡ outside the randomization ranges of dr / dr_gentle (docs/dr_plan.md): extrapolation.
<!-- END:comparison_gentle -->

How the robots get up, nominal condition, per seed:

<!-- BEGIN:effort_dr -->
| dataset | policy | seed | success | time to stand, median [s] | peak joint speed / limit, p95 | peak trunk+head force p95 [N] | episodes with trunk+head contact | energy, median [J] |
|---|---|---|---|---|---|---|---|---|
| p2 | priv | 0 | 1.000 | 0.82 | 1.21 | 98 | 0.06 | 232 |
| p2 | priv | 1 | 1.000 | 0.58 | 1.26 | 122 | 0.07 | 182 |
| p2 | priv | 2 | 1.000 | 0.64 | 1.63 | 983 | 0.32 | 231 |
| p2 | dr | 0 | 1.000 | 0.98 | 1.51 | 499 | 0.15 | 263 |
| p2 | dr | 1 | 1.000 | 0.64 | 2.49 | 350 | 0.09 | 197 |
| p2 | dr | 2 | 1.000 | 0.70 | 1.33 | 378 | 0.15 | 237 |
| p2 | dr_gentle | 0 | 1.000 | 0.97 | 1.95 | 76 | 0.06 | 222 |
| p2 | dr_gentle | 1 | 1.000 | 0.62 | 1.66 | 269 | 0.07 | 183 |
| p2 | dr_gentle | 2 | 1.000 | 0.96 | 1.18 | 149 | 0.08 | 239 |
| test | priv | 0 | 1.000 | 0.80 | 1.20 | 0 | 0.05 | 214 |
| test | priv | 1 | 1.000 | 0.58 | 1.25 | 0 | 0.04 | 171 |
| test | priv | 2 | 1.000 | 0.62 | 1.58 | 907 | 0.27 | 181 |
| test | dr | 0 | 1.000 | 0.96 | 1.39 | 425 | 0.11 | 248 |
| test | dr | 1 | 1.000 | 0.64 | 1.90 | 0 | 0.04 | 185 |
| test | dr | 2 | 1.000 | 0.68 | 1.35 | 249 | 0.12 | 207 |
| test | dr_gentle | 0 | 1.000 | 0.94 | 1.46 | 0 | 0.04 | 206 |
| test | dr_gentle | 1 | 1.000 | 0.62 | 1.37 | 0 | 0.04 | 166 |
| test | dr_gentle | 2 | 1.000 | 0.96 | 1.17 | 0 | 0.04 | 213 |
<!-- END:effort_dr -->

### What the data support (P3.7)

1. **Latency is solved, including beyond the training range.**  3 steps (60 ms) of delay: `priv`
   0.095–0.145 per seed, `dr` 0.993–1.000 (test poses).  4 steps (80 ms, never seen in training):
   `priv` ≤ 0.003, `dr` 1.000 for every seed on both test sets.
2. **Low friction too.**  Friction 0.1 (outside the range): `priv` 0.080–0.425, `dr` 0.955–0.983 on the
   test poses, 0.957–0.986 on the simulated falls.  Friction 0.15: 1.000 for every `dr` seed.
3. **Moderate extra mass and weak motors: smaller gains.**  +8 kg: 0.958–0.970 → 0.993–1.000.  40 %
   torque: 0.948–0.983 → 0.985–0.990 on the test poses; on the simulated falls the seeds overlap.
4. **+12 kg is not solved.**  `dr` 0.000–0.320 per seed against `priv` 0.007–0.865: the seeds
   overlap.  The pooled rate is lower for `dr` (0.107 against 0.320), but that comes from one `priv`
   seed (0.865).  Two of three `dr_gentle` seeds reach ≥ 0.997, the third 0.000: at this load the
   outcome depends on the training run, not on the recipe.
5. **Nothing is lost in the mild conditions**: every `dr` seed is at 1.000 in the nominal condition
   and in every pre-registered condition.  Median time to stand 0.64–0.96 s against 0.58–0.80 s for
   `priv`: the ranges overlap.
6. **The predictions were partly wrong.**  The plan expected 4 steps of delay and friction 0.1 to stay
   hard (outside the training range) and +12 kg to improve.  The opposite happened in all three.
7. **`dr_gentle` is gentler only on the trunk, and only measurably on the simulated falls.**  Success:
   no condition separates the two variants.  On the simulated falls the trunk+head force p95 is 76–269 N
   against 350–499 N for `dr`, and the share of episodes with any trunk+head contact 0.06–0.08
   against 0.09–0.15 (per-seed values separate in both).  On the test poses most episodes of every
   policy have no trunk contact at all, so nothing separates there.  Joint speed is not reduced: p95
   1.17–1.95 × the motor limit against 1.33–2.49 (overlap), still above the limit.
8. **Why the trunk force is often zero.**  A trace of `priv` seed 0 from four back poses
   ([scripts/trace_contacts.py](scripts/trace_contacts.py)) shows the base off the ground from the
   first control step: the robot rolls on its hips, whose contact force reached about 1.4 kN in one
   step.  The trunk-impact penalty covers base and head only, so it does not see these hits.
9. **Training curves can mislead.**  `dr_gentle` seeds 0 and 2 ended training with an action noise
   std of 0.35–0.37 (other runs 0.05–0.08) and a standing share near zero: the noisy training policy
   shakes and never holds the "still, standing" criterion.  The evaluated policy (mean action, no
   noise) stands up from every nominal pose.

## Deployment check

[scripts/export_policy.py](scripts/export_policy.py): each getup policy is exported to ONNX and
TorchScript.  Both are compared with PyTorch on 9 600 observations the policy actually visits (64
test poses × 3 s), and timed on one CPU thread, one observation at a time.  This checks the
exported file, not a robot.

<!-- BEGIN:onnx -->
| policy | seed | observations compared | max |Δ action| ONNX vs PyTorch (GPU) | max |Δ| TorchScript vs PyTorch (CPU) | ONNX Runtime CPU, median / p95 [µs] | PyTorch CPU, median / p95 [µs] |
|---|---|---|---|---|---|---|
| dr | 0 | 9600 | 3.1e-06 | 0.0e+00 | 10 / 12 | 35 / 45 |
| dr | 1 | 9600 | 3.3e-06 | 0.0e+00 | 10 / 12 | 34 / 40 |
| dr | 2 | 9600 | 5.2e-06 | 0.0e+00 | 10 / 13 | 34 / 43 |
| dr_gentle | 0 | 9600 | 4.3e-06 | 0.0e+00 | 10 / 13 | 35 / 42 |
| dr_gentle | 1 | 9600 | 2.9e-06 | 0.0e+00 | 10 / 13 | 34 / 42 |
| dr_gentle | 2 | 9600 | 4.3e-06 | 0.0e+00 | 10 / 15 | 34 / 45 |
| priv | 0 | 9600 | 3.3e-06 | 0.0e+00 | 10 / 15 | 36 / 42 |
| priv | 1 | 9600 | 3.3e-06 | 0.0e+00 | 10 / 10 | 36 / 42 |
| priv | 2 | 9600 | 4.8e-06 | 0.0e+00 | 10 / 10 | 35 / 38 |
| sym | 0 | 9600 | 2.9e-06 | 0.0e+00 | 10 / 11 | 35 / 41 |
| sym | 1 | 9600 | 3.3e-06 | 0.0e+00 | 10 / 13 | 35 / 45 |
| sym | 2 | 9600 | 3.3e-06 | 0.0e+00 | 10 / 11 | 34 / 41 |
<!-- END:onnx -->

## Videos

Pose ids chosen in `configs/benchmark.yaml` before any result of the main runs was seen. A clip is
a single-robot re-run of the episode, not a replay of the CSV row.  The P3.7 clips (seed 0 of `priv`, `dr`,
`dr_gentle`; poses 0 and 1; nominal, delay 3, friction 0.1, +12 kg) were selected before evaluating the randomized policies. Every outcome is shown.

<!-- BEGIN:videos -->
| clip | dataset | pose | start | policy | seed | condition | outcome |
|---|---|---|---|---|---|---|---|
| [test_pose2_back_priv_seed0.mp4](media/test_pose2_back_priv_seed0.mp4) | test | 2 | back | priv | 0 | nominal | standing from 0.92 s |
| [test_pose3_belly_priv_seed0.mp4](media/test_pose3_belly_priv_seed0.mp4) | test | 3 | belly | priv | 0 | nominal | standing from 0.36 s |
| [test_pose0_back_sym_seed0.mp4](media/test_pose0_back_sym_seed0.mp4) | test | 0 | back | sym | 0 | nominal | standing from 0.60 s |
| [test_pose1_belly_sym_seed0.mp4](media/test_pose1_belly_sym_seed0.mp4) | test | 1 | belly | sym | 0 | nominal | standing from 0.68 s |
| [test_pose2_back_sym_seed0.mp4](media/test_pose2_back_sym_seed0.mp4) | test | 2 | back | sym | 0 | nominal | standing from 0.58 s |
| [test_pose3_belly_sym_seed0.mp4](media/test_pose3_belly_sym_seed0.mp4) | test | 3 | belly | sym | 0 | nominal | standing from 0.42 s |
| [test_pose0_back_priv_seed0.mp4](media/test_pose0_back_priv_seed0.mp4) | test | 0 | back | priv | 0 | nominal | standing from 0.82 s |
| [test_pose1_belly_priv_seed0.mp4](media/test_pose1_belly_priv_seed0.mp4) | test | 1 | belly | priv | 0 | nominal | standing from 0.66 s |
| [test_pose0_back_dr_seed0.mp4](media/test_pose0_back_dr_seed0.mp4) | test | 0 | back | dr | 0 | nominal | standing from 1.06 s |
| [test_pose1_belly_dr_seed0.mp4](media/test_pose1_belly_dr_seed0.mp4) | test | 1 | belly | dr | 0 | nominal | standing from 1.04 s |
| [test_pose0_back_dr_gentle_seed0.mp4](media/test_pose0_back_dr_gentle_seed0.mp4) | test | 0 | back | dr_gentle | 0 | nominal | standing from 1.06 s |
| [test_pose1_belly_dr_gentle_seed0.mp4](media/test_pose1_belly_dr_gentle_seed0.mp4) | test | 1 | belly | dr_gentle | 0 | nominal | standing from 1.40 s |
| [test_pose0_back_priv_seed0_delay_3.mp4](media/test_pose0_back_priv_seed0_delay_3.mp4) | test | 0 | back | priv | 0 | delay_3 | did not get up in 6 s |
| [test_pose1_belly_priv_seed0_delay_3.mp4](media/test_pose1_belly_priv_seed0_delay_3.mp4) | test | 1 | belly | priv | 0 | delay_3 | did not get up in 6 s |
| [test_pose0_back_dr_seed0_delay_3.mp4](media/test_pose0_back_dr_seed0_delay_3.mp4) | test | 0 | back | dr | 0 | delay_3 | standing from 1.50 s |
| [test_pose1_belly_dr_seed0_delay_3.mp4](media/test_pose1_belly_dr_seed0_delay_3.mp4) | test | 1 | belly | dr | 0 | delay_3 | standing from 2.14 s |
| [test_pose0_back_dr_gentle_seed0_delay_3.mp4](media/test_pose0_back_dr_gentle_seed0_delay_3.mp4) | test | 0 | back | dr_gentle | 0 | delay_3 | standing from 1.28 s |
| [test_pose1_belly_dr_gentle_seed0_delay_3.mp4](media/test_pose1_belly_dr_gentle_seed0_delay_3.mp4) | test | 1 | belly | dr_gentle | 0 | delay_3 | standing from 1.44 s |
| [test_pose0_back_priv_seed0_friction_0.1.mp4](media/test_pose0_back_priv_seed0_friction_0.1.mp4) | test | 0 | back | priv | 0 | friction_0.1 | did not get up in 6 s |
| [test_pose1_belly_priv_seed0_friction_0.1.mp4](media/test_pose1_belly_priv_seed0_friction_0.1.mp4) | test | 1 | belly | priv | 0 | friction_0.1 | did not get up in 6 s |
| [test_pose0_back_dr_seed0_friction_0.1.mp4](media/test_pose0_back_dr_seed0_friction_0.1.mp4) | test | 0 | back | dr | 0 | friction_0.1 | standing from 2.62 s |
| [test_pose1_belly_dr_seed0_friction_0.1.mp4](media/test_pose1_belly_dr_seed0_friction_0.1.mp4) | test | 1 | belly | dr | 0 | friction_0.1 | standing from 1.50 s |
| [test_pose0_back_dr_gentle_seed0_friction_0.1.mp4](media/test_pose0_back_dr_gentle_seed0_friction_0.1.mp4) | test | 0 | back | dr_gentle | 0 | friction_0.1 | standing from 1.16 s |
| [test_pose1_belly_dr_gentle_seed0_friction_0.1.mp4](media/test_pose1_belly_dr_gentle_seed0_friction_0.1.mp4) | test | 1 | belly | dr_gentle | 0 | friction_0.1 | standing from 1.64 s |
| [test_pose0_back_priv_seed0_mass_12kg.mp4](media/test_pose0_back_priv_seed0_mass_12kg.mp4) | test | 0 | back | priv | 0 | mass_12kg | did not get up in 6 s |
| [test_pose1_belly_priv_seed0_mass_12kg.mp4](media/test_pose1_belly_priv_seed0_mass_12kg.mp4) | test | 1 | belly | priv | 0 | mass_12kg | did not get up in 6 s |
| [test_pose0_back_dr_seed0_mass_12kg.mp4](media/test_pose0_back_dr_seed0_mass_12kg.mp4) | test | 0 | back | dr | 0 | mass_12kg | did not get up in 6 s |
| [test_pose1_belly_dr_seed0_mass_12kg.mp4](media/test_pose1_belly_dr_seed0_mass_12kg.mp4) | test | 1 | belly | dr | 0 | mass_12kg | standing from 1.98 s |
| [test_pose0_back_dr_gentle_seed0_mass_12kg.mp4](media/test_pose0_back_dr_gentle_seed0_mass_12kg.mp4) | test | 0 | back | dr_gentle | 0 | mass_12kg | standing from 0.96 s |
| [test_pose1_belly_dr_gentle_seed0_mass_12kg.mp4](media/test_pose1_belly_dr_gentle_seed0_mass_12kg.mp4) | test | 1 | belly | dr_gentle | 0 | mass_12kg | standing from 0.94 s |
<!-- END:videos -->

## Limitations

- **Simulation only, one simulator** (Newton / MuJoCo-Warp). No hardware, no actuator model
  identified on a real Go2, contact parameters not identified.
- **Flat ground only.** Initial states, training and benchmark are on a plane.
- **Joint speeds above the motor limit.** The DC-motor model limits torque at speed, but impacts
  drive joints faster; the policies exceed the speed limit at the 95th percentile (see the table).
  A real motor would see the same impacts, but the margin is not identified.
- **Peaks sampled at 50 Hz**, not at the 200 Hz physics rate.
- **Fallen poses come from limp settling.** Simulated falls from the companion project were also
  re-settled limp on flat ground, so they keep their orientation but not their exact leg posture.
- **Not bit-reproducible** (see Repeatability).
- One factor at a time; no combined perturbations, no sensor-noise sweep beyond training noise.
- **The stress levels were added after seeing results** (seed 0 on the main grid); they are
  marked †.
- **Three seeds per variant.**  Enough to see that seed-to-seed spread dominates in hard
  conditions, not enough for a precise comparison of the two critics.
- **Randomized policies had more training.** `dr` / `dr_gentle` = 2500 iterations of `priv` + 1500
  with randomization; no `priv` control with 1500 more plain iterations.  From-scratch randomization
  did not learn in 2500 iterations (one seed per variant tried).
- **The trunk-impact penalty and measurement cover base and head only.**  The policies roll on their
  hips, which take the largest contact forces; those are neither penalized nor reported.
- **The training wall time of `dr` seed 2** (33 min against 29 for the other two) includes 15 minutes in
  which the benchmark ran on the same GPU.
- **Two interruptions** (a machine restart, `sym` seed 1 at iteration 970; the end of a session,
  `dr` seed 2 at about iteration 3200): both runs were discarded and retrained from the start (`logs/interrupted/`, not used anywhere).

## Reproduce

```bash
# Isaac Lab v3.0.0 installed with uv in ~/isaaclab_ws/IsaacLab (or set ISAACLAB_PATH)
./run.sh scripts/probe_contacts.py --num_envs 1024 --mode random           # P3.0 feasibility
./run.sh scripts/make_fallen_poses.py stand                               # standing reference
./run.sh scripts/make_fallen_poses.py synthetic                           # train / test poses
for c in friction_0.3 push_1.5 mass_10kg; do ../isaac_project/run.sh $PWD/scripts/capture_p2_falls.py --condition $c; done
./run.sh scripts/make_fallen_poses.py settle --raw configs/p2_falls_raw_*.npz --out configs/fallen_poses_p2.npz
./run.sh scripts/verify_perturbations.py
bash scripts/train_all.sh                                                 # 6 runs, about 35 min each here
./run.sh scripts/collect_runs.py
./run.sh evaluation/run_all.py                                            # main grid + stress (†)
./run.sh evaluation/run_all.py --datasets test --conditions delay_2 friction_0.15 mass_12kg --repeat 1 --out results/eval_repeat.csv
./run.sh scripts/export_policy.py                                         # ONNX + TorchScript, numerical check
./run.sh scripts/verify_dr.py                                             # P3.7: randomization read back
INIT=priv ITERS=1500 VARIANTS="DR DRGentle" bash scripts/train_all.sh     # two-stage DR, 6 runs, about 30 min each
./run.sh scripts/collect_runs.py && ./run.sh evaluation/run_all.py --policies dr dr_gentle
for c in nominal delay_3 friction_0.1 mass_12kg; do xvfb-run -a -s "-screen 0 1280x720x24" ./run.sh evaluation/make_videos.py --policies priv dr dr_gentle --seed 0 --condition $c --pose_ids 0 1; done
xvfb-run -a -s "-screen 0 1280x720x24" ./run.sh evaluation/make_videos.py --dataset test --pose_ids 0 1 2 3 --seed 0
./run.sh evaluation/plot.py && ./run.sh scripts/update_readme.py
PYTHONPATH=. $ISAACLAB_PATH/.venv/bin/python -m pytest tests -q
```
