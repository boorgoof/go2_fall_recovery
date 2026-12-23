# Hardware and software used for every number in this repository

Same machine and the same Isaac Lab environment as the companion project; the full table and
package list are in [../../../isaac_project/results/env/hardware.md](../../../isaac_project/results/env/hardware.md)
and `pip_freeze.txt` there.  Recorded again on 2026-11-19:

| | |
|---|---|
| CPU / RAM | Intel Core i7-11700K, 15 GB |
| GPU | NVIDIA GeForce RTX 3060, 12 GB, driver 595.99.02 |
| OS | Ubuntu 24.04, kernel 7.0.0-43 on 2026-11-19 (the machine restarted during the main runs; the kernel running before the restart was not recorded) |
| Isaac Lab | tag `v3.0.0`, commit `e3f7d9ff`; Newton 1.6.1 / MuJoCo-Warp, no Isaac Sim |
| RL | rsl-rl-lib 5.5.1, torch 2.11.0+cu130 |
| ONNX | onnx 1.22.0, onnxruntime 1.32.0 (CPU provider) |

## Getup task throughput

- Physics only, whole-body contact, self-collision on ([probe_summary.md](probe_summary.md)): 73 786
  steps/s with 1024 environments, 107 542 with 4096, 142 129 with 8192.
- PPO training, 4096 environments, 2500 iterations of 24 steps: median 128 662 environment steps/s
  over all logged iterations of the six main runs (`results/train_logs/getup_go2_*_seed*.log`),
  33–36 min per run (`results/training_summary.csv`).

## P3.7 (domain randomization)

- Randomization costs throughput: 1.31 s per iteration against 0.78 s (20-iteration smoke test, same
  4096 environments).  Two-stage runs of 1500 iterations: 29 min each (`results/training_summary.csv`),
  except `dr` seed 2 (33 min, part of it shared with a benchmark run on the same GPU).
- Kernel on 2026-11-20: 7.0.0-43, same as above.
