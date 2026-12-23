# P3.0 feasibility: whole-body contact of the Go2 on Newton / MuJoCo-Warp

`scripts/probe_contacts.py`, Isaac Lab v3.0.0, Isaac Lab's flat Go2 task with walking-specific
terms removed, robots dropped from random orientations (uniform on SO(3)), 0.1–0.4 m above the
standing height, random joint offsets ±0.8 rad, 6 s. Raw lines: `probe_contacts.jsonl`
(`probe_contacts_first_try.jsonl` is a 256-env, 3 s run with fewer statistics).

Modes: `limp` = joint stiffness 1 (how a robot settles when it gives up); `random` = nominal
gains (25 / 0.5), new random joint target within ±1 rad of default every 0.2 s (an untrained policy).

## Gate result: passed

| check | result |
|---|---|
| whole-body contact | every one of the 19 bodies (base, head, hips, thighs, calves, feet) touches the ground in some episodes |
| constraint buffer | at most 52 constraints per world (8192 envs) against `njmax = 400`; no overflow in any world, with or without self-collision |
| numerical stability | no NaN in any run |
| self-collision on vs off | same constraint counts (max 40 vs 44 in random mode), no overflow, similar penetration: no cost, so it stays on |
| throughput, physics only (random mode, self-collision on) | 1024 envs 73 786 steps/s, 2048: 102 197, 4096: 107 542, 8192: 142 129 (policy rate 50 Hz) |
| GPU memory in use | 1.3 GB (1024 envs) to 3.7 GB (8192 envs) |

The flat Go2 task sets `njmax = 65`, `nconmax = 35`. That would have sufficed in these tests
(max 52 constraints), but the getup task uses `njmax = 200`, `nconmax = 120` for margin.

## Things to handle in the task, not blockers

- **Joint speed above the motor limit.** Per joint, the median speed is about 3 rad/s, but the
  99th percentile in random mode is 27–33 rad/s for hips and thighs (limit 30.1) and 58 rad/s for
  calves (limit 15.7). The DC-motor model limits the torque the motor produces at speed, it does
  not stop the joint: impacts and contacts can drive it faster. The getup reward penalizes speed
  above the limit, and the benchmark reports the peak.
  (A first summary used "maximum over all 12 288 joints at each step", median 145 rad/s; that is a
  statistic of extremes and was replaced by the per-joint figures above.)
- **Penetration on impact.** Deepest contact penetration: median over steps 1.1 mm (limp) and
  7–11 mm (random); 99th percentile over steps 13 mm (limp) and 24–46 mm (random, growing with the
  number of worlds because it is a maximum over all of them). Large values happen on drops and
  violent motions; the benchmark records penetration so that a policy cannot exploit it unnoticed.
