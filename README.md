# Go2 Fall Recovery

I trained a Unitree Go2 to get back on its feet after a fall in Isaac Lab.
I used PPO to teach it to roll over, stand up and stay balanced on all four
feet for a full second. Each attempt lasts up to six seconds.

[Watch the Go2 get up from its back](media/test_pose0_back_sym_seed0.mp4)

The biggest difference between the controllers showed up when I delayed
the motor commands. At 80 ms, the original controllers almost always failed.
After further training with varying friction, mass, motor strength and delay,
all three `dr` controllers recovered on every test pose.

[Watch a recovery with a 60 ms delay](media/test_pose0_back_dr_seed0_delay_3.mp4)

All tests ran in simulation. Some movements exceeded the motors’ rated speeds.

## Run a test

With Isaac Lab 3.0.0 and Newton installed, run this from the project root
to test the saved controllers with an 80 ms delay.

```bash
./run.sh evaluation/run_all.py --policies priv dr --conditions delay_4 --out /tmp/go2_delay_80ms.csv
```

Set `ISAACLAB_PATH` if Isaac Lab is installed outside `~/isaaclab_ws/IsaacLab`.

See the [benchmark](BENCHMARK.md) for training instructions and full results.
