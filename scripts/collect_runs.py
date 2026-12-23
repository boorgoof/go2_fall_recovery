"""Collect finished training runs into results/ (no simulator needed).

    ./run.sh scripts/collect_runs.py

For every run in logs/rsl_rl/getup_go2_*/<date>_seed<k>/ that reached its last iteration:
  * copies the final checkpoint and the dumped configs to results/policies/<policy>_seed<k>/
  * appends it to results/runs.yaml (the list the evaluator reads)
  * exports the TensorBoard scalars to results/training_curves.csv (long format)
  * writes results/training_summary.csv (iterations, steps, wall time, final metrics)
"""
import json
import re
import shutil
from pathlib import Path

import pandas as pd
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[1]
POLICY = {"getup_go2_priv": "priv", "getup_go2_sym": "sym", "getup_go2_dr": "dr", "getup_go2_dr_gentle": "dr_gentle"}
VARIANT = {"dr": "priv", "dr_gentle": "priv"}      # network / runner config used to load the checkpoint
WARM_START = {"dr": 2499, "dr_gentle": 2499}    # two-stage runs start from priv model_2499 (docs/dr_plan.md)
KEEP = re.compile(r"^(Train/mean_reward|Episode_Termination/.*|Episode_Reward/.*|Perf/total_fps|"
                  r"Loss/learning_rate|Policy/mean_std)$")


def main():
    runs, curves, summary = [], [], []
    for exp, policy in POLICY.items():
        for d in sorted((ROOT / "logs" / "rsl_rl" / exp).glob("*_seed*")):
            seed = int(d.name.rsplit("seed", 1)[1])
            ckpts = sorted(d.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
            if not ckpts:
                continue
            agent = yaml.unsafe_load((d / "params" / "agent.yaml").read_text())
            last = int(ckpts[-1].stem.split("_")[1])
            start = WARM_START.get(policy, 0)          # two-stage runs continue the iteration count
            if last < start + agent["max_iterations"] - 1:
                print(f"skip {d.name}: at iteration {last} of {agent['max_iterations']}")
                continue
            out = ROOT / "results" / "policies" / f"{policy}_seed{seed}"
            out.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ckpts[-1], out / ckpts[-1].name)
            for f in list((d / "params").glob("*")) + ([d / "run.json"] if (d / "run.json").exists() else []):
                shutil.copy2(f, out / f.name)
            ea = EventAccumulator(str(d), size_guidance={"scalars": 0})
            ea.Reload()
            tags = ea.Tags()["scalars"]
            for tag in tags:
                if KEEP.match(tag):
                    curves += [dict(policy=policy, seed=seed, iteration=e.step, tag=tag, value=e.value)
                               for e in ea.Scalars(tag)]
            ref = ea.Scalars("Train/mean_reward")
            env = yaml.unsafe_load((d / "params" / "env.yaml").read_text())
            n_envs, n_steps = env["scene"]["num_envs"], agent["num_steps_per_env"]

            def final(tag, k=50):
                v = [e.value for e in ea.Scalars(tag)][-k:] if tag in tags else []
                return sum(v) / len(v) if v else float("nan")

            summary.append(dict(
                policy=policy, seed=seed, task=json.loads((d / "run.json").read_text()).get("task", "")
                if (d / "run.json").exists() else "", run_dir=str(d.relative_to(ROOT)),
                iterations=agent["max_iterations"], num_envs=n_envs, steps_per_env=n_steps,
                env_steps=agent["max_iterations"] * n_envs * n_steps,
                wall_time_s=round(ref[-1].wall_time - ref[0].wall_time),
                final_mean_reward=final("Train/mean_reward"),
                final_standing=final("Episode_Reward/standing") / 2.0,   # weight 2: share of steps standing
                final_upright=final("Episode_Reward/upright"),
                final_action_std=final("Policy/mean_std"),
                final_invalid_rate=final("Episode_Termination/invalid")))
            runs.append(dict(policy=policy, variant=VARIANT.get(policy, policy), seed=seed,
                             checkpoint=str((out / ckpts[-1].name).relative_to(ROOT))))
            print(f"collected {policy} seed {seed}: {ckpts[-1].name}")
    (ROOT / "results" / "runs.yaml").write_text(
        "# Final checkpoints evaluated by evaluation/evaluate.py (written by scripts/collect_runs.py)\n"
        + yaml.safe_dump(dict(runs=runs), sort_keys=False))
    pd.DataFrame(curves).to_csv(ROOT / "results" / "training_curves.csv", index=False, float_format="%.6g")
    pd.DataFrame(summary).to_csv(ROOT / "results" / "training_summary.csv", index=False, float_format="%.5g")
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
