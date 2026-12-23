"""Rewrites the generated blocks of BENCHMARK.md from the result files: no generated table is
typed by hand.

    ./run.sh evaluation/plot.py && ./run.sh scripts/update_readme.py

A block is the text between `<!-- BEGIN:name -->` and `<!-- END:name -->`.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def status() -> str:
    df = pd.read_csv(RES / "eval.csv")
    df = df[df.repeat == 0]
    parts = []
    for pol, g in df.groupby("policy"):
        seeds = sorted(g.seed.unique())
        parts.append(f"`{pol}`: {len(seeds)} training seed{'s' if len(seeds) > 1 else ''} ({', '.join(map(str, seeds))})")
    n = df.groupby("policy").seed.nunique().min()
    note = ("**One training seed per variant: a pilot.**" if n == 1 else
            f"{n} training seeds per variant; the per-seed columns show the seed-to-seed spread.")
    return f"Evaluated: {'; '.join(parts)}; {len(df)} episodes in total. {note}\n"


def training() -> str:
    p = RES / "training_summary.csv"
    if not p.exists():
        return "_No main run collected yet._\n"
    t = pd.read_csv(p)
    learn = learning_iteration()
    rows = ["| policy | seed | iterations | environment steps | wall time [min] | final mean return | "
            f"share of steps standing | first iteration with standing share ≥ {LEARN_TH} | final action std | "
            "invalid-state terminations |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    order = {"priv": 0, "sym": 1, "dr": 2, "dr_gentle": 3}
    for _, r in t.sort_values(["policy", "seed"], key=lambda c: c.map(order) if c.name == "policy" else c).iterrows():
        it = f"2500 + {r.iterations}" if r.policy in ("dr", "dr_gentle") else f"{r.iterations}"
        rows.append(f"| {r.policy} | {r.seed} | {it} | {r.env_steps / 1e6:.0f} M | {r.wall_time_s / 60:.0f} | "
                    f"{r.final_mean_reward:.1f} | {r.final_standing:.3f} | {learn.get((r.policy, r.seed), float('nan')):.0f} | "
                    f"{r.final_action_std:.3f} | {r.final_invalid_rate:.4f} |")
    return ("\n".join(rows) + "\n\nShare of steps standing: the standing reward term / its weight (2), in the training "
            f"environment.  First iteration: of its 20-iteration moving average reaching {LEARN_TH}.  `dr` / `dr_gentle`: "
            "1500 iterations started from `priv` seed k at iteration 2500 (steps, time and the training metrics are those "
            "of this second stage); their standing share is measured under randomization and with the policy's action "
            "noise, so it is not comparable with `priv` (see the domain randomization section).\n")


LEARN_TH = 0.4


def learning_iteration() -> dict:
    """(policy, seed) -> first PPO iteration at which the 20-iteration moving average of the share of
    steps standing (training environment) reaches LEARN_TH."""
    p = RES / "training_curves.csv"
    if not p.exists():
        return {}
    c = pd.read_csv(p)
    out = {}
    for (pol, seed), d in c[c.tag == "Episode_Reward/standing"].groupby(["policy", "seed"]):
        d = d.sort_values("iteration")
        sm = (d.value * 0.5).rolling(20, min_periods=1).mean()
        out[(pol, seed)] = d.iteration[sm >= LEARN_TH].min()
    return out


def videos() -> str:
    p = ROOT / "media" / "videos.csv"
    if not p.exists():
        return "_Not recorded yet._\n"
    v = pd.read_csv(p)
    v = v[~v.policy.astype(str).str.startswith("pilot")]
    if not len(v):
        return "_Not recorded yet._\n"
    rows = ["| clip | dataset | pose | start | policy | seed | condition | outcome |", "|---|---|---|---|---|---|---|---|"]
    v = v.assign(condition=v.get("condition", pd.Series(index=v.index, dtype=object)).fillna("nominal"))
    for _, r in v.iterrows():
        out = f"standing from {float(r.time_to_stand_s):.2f} s" if r.success else "did not get up in 6 s"
        rows.append(f"| [{r.file}](media/{r.file}) | {r.dataset} | {r.pose_id} | {r.category} | {r.policy} | {r.seed} | {r.condition} | {out} |")
    return "\n".join(rows) + "\n"


def onnx() -> str:
    p = RES / "onnx_check.csv"
    if not p.exists():
        return "_Not exported yet._\n"
    o = pd.read_csv(p).sort_values(["policy", "seed"])
    rows = ["| policy | seed | observations compared | max |Δ action| ONNX vs PyTorch (GPU) | max |Δ| TorchScript vs PyTorch (CPU) | "
            "ONNX Runtime CPU, median / p95 [µs] | PyTorch CPU, median / p95 [µs] |", "|---|---|---|---|---|---|---|"]
    for _, r in o.iterrows():
        rows.append(f"| {r.policy} | {r.seed} | {r.observations} | {r.max_abs_diff_onnx_vs_torch_gpu:.1e} | "
                    f"{r.max_abs_diff_jit_vs_torch_cpu:.1e} | {r.onnxruntime_cpu_p50_us:.0f} / {r.onnxruntime_cpu_p95_us:.0f} | "
                    f"{r.torch_cpu_p50_us:.0f} / {r.torch_cpu_p95_us:.0f} |")
    return "\n".join(rows) + "\n"


def read(name):
    return lambda: (RES / name).read_text() if (RES / name).exists() else "_Not available yet._\n"


BLOCKS = {"status": status, "comparison": read("comparison.md"), "summary": read("summary.md"),
          "repeatability": read("repeatability.md"), "training": training, "videos": videos,
          "onnx": onnx, "comparison_dr": read("comparison_dr.md"), "comparison_gentle": read("comparison_gentle.md"),
          "effort_dr": read("effort_dr.md"),
          "verify": lambda: "```\n" + (RES / "env" / "verify_perturbations.txt").read_text() + "```\n"}


def main():
    path = ROOT / "BENCHMARK.md"
    text = path.read_text()
    for name, fn in BLOCKS.items():
        pat = re.compile(rf"(<!-- BEGIN:{name} -->\n).*?(<!-- END:{name} -->)", re.S)
        assert pat.search(text), f"block {name} not found in README.md"
        body = fn()
        text = pat.sub(lambda m: m.group(1) + body + m.group(2), text)
    path.write_text(text)
    print("BENCHMARK.md updated:", ", ".join(BLOCKS))


if __name__ == "__main__":
    main()
