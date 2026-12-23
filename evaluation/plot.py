"""Regenerates every table and figure from the raw CSVs only (no simulator needed).

    ./run.sh evaluation/plot.py

Inputs : results/eval.csv, results/training_curves.csv, results/eval_repeat.csv (optional),
         configs/benchmark.yaml
Outputs: results/summary.csv, results/summary.md, results/comparison.md, results/repeatability.md,
         media/fig_success_vs_perturbation.png, media/fig_effort.png, media/fig_training.png

Uncertainty.  Episodes of one variant are pooled for the Wilson interval; with several training
seeds the per-seed rates are reported next to it, because episodes of the same checkpoint are not
independent draws of "a policy trained this way".
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from evaluation.metrics import wilson  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LABEL = {"priv": "privileged critic", "sym": "symmetric critic", "dr": "priv + randomization (dr)",
         "dr_gentle": "dr + strong impact/speed penalties (dr_gentle)"}
COLOR = {"priv": "#1f77b4", "sym": "#d95f02", "dr": "#1b9e77", "dr_gentle": "#7570b3"}
MARK = {"priv": "o", "sym": "s", "dr": "^", "dr_gentle": "D"}
# benchmark levels outside the training ranges of dr / dr_gentle (docs/dr_plan.md)
OUTSIDE_DR = {"friction_0.1", "mass_12kg", "torque_0.5", "torque_0.4", "delay_4"}
NOTE_DR = "\n‡ outside the randomization ranges of dr / dr_gentle (docs/dr_plan.md): extrapolation.\n"
FACTORS = {"friction": "foot-ground friction coefficient", "mass": "mass added to the base [kg]",
           "torque": "motor torque, fraction of nominal", "delay": "action delay [control steps of 20 ms]"}
NOMINAL_LEVEL = {"friction": 1.0, "mass": 0.0, "torque": 1.0, "delay": 0}
DATASET = {"test": "synthetic test poses", "p2": "real falls of Project 2"}
DR_POL = {"dr", "dr_gentle"}
STRESS: set = set()      # conditions of the stress extension (configs/benchmark.yaml), marked with a dagger
NOTE_STRESS = ("\n† stress extension: added after the pre-registered grid saturated on seed 0 "
               "(see configs/benchmark.yaml).\n")


def cname(c: str, dr: bool = False) -> str:
    return f"{c}{' †' if c in STRESS else ''}{' ‡' if dr and c in OUTSIDE_DR else ''}"


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (pol, ds, cond), g in df.groupby(["policy", "dataset", "condition"], sort=False):
        n, k = len(g), int(g.success.sum())
        lo, hi = wilson(k, n)
        per_seed = g.groupby("seed").success.mean()
        ok = g[g.success == 1]
        rows.append(dict(
            policy=pol, dataset=ds, condition=cond, factor=g.factor.iloc[0], level=g.level.iloc[0],
            seeds=g.seed.nunique(), episodes=n, successes=k, success_rate=k / n, ci95_lo=lo, ci95_hi=hi,
            seed_min=per_seed.min(), seed_max=per_seed.max(),
            success_back=g[g.category == "back"].success.mean(), success_belly=g[g.category == "belly"].success.mean(),
            time_to_stand_median_s=ok.time_to_stand_s.median(), time_to_stand_p95_s=ok.time_to_stand_s.quantile(0.95),
            invalid=int(g.invalid.sum()), peak_torque_frac_median=g.peak_torque_frac.median(),
            peak_speed_ratio_p95=g.peak_speed_ratio.quantile(0.95), peak_trunk_force_p95_N=g.peak_trunk_force_N.quantile(0.95),
            energy_median_J=g.energy_J.median()))
    return pd.DataFrame(rows)


def to_markdown(s: pd.DataFrame) -> str:
    out = ["| dataset | condition | policy | episodes (seeds) | success [95 % CI] | per-seed range | back / belly | "
           "time to stand, median / p95 [s] | peak joint speed / limit, p95 | peak trunk force p95 [N] | invalid |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in s.iterrows():
        rng = f"{r.seed_min:.3f}–{r.seed_max:.3f}" if r.seeds > 1 else "-"
        out.append(f"| {r.dataset} | {cname(r.condition, DR_POL & set(s.policy))} | {r.policy} | {r.episodes} ({r.seeds}) | "
                   f"{r.success_rate:.3f} [{r.ci95_lo:.3f}, {r.ci95_hi:.3f}] | {rng} | "
                   f"{r.success_back:.3f} / {r.success_belly:.3f} | {r.time_to_stand_median_s:.2f} / {r.time_to_stand_p95_s:.2f} | "
                   f"{r.peak_speed_ratio_p95:.2f} | {r.peak_trunk_force_p95_N:.0f} | {r.invalid} |")
    return ("\n".join(out) + "\n" + (NOTE_STRESS if STRESS & set(s.condition) else "")
            + (NOTE_DR if DR_POL & set(s.policy) else ""))


def comparison(df: pd.DataFrame, order: dict, a: str = "priv", b: str = "sym") -> str:
    """Success-rate difference a - b per (dataset, condition), Newcombe interval on pooled episodes
    (episode sampling only) and the per-seed rates (the evidence about the training recipes)."""
    rows = [f"| dataset | condition | {a} | {b} | difference [95 % CI] | CI excludes 0 | {a}, per seed | {b}, per seed | "
            "per-seed values separate |", "|---|---|---|---|---|---|---|---|---|"]
    dr = bool(DR_POL & {a, b})
    for ds in df.dataset.unique():
        for cond in sorted(df[df.dataset == ds].condition.unique(), key=order.get):
            ga, gb = (df[(df.dataset == ds) & (df.condition == cond) & (df.policy == p)] for p in (a, b))
            if not len(ga) or not len(gb):
                continue
            ka, kb = int(ga.success.sum()), int(gb.success.sum())
            pa, pb = ka / len(ga), kb / len(gb)
            (la, ua), (lb, ub) = wilson(ka, len(ga)), wilson(kb, len(gb))
            d = pa - pb
            lo = d - np.sqrt((pa - la) ** 2 + (ub - pb) ** 2)
            hi = d + np.sqrt((ua - pa) ** 2 + (pb - lb) ** 2)
            sa, sb = (g.groupby("seed").success.mean().sort_index() for g in (ga, gb))
            seeds = [" / ".join(f"{v:.3f}" for v in x) for x in (sa, sb)]
            sep = (f"{a} higher" if sa.min() > sb.max() else f"{a} lower" if sa.max() < sb.min() else "no (overlap)")
            rows.append(f"| {ds} | {cname(cond, dr)} | {pa:.3f} | {pb:.3f} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] | "
                        f"{'yes' if lo > 0 or hi < 0 else 'no'} | {seeds[0]} | {seeds[1]} | {sep} |")
    return ("\n".join(rows) + "\n" + (NOTE_STRESS if STRESS & set(df.condition) else "")
            + (NOTE_DR if dr else ""))


def effort_table(df: pd.DataFrame, policies=("priv", "dr", "dr_gentle")) -> str:
    """Nominal condition, per policy and seed: how the robot gets up (all episodes; time over successes)."""
    d = df[(df.condition == "nominal") & df.policy.isin(policies)]
    rows = ["| dataset | policy | seed | success | time to stand, median [s] | peak joint speed / limit, p95 | "
            "peak trunk+head force p95 [N] | episodes with trunk+head contact | energy, median [J] |",
            "|---|---|---|---|---|---|---|---|---|"]
    for (ds, pol, seed), g in sorted(d.groupby(["dataset", "policy", "seed"]),
                                     key=lambda kv: (kv[0][0], policies.index(kv[0][1]), kv[0][2])):
        rows.append(f"| {ds} | {pol} | {seed} | {g.success.mean():.3f} | {g[g.success == 1].time_to_stand_s.median():.2f} | "
                    f"{g.peak_speed_ratio.quantile(0.95):.2f} | {g.peak_trunk_force_N.quantile(0.95):.0f} | "
                    f"{(g.peak_trunk_force_N > 0).mean():.2f} | {g.energy_J.median():.0f} |")
    return "\n".join(rows) + "\n"


def repeatability(df: pd.DataFrame, rep: pd.DataFrame) -> str:
    key = ["policy", "seed", "dataset", "condition", "pose_id"]
    m = df.merge(rep, on=key, suffixes=("", "_rep"))
    rows = ["| critic | seed | dataset | condition | episodes | success run 1 | run 2 | episodes whose outcome differs | "
            "median |Δ time to stand| [s] |", "|---|---|---|---|---|---|---|---|---|"]
    for (p, s, ds, c), g in m.groupby(["policy", "seed", "dataset", "condition"]):
        dt = (g.time_to_stand_s - g.time_to_stand_s_rep).abs().median()
        rows.append(f"| {p} | {s} | {ds} | {cname(c)} | {len(g)} | {g.success.mean():.3f} | {g.success_rep.mean():.3f} | "
                    f"{int((g.success != g.success_rep).sum())} | {dt:.3f} |")
    return ("Run-to-run repeatability: the same checkpoints evaluated twice (the GPU physics is not "
            "bit-reproducible).\n\n" + "\n".join(rows) + "\n")


def fig_success(s: pd.DataFrame, ds: str, policies=("priv", "sym"), suffix: str = ""):
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), sharey=True)
    sd = s[s.dataset == ds]
    for ax, (fac, xlabel) in zip(axes, FACTORS.items()):
        for pol in policies:
            nom = sd[(sd.policy == pol) & (sd.condition == "nominal")]
            g = sd[(sd.policy == pol) & (sd.factor == fac)]
            if not len(g) or not len(nom):
                continue
            g = pd.concat([nom.assign(level=NOMINAL_LEVEL[fac]), g]).sort_values("level")
            x = g.level.astype(float).values
            ax.errorbar(x, g.success_rate, yerr=[g.success_rate - g.ci95_lo, g.ci95_hi - g.success_rate],
                        color=COLOR[pol], marker=MARK[pol], capsize=3, label=f"{LABEL[pol]} ({int(g.seeds.max())} seeds pooled)")
            if g.seeds.max() > 1:
                ax.fill_between(x, g.seed_min, g.seed_max, color=COLOR[pol], alpha=0.15, lw=0)
            st = g[g.condition.isin(STRESS)]
            ax.scatter(st.level.astype(float), st.success_rate, s=110, facecolors="white", edgecolors=COLOR[pol],
                       marker=MARK[pol], zorder=3, label="stress extension (added after saturation)"
                       if pol == policies[-1] and len(st) else None)
        ax.axvline(NOMINAL_LEVEL[fac], color="grey", ls=":", lw=1)
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("success rate (standing 1 s within 6 s)")
    axes[0].set_ylim(-0.03, 1.03)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(lab), fontsize=9, frameon=False)
    fig.suptitle(f"Getup success vs. perturbation, one factor at a time, {DATASET[ds]}\n(error bars: 95 % Wilson "
                 "CI on pooled episodes; shaded: min–max over training seeds; dotted: training condition)")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(ROOT / "media" / f"fig_success_vs_perturbation_{ds}{suffix}.png", dpi=130)
    plt.close(fig)


def fig_effort(df: pd.DataFrame):
    d = df[(df.condition == "nominal") & (df.dataset == "test")]
    cols = [("time_to_stand_s", "time to stand [s] (successes)"), ("peak_torque_frac", "peak |torque| / limit"),
            ("peak_speed_ratio", "peak |joint speed| / motor limit"), ("energy_J", "mechanical energy [J]")]
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
    for ax, (c, lab) in zip(axes, cols):
        data, ticks = [], []
        for pol in LABEL:
            for cat in ("back", "belly"):
                v = d[(d.policy == pol) & (d.category == cat)][c].dropna()
                if len(v):
                    data.append(v.values)
                    ticks.append(f"{pol}\n{cat}")
        if data:
            ax.boxplot(data, showfliers=False)
            ax.set_xticks(range(1, len(ticks) + 1), ticks)
        if c == "peak_speed_ratio":
            ax.axhline(1.0, color="grey", ls=":", lw=1)
        ax.set_title(lab, fontsize=10)
        ax.grid(alpha=0.3)
    fig.suptitle("Nominal condition, synthetic test poses: how the robots get up (boxes: quartiles; whiskers: 1.5 IQR)")
    fig.tight_layout()
    fig.savefig(ROOT / "media" / "fig_effort.png", dpi=130)
    plt.close(fig)


def fig_training():
    p = ROOT / "results" / "training_curves.csv"
    if not p.exists():
        return
    c = pd.read_csv(p)
    tags = [("Episode_Reward/standing", "share of steps standing (training)", 0.5),
            ("Episode_Reward/upright", "upright term (training)", 1.0),
            ("Policy/mean_std", "policy action std", 1.0)]
    fig, axes = plt.subplots(1, 3, figsize=(16, 3.8))
    for ax, (tag, lab, scale) in zip(axes, tags):
        for (pol, seed), g in c[c.tag == tag].groupby(["policy", "seed"]):
            g = g.sort_values("iteration")
            ax.plot(g.iteration, g.value.rolling(20, min_periods=1).mean() * scale, color=COLOR.get(pol, "k"),
                    alpha=0.8, label=f"{LABEL.get(pol, pol)}" if seed == 0 else None)
        ax.set_xlabel("PPO iteration")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=9)
    fig.suptitle("Training curves, one line per seed (20-iteration moving average), measured in the training environment")
    fig.tight_layout()
    fig.savefig(ROOT / "media" / "fig_training.png", dpi=130)
    plt.close(fig)


def main():
    bench = yaml.safe_load((ROOT / "configs" / "benchmark.yaml").read_text())
    stress = bench.get("stress_conditions", [])
    STRESS.update(c["name"] for c in stress)
    # main grid first, then each stress level after the main levels of its factor
    order = {c["name"]: i for i, c in enumerate(bench["conditions"] + stress)}
    df = pd.read_csv(ROOT / "results" / "eval.csv")
    df = df[df.repeat == 0]
    s = summarise(df)
    s = s.sort_values(by=["dataset", "condition", "policy"],
                      key=lambda col: col.map(order) if col.name == "condition" else col).reset_index(drop=True)
    s.to_csv(ROOT / "results" / "summary.csv", index=False, float_format="%.5g")
    (ROOT / "results" / "summary.md").write_text(to_markdown(s))
    if {"priv", "sym"} <= set(df.policy):
        (ROOT / "results" / "comparison.md").write_text(comparison(df, order))
    if {"dr", "priv"} <= set(df.policy):
        (ROOT / "results" / "comparison_dr.md").write_text(comparison(df, order, "dr", "priv"))
    if {"priv", "dr", "dr_gentle"} <= set(df.policy):
        (ROOT / "results" / "effort_dr.md").write_text(effort_table(df))
    if {"dr", "dr_gentle"} <= set(df.policy):
        (ROOT / "results" / "comparison_gentle.md").write_text(comparison(df, order, "dr_gentle", "dr"))
    for ds in df.dataset.unique():
        fig_success(s, ds)
        if DR_POL & set(df.policy):
            fig_success(s, ds, [p for p in ("priv", "dr", "dr_gentle") if p in set(df.policy)], "_dr")
    fig_effort(df)
    fig_training()
    rep = ROOT / "results" / "eval_repeat.csv"
    if rep.exists():
        (ROOT / "results" / "repeatability.md").write_text(repeatability(df, pd.read_csv(rep)))
    print(to_markdown(s))


if __name__ == "__main__":
    main()
