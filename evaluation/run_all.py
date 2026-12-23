"""Run the whole benchmark: one simulator process per (dataset, condition) (see evaluate.py).

    ./run.sh evaluation/run_all.py [--policies priv sym] [--conditions nominal torque_0.7] [--datasets test]
Resumable: evaluate.py skips (policy, seed) already in results/eval.csv.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", nargs="*")
    ap.add_argument("--conditions", nargs="*")
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--grid", choices=["main", "stress", "all"], default="all",
                    help="main: pre-registered conditions; stress: the extension added after saturation")
    args, extra = ap.parse_known_args()
    bench = yaml.safe_load((ROOT / "configs" / "benchmark.yaml").read_text())
    for ds in args.datasets or bench["datasets"]:
        grid = {"main": bench["conditions"], "stress": bench.get("stress_conditions", []),
                "all": bench["conditions"] + bench.get("stress_conditions", [])}[args.grid]
        for c in grid:
            if args.conditions and c["name"] not in args.conditions:
                continue
            cmd = [sys.executable, str(ROOT / "evaluation" / "evaluate.py"), "--dataset", ds, "--condition", c["name"], *extra]
            if args.policies:
                cmd += ["--policies", *args.policies]
            r = subprocess.run(cmd, capture_output=True, text=True)
            print("".join(l + "\n" for l in r.stdout.splitlines() if l.startswith("[eval]")), end="", flush=True)
            if r.returncode != 0:
                print(r.stdout[-3000:], r.stderr[-3000:])
                sys.exit(r.returncode)
