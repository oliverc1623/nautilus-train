# ruff: noqa
"""
Launch parallel hyperparameter sweep jobs on Nautilus.

Usage:
    python nautilus/launch_sweep.py              # submit all jobs
    python nautilus/launch_sweep.py --dry-run    # print YAMLs without submitting
"""

import argparse
import copy
import itertools
import subprocess
from pathlib import Path

import yaml


TEMPLATE_PATH = Path(__file__).parent / "job-template.yaml"


def make_job_name(script: str, params: dict) -> str:
    """Generate a k8s-safe job name from script name and params."""
    base = Path(script).stem.replace("_", "-")
    parts = [base]
    for k, v in params.items():
        short_key = k.replace("_", "")[:6]
        short_val = str(v).replace(".", "").replace("-", "n")
        parts.append(f"{short_key}-{short_val}")
    name = "-".join(parts)[:63]  # k8s name limit
    return name.lower()


def build_args(script: str, params: dict) -> list[str]:
    """Build the command + args list for the container."""
    return [f"--{k.replace('_', '-')}={v}" for k, v in params.items()]


def launch_sweep(script: str, sweep_params: dict, *, dry_run: bool = False):
    """Submit one Job per parameter combination."""
    template = yaml.safe_load(TEMPLATE_PATH.read_text())
    keys = list(sweep_params.keys())
    combos = list(itertools.product(*[sweep_params[k] for k in keys]))

    print(f"Launching {len(combos)} jobs for {script}")

    for combo in combos:
        params = dict(zip(keys, combo, strict=False))
        job = copy.deepcopy(template)

        name = make_job_name(script, params)
        job["metadata"]["name"] = name
        container = job["spec"]["template"]["spec"]["containers"][0]
        container["command"] = ["python", f"beware/{script}"]
        container["args"] = build_args(script, params)

        job_yaml = yaml.dump(job)

        if dry_run:
            print(f"\n--- {name} ---")
            print(job_yaml)
        else:
            subprocess.run(
                ["kubectl", "apply", "-f", "-"],
                input=job_yaml.encode(),
                check=True,
            )
            print(f"  Submitted: {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Print jobs without submitting")
    args = parser.parse_args()

    # ---- Edit your sweep here ----
    launch_sweep(
        script="ppo.py",
        sweep_params={
            "seed": [1, 2, 3, 4, 5],
            "learning_rate": [1e-4, 3e-4, 1e-3],
            "track": [True],
        },
        dry_run=args.dry_run,
    )
