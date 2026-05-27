"""Generate Kubernetes Job YAML for a BC-coefficient Pareto sweep (SAC-BC + HR-PPO)."""

import argparse
from datetime import datetime


ALGORITHMS = {
    "sacbc": {
        "command": "python -u beware/sac_bc.py --track --num-envs 10 --no-render-eval --eval_freq 100000 --dataset metadrive_env/adversary-idm-mixed-v1 --save_model",  # noqa: E501
        "coef_flag": "--bc-coef",
        "default_coefs": [0.0, 0.25, 1.0, 4.0],
    },
    "hrppo": {
        "command": "python -u beware/hr_ppo.py --track --num-envs 10 --no-render-eval --bc_model_path bc_idm_model.pth --eval_freq 100000 --save_model",  # noqa: E501
        "coef_flag": "--kl-coef",
        "default_coefs": [0.0, 0.05, 0.2, 0.8],
    },
}

JOB_TEMPLATE = """\
apiVersion: batch/v1
kind: Job
metadata:
  name: beware-{algo}-bc{coef_slug}-s{seed}
  namespace: gilpin-lab
spec:
  backoffLimit: 0
  template:
    spec:
      restartPolicy: Never
      containers:
      - name: train
        image: elochang/beware:latest
        command: ["bash", "-c", "{command} {coef_flag} {coef} --seed {seed} --wandb-group {group} --wandb-job-type train"]
        workingDir: /app
        resources:
          limits:
            nvidia.com/gpu: "1"
            memory: "28Gi"
            cpu: "10"
          requests:
            nvidia.com/gpu: "1"
            memory: "24Gi"
            cpu: "8"
        env:
        - name: HF_HOME
          value: /mnt/data/hf_cache
        - name: MINARI_DATASETS_PATH
          value: /mnt/data/minari
        - name: WANDB_API_KEY
          valueFrom:
            secretKeyRef:
              name: wandb-secret
              key: api-key
        volumeMounts:
        - name: storage
          mountPath: /mnt/data
        - name: dshm
          mountPath: /dev/shm
      affinity:
        nodeAffinity:
          requiredDuringSchedulingIgnoredDuringExecution:
            nodeSelectorTerms:
            - matchExpressions:
              - key: nvidia.com/gpu.product
                operator: In
                values:
                - NVIDIA-GeForce-RTX-3090
                - NVIDIA-GeForce-RTX-RTX-4090
                - NVIDIA-GeForce-RTX-2080-Ti
                - NVIDIA-RTX-A5000
                - NVIDIA-A10
                - NVIDIA-TITAN-RTX
                - Quadro-RTX-6000
      volumes:
      - name: storage
        persistentVolumeClaim:
          claimName: elochang-volume
      - name: dshm
        emptyDir:
          medium: Memory
          sizeLimit: 8Gi"""


def coef_to_slug(coef: float) -> str:
    """DNS-1123 safe slug for a float coefficient: 0.25 -> '0p25', 4.0 -> '4p0'."""
    return f"{coef:g}".replace(".", "p").replace("-", "neg")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--algos", nargs="+", default=list(ALGORITHMS.keys()), choices=list(ALGORITHMS.keys()))
    parser.add_argument(
        "--sacbc-coefs",
        type=float,
        nargs="+",
        default=ALGORITHMS["sacbc"]["default_coefs"],
        help="BC coefficients for SAC-BC (--bc-coef)",
    )
    parser.add_argument(
        "--hrppo-coefs",
        type=float,
        nargs="+",
        default=ALGORITHMS["hrppo"]["default_coefs"],
        help="KL-to-BC coefficients for HR-PPO (--kl-coef)",
    )
    parser.add_argument(
        "--sweep-name",
        default=datetime.now().strftime("bcsweep-%Y%m%d-%H%M"),  # noqa: DTZ005
        help="sweep identifier; wandb group is '{sweep-name}-{algo}-bc{coef}'",
    )
    parser.add_argument("-o", "--output", default="sweep_bc_generated.yaml")
    args = parser.parse_args()

    coefs_by_algo = {"sacbc": args.sacbc_coefs, "hrppo": args.hrppo_coefs}

    jobs = []
    for algo in args.algos:
        spec = ALGORITHMS[algo]
        for coef in coefs_by_algo[algo]:
            coef_slug = coef_to_slug(coef)
            for seed in args.seeds:
                jobs.append(  # noqa: PERF401
                    JOB_TEMPLATE.format(
                        algo=algo,
                        coef=coef,
                        coef_slug=coef_slug,
                        coef_flag=spec["coef_flag"],
                        seed=seed,
                        command=spec["command"],
                        group=f"{args.sweep_name}-{algo}-bc{coef_slug}",
                    ),
                )

    output = "\n---\n".join(jobs) + "\n"
    with open(args.output, "w") as f:  # noqa: PTH123
        f.write(output)

    n = len(jobs)
    breakdown = ", ".join(f"{algo}={len(coefs_by_algo[algo])}coefs" for algo in args.algos)
    print(f"Generated {n} jobs ({breakdown}, {len(args.seeds)} seeds) -> {args.output}")
    print(f"\nTo launch:  kubectl apply -f {args.output}")
    print("To monitor: kubectl get jobs -n gilpin-lab | grep beware")
    print(f"To nuke:    kubectl delete jobs -n gilpin-lab -l 'job-name in ({','.join(j.split(chr(10))[3].split('name: ')[1] for j in jobs)})'")


if __name__ == "__main__":
    main()
