"""Generate Kubernetes Job YAML for a BC-anchor weight Pareto sweep (TD3+BC anchored)."""

import argparse
from datetime import datetime


COMMAND = (
    "python -u beware/td3_bc.py --track --num-envs 10 --no-render-eval "
    "--eval_freq 100000 --dataset metadrive_env/adversary-idm-mixed-v1 "
    "--buffer_size 500000 --save_model"
)
COEF_FLAG = "--bc-weight"
DEFAULT_COEFS = [0.0, 0.25, 1.0, 4.0]

JOB_TEMPLATE = """\
apiVersion: batch/v1
kind: Job
metadata:
  name: beware-td3bc-bc{coef_slug}-s{seed}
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
    """DNS-1123 safe slug for a float coefficient: 0.5 -> '0p5', 2.0 -> '2p0'."""
    return f"{coef:g}".replace(".", "p").replace("-", "neg")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument(
        "--coefs",
        type=float,
        nargs="+",
        default=DEFAULT_COEFS,
        help="BC anchor weights for TD3+BC (--bc-weight)",
    )
    parser.add_argument(
        "--sweep-name",
        default=datetime.now().strftime("td3bcsweep-%Y%m%d-%H%M"),  # noqa: DTZ005
        help="sweep identifier; wandb group is '{sweep-name}-td3bc-bc{coef}'",
    )
    parser.add_argument("-o", "--output", default="sweep_td3bc_generated.yaml")
    args = parser.parse_args()

    jobs = []
    for coef in args.coefs:
        coef_slug = coef_to_slug(coef)
        for seed in args.seeds:
            jobs.append(  # noqa: PERF401
                JOB_TEMPLATE.format(
                    coef=coef,
                    coef_slug=coef_slug,
                    coef_flag=COEF_FLAG,
                    seed=seed,
                    command=COMMAND,
                    group=f"{args.sweep_name}-td3bc-bc{coef_slug}",
                ),
            )

    output = "\n---\n".join(jobs) + "\n"
    with open(args.output, "w") as f:  # noqa: PTH123
        f.write(output)

    n = len(jobs)
    print(f"Generated {n} jobs (td3bc={len(args.coefs)}coefs, {len(args.seeds)} seeds) -> {args.output}")
    print(f"\nTo launch:  kubectl apply -f {args.output}")
    print("To monitor: kubectl get jobs -n gilpin-lab | grep beware")
    print(f"To nuke:    kubectl delete jobs -n gilpin-lab -l 'job-name in ({','.join(j.split(chr(10))[3].split('name: ')[1] for j in jobs)})'")


if __name__ == "__main__":
    main()
