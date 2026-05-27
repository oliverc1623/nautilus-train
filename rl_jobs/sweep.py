"""Generate Kubernetes Job YAML for a sweep across algorithms and seeds."""

import argparse
from datetime import datetime


ALGORITHMS = {
    "ppo": "python -u beware/ppo.py --track --num-envs 10 --no-render-eval --eval-freq 100000",
    "hrppo": "python -u beware/hr_ppo.py --track --num-envs 10 --no-render-eval",
    "sac": "python -u beware/sac.py --track --num-envs 10 --no-render-eval",
    "sacbc": "python -u beware/sac_bc.py --track --num-envs 10 --no-render-eval",
    "calql": "python -u beware/cal_ql.py --track --num-envs 4 --no-render-eval --pretrain-steps 50000 --batch-size 256 --cql-alpha 5.0 --cql-n-actions 10 --mixing-ratio 0.5 --q-lr 3e-4 --policy-lr 3e-4 --eval-freq 10000 --eval-episodes 3 --save-model",  # noqa: E501
}

JOB_TEMPLATE = """\
apiVersion: batch/v1
kind: Job
metadata:
  name: beware-{algo}-s{seed}
  namespace: gilpin-lab
spec:
  backoffLimit: 0
  template:
    spec:
      restartPolicy: Never
      containers:
      - name: train
        image: elochang/beware:latest
        command: ["bash", "-c", "{command} --seed {seed} --wandb-group {group} --wandb-job-type train"]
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--algos", nargs="+", default=list(ALGORITHMS.keys()), choices=list(ALGORITHMS.keys()))
    parser.add_argument(
        "--sweep-name",
        default=datetime.now().strftime("sweep-%Y%m%d-%H%M"),  # noqa: DTZ005
        help="sweep identifier; wandb group is '{sweep-name}-{algo}'",
    )
    parser.add_argument("-o", "--output", default="sweep_generated.yaml")
    args = parser.parse_args()

    jobs = []
    for algo in args.algos:
        for seed in args.seeds:
            jobs.append(  # noqa: PERF401
                JOB_TEMPLATE.format(
                    algo=algo,
                    seed=seed,
                    command=ALGORITHMS[algo],
                    group=f"{args.sweep_name}-{algo}",
                ),
            )

    output = "\n---\n".join(jobs) + "\n"
    with open(args.output, "w") as f:  # noqa: PTH123
        f.write(output)

    n = len(jobs)
    print(f"Generated {n} jobs ({len(args.algos)} algos x {len(args.seeds)} seeds) -> {args.output}")
    print(f"\nTo launch:  kubectl apply -f {args.output}")
    print("To monitor: kubectl get jobs -n gilpin-lab | grep beware")
    print(f"To nuke:    kubectl delete jobs -n gilpin-lab -l 'job-name in ({','.join(j.split(chr(10))[3].split('name: ')[1] for j in jobs)})'")


if __name__ == "__main__":
    main()
