# nautilus-train

Kubernetes job tooling for running training workloads on the [NRP Nautilus](https://nrp.ai/) GPU cluster (namespace `gilpin-lab`). It bundles two things:

- **Sweep launchers** — Python scripts that generate and submit batches of Kubernetes `Job`s for reinforcement-learning experiments (the `beware` project).
- **`llm_finetune/`** — a self-contained multi-GPU LoRA fine-tuning demo with its own Docker image.

All jobs run on NVIDIA GPUs, log to Weights & Biases via a `wandb-secret`, and mount a shared PVC (`elochang-volume`) at `/mnt/data` for datasets and checkpoints.

## Layout

| Path | Description |
|------|-------------|
| `launch_sweep.py` | Submits one `Job` per parameter combination (cartesian product) by filling in `job-template.yaml` and piping to `kubectl apply`. Supports `--dry-run`. |
| `job-template.yaml` | Base single-GPU `Job` spec consumed by `launch_sweep.py`. |
| `sweep.py` | Generates a multi-document YAML of `Job`s across algorithms (`ppo`, `hrppo`, `sac`, `sacbc`, `calql`) and seeds. Writes to a file you then `kubectl apply`. |
| `sweep_bc_coef.py`, `sweep_sac_bc_vs_kl.py`, `sweep_td3bc_coef.py` | Algorithm-specific sweep generators (BC coefficient, SAC+BC vs. KL, TD3+BC coefficient). |
| `pod.yaml` | A bare long-lived GPU pod (`sleep infinity`) for interactive debugging / `kubectl exec`. |
| `llm_finetune/` | Standalone LLM fine-tuning project — see below. |

## Sweeps

Two complementary workflows:

**`launch_sweep.py`** — submit directly from a template:

```bash
python launch_sweep.py --dry-run   # print the generated Job YAMLs
python launch_sweep.py             # kubectl apply each one
```

Edit the `launch_sweep(...)` call at the bottom of the file to set the target script and `sweep_params`.

**`sweep.py`** — generate a YAML file first, then apply:

```bash
python sweep.py --algos ppo sac --seeds 1 2 3 -o sweep_generated.yaml
kubectl apply -f sweep_generated.yaml
kubectl get jobs -n gilpin-lab | grep beware   # monitor
```

## llm_finetune

Multi-GPU supervised fine-tuning (SFT) with LoRA, built on `transformers` + `trl` + `peft`.

- `train.py` — LoRA-fine-tunes a causal LM (default `Qwen/Qwen2.5-0.5B`) on `tatsu-lab/alpaca`. Launched with `torchrun --nproc_per_node=N train.py`; HF `Trainer` handles DDP. All hyperparameters are env-overridable (`MODEL_NAME`, `DATASET_NAME`, `OUTPUT_DIR`, `LR`, `LORA_R`, `MAX_SEQ_LENGTH`).
- `Dockerfile` — builds on `pytorch/pytorch:2.4.0-cuda12.1`. **Dependency versions in `requirements.txt` are pinned** for compatibility with torch 2.4.0 (newer `transformers` breaks the import path, and `trl` 0.12+ changed the `SFTTrainer` API).
- `requirements.txt` — pinned `transformers`, `trl`, `peft`, `datasets`, `accelerate`, `bitsandbytes` (+ `rich`).
- `job.yaml` — 2-GPU Kubernetes `Job` running `torchrun --nproc_per_node=2 train.py`.

Build, push, and run:

```bash
cd llm_finetune
docker build -t <registry>/llmft:latest .
docker push <registry>/llmft:latest
kubectl apply -f job.yaml
```

## Prerequisites

- `kubectl` configured for the Nautilus cluster with access to the `gilpin-lab` namespace.
- A `wandb-secret` Secret (key `api-key`) in the namespace for W&B logging.
- The `elochang-volume` PVC mounted for shared storage.
- Docker access to a registry the cluster can pull from.
