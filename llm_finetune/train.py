"""Simple multi-GPU SFT fine-tuning example.

Launch with:
    torchrun --nproc_per_node=NUM_GPUS train.py
"""

import os

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import SFTTrainer


MODEL_NAME = os.environ.get("MODEL_NAME", "Qwen/Qwen2.5-0.5B")
DATASET_NAME = os.environ.get("DATASET_NAME", "tatsu-lab/alpaca")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "/mnt/data/runs/llm-finetune")
LR = float(os.environ.get("LR", "2e-4"))
LORA_R = int(os.environ.get("LORA_R", "16"))
MAX_SEQ_LENGTH = int(os.environ.get("MAX_SEQ_LENGTH", "512"))


def format_example(example: dict) -> dict:
    instruction = example["instruction"]
    inp = example.get("input", "")
    response = example["output"]
    if inp:
        text = f"### Instruction:\n{instruction}\n\n### Input:\n{inp}\n\n### Response:\n{response}"
    else:
        text = f"### Instruction:\n{instruction}\n\n### Response:\n{response}"
    return {"text": text}


def main() -> None:
    dataset = load_dataset(DATASET_NAME, split="train[:5000]")
    dataset = dataset.map(format_example, remove_columns=dataset.column_names)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )

    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_R * 2,
        target_modules="all-linear",
        lora_dropout=0.05,
        task_type="CAUSAL_LM",
    )

    # torchrun sets LOCAL_RANK automatically — Trainer picks it up for DDP
    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=LR,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=True,
        logging_steps=10,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=3,
        report_to="wandb" if os.environ.get("WANDB_API_KEY") else "none",
        run_name=os.environ.get("WANDB_RUN_NAME", "llm-finetune"),
        ddp_find_unused_parameters=False,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        peft_config=lora_config,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH,
        args=args,
    )

    trainer.train()
    trainer.save_model(OUTPUT_DIR)


if __name__ == "__main__":
    main()
