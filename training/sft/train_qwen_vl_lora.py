import argparse
import json
import os
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    Trainer,
    TrainingArguments,
    set_seed,
)
from peft import LoraConfig, get_peft_model


os.environ["TOKENIZERS_PARALLELISM"] = "false"

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class JsonlSFTDataset(Dataset):
    def __init__(self, path: str):
        self.path = Path(path)
        self.rows = load_jsonl(self.path)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]


def resolve_image_paths(images: list[str]) -> list[Path]:
    resolved = []
    for img in images or []:
        p = Path(img)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        resolved.append(p)
    return resolved


def extract_sample_fields(sample: dict):
    messages = sample["messages"]
    images = resolve_image_paths(sample.get("images", []))

    if messages[0]["role"] == "system":
        system_text = messages[0]["content"]
        user_text = messages[1]["content"]
        assistant_text = messages[-1]["content"]
    else:
        system_text = ""
        user_text = messages[0]["content"]
        assistant_text = messages[-1]["content"]

    return system_text, user_text, assistant_text, images


def build_messages(system_text: str, user_text: str, assistant_text: str | None, images: list[Path]):
    messages = []

    if system_text:
        messages.append(
            {
                "role": "system",
                "content": [{"type": "text", "text": system_text}],
            }
        )

    user_content = []
    for img in images:
        user_content.append({"type": "image", "image": str(img)})
    user_content.append({"type": "text", "text": user_text})

    messages.append(
        {
            "role": "user",
            "content": user_content,
        }
    )

    if assistant_text is not None:
        messages.append(
            {
                "role": "assistant",
                "content": [{"type": "text", "text": assistant_text}],
            }
        )

    return messages


class SingleSampleCollator:
    def __init__(self, processor):
        self.processor = processor

    def _processor_call(self, text: str, images: list[Image.Image]):
        kwargs = {
            "text": [text],
            "padding": True,
            "return_tensors": "pt",
        }
        if images:
            kwargs["images"] = images
        return self.processor(**kwargs)

    def __call__(self, features):
        if len(features) != 1:
            raise ValueError(f"SingleSampleCollator expects batch size 1, got {len(features)}")

        sample = features[0]
        system_text, user_text, assistant_text, image_paths = extract_sample_fields(sample)

        pil_images = [Image.open(p).convert("RGB") for p in image_paths]

        prompt_messages = build_messages(
            system_text=system_text,
            user_text=user_text,
            assistant_text=None,
            images=image_paths,
        )
        full_messages = build_messages(
            system_text=system_text,
            user_text=user_text,
            assistant_text=assistant_text,
            images=image_paths,
        )

        prompt_text = self.processor.apply_chat_template(
            prompt_messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        full_text = self.processor.apply_chat_template(
            full_messages,
            tokenize=False,
            add_generation_prompt=False,
        )

        prompt_inputs = self._processor_call(prompt_text, pil_images)
        full_inputs = self._processor_call(full_text, pil_images)

        labels = full_inputs["input_ids"].clone()
        prompt_len = min(prompt_inputs["input_ids"].shape[1], labels.shape[1])

        labels[:, :prompt_len] = -100
        if "attention_mask" in full_inputs:
            labels = labels.masked_fill(full_inputs["attention_mask"] == 0, -100)

        batch = {k: v for k, v in full_inputs.items()}
        batch["labels"] = labels

        return batch


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--train-file", type=str, required=True)
    parser.add_argument("--eval-file", type=str, required=False, default="")
    parser.add_argument("--output-dir", type=str, required=True)

    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--save-steps", type=int, default=4)
    parser.add_argument("--eval-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)

    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    processor = AutoProcessor.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        local_files_only=True,
    )

    if hasattr(processor, "tokenizer"):
        if processor.tokenizer.pad_token is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token
        processor.tokenizer.padding_side = "right"

    train_dataset = JsonlSFTDataset(args.train_file)
    eval_dataset = JsonlSFTDataset(args.eval_file) if args.eval_file else None

    print(f"Loaded train dataset: {len(train_dataset)} samples")
    if eval_dataset is not None:
        print(f"Loaded eval dataset: {len(eval_dataset)} samples")

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        trust_remote_code=True,
        local_files_only=True,
    )

    model.config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()

    peft_config = LoraConfig(
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
    )

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    training_kwargs = dict(
        output_dir=args.output_dir,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        logging_steps=1,
        save_steps=args.save_steps,
        save_total_limit=2,
        bf16=torch.cuda.is_available(),
        fp16=False,
        remove_unused_columns=False,
        report_to="none",
        dataloader_pin_memory=False,
        optim="adamw_torch",
    )

    if eval_dataset is not None and args.eval_steps > 0:
        training_kwargs["eval_strategy"] = "steps"
        training_kwargs["eval_steps"] = args.eval_steps
    else:
        training_kwargs["eval_strategy"] = "no"

    training_args = TrainingArguments(**training_kwargs)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=SingleSampleCollator(processor),
    )

    trainer.train()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)

    print(f"Smoke SFT training finished. Output saved to: {args.output_dir}")


if __name__ == "__main__":
    main()