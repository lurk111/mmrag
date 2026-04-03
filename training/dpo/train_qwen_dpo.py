import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import AutoTokenizer, Qwen2_5_VLForConditionalGeneration, set_seed
from peft import PeftModel


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class DPOJsonlDataset(Dataset):
    def __init__(self, path: str):
        self.path = Path(path)
        self.rows = load_jsonl(self.path)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]


def build_prompt_text(tokenizer, system_text: str, user_text: str):
    messages = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_text},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def build_full_text(tokenizer, system_text: str, user_text: str, assistant_text: str):
    messages = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": assistant_text},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )


def encode_for_loss(tokenizer, prompt_text: str, full_text: str, device: str):
    prompt_inputs = tokenizer(prompt_text, return_tensors="pt")
    full_inputs = tokenizer(full_text, return_tensors="pt")

    input_ids = full_inputs["input_ids"].to(device)
    attention_mask = full_inputs["attention_mask"].to(device)

    labels = input_ids.clone()
    prompt_len = prompt_inputs["input_ids"].shape[1]
    labels[:, :prompt_len] = -100
    labels = labels.masked_fill(attention_mask == 0, -100)

    return input_ids, attention_mask, labels


def sequence_logprob(model, input_ids, attention_mask, labels):
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits[:, :-1, :].float()
    target = labels[:, 1:]

    mask = target != -100
    safe_target = target.masked_fill(~mask, 0)

    log_probs = torch.log_softmax(logits, dim=-1)
    token_logps = torch.gather(log_probs, -1, safe_target.unsqueeze(-1)).squeeze(-1)
    seq_logp = (token_logps * mask).sum(dim=-1)

    return seq_logp


def dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta: float):
    chosen_reward = policy_chosen - ref_chosen
    rejected_reward = policy_rejected - ref_rejected
    diff = beta * (chosen_reward - rejected_reward)
    return -F.logsigmoid(diff).mean()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--sft-adapter-path", type=str, required=True)
    parser.add_argument("--train-file", type=str, required=True)
    parser.add_argument("--eval-file", type=str, default="")
    parser.add_argument("--output-dir", type=str, required=True)

    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--save-steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def evaluate(model, tokenizer, dataset, device: str, beta: float):
    if dataset is None or len(dataset) == 0:
        return None

    model.eval()
    losses = []

    with torch.no_grad():
        for sample in dataset.rows:
            system_text = sample["system"]
            user_text = sample["user"]
            chosen = sample["chosen"]
            rejected = sample["rejected"]

            prompt_text = build_prompt_text(tokenizer, system_text, user_text)
            chosen_text = build_full_text(tokenizer, system_text, user_text, chosen)
            rejected_text = build_full_text(tokenizer, system_text, user_text, rejected)

            c_input_ids, c_attn, c_labels = encode_for_loss(tokenizer, prompt_text, chosen_text, device)
            r_input_ids, r_attn, r_labels = encode_for_loss(tokenizer, prompt_text, rejected_text, device)

            policy_chosen = sequence_logprob(model, c_input_ids, c_attn, c_labels)
            policy_rejected = sequence_logprob(model, r_input_ids, r_attn, r_labels)

            with model.disable_adapter():
                ref_chosen = sequence_logprob(model, c_input_ids, c_attn, c_labels)
                ref_rejected = sequence_logprob(model, r_input_ids, r_attn, r_labels)

            loss = dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta)
            losses.append(loss.item())

    model.train()
    return sum(losses) / len(losses)


def main():
    args = parse_args()
    set_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        local_files_only=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_dataset = DPOJsonlDataset(args.train_file)
    eval_dataset = DPOJsonlDataset(args.eval_file) if args.eval_file else None

    print(f"Loaded train dataset: {len(train_dataset)} samples")
    if eval_dataset is not None:
        print(f"Loaded eval dataset: {len(eval_dataset)} samples")

    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        trust_remote_code=True,
        local_files_only=True,
    )

    model = PeftModel.from_pretrained(
        base_model,
        args.sft_adapter_path,
        is_trainable=True,
    )

    model.to(device)
    model.train()
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    print(
        f"trainable params: {trainable_params:,d} || "
        f"all params: {all_params:,d} || "
        f"trainable%: {100 * trainable_params / all_params:.4f}"
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    step = 0
    running_losses = []

    while step < args.max_steps:
        for sample in train_dataset.rows:
            if step >= args.max_steps:
                break

            system_text = sample["system"]
            user_text = sample["user"]
            chosen = sample["chosen"]
            rejected = sample["rejected"]

            prompt_text = build_prompt_text(tokenizer, system_text, user_text)
            chosen_text = build_full_text(tokenizer, system_text, user_text, chosen)
            rejected_text = build_full_text(tokenizer, system_text, user_text, rejected)

            c_input_ids, c_attn, c_labels = encode_for_loss(tokenizer, prompt_text, chosen_text, device)
            r_input_ids, r_attn, r_labels = encode_for_loss(tokenizer, prompt_text, rejected_text, device)

            optimizer.zero_grad()

            policy_chosen = sequence_logprob(model, c_input_ids, c_attn, c_labels)
            policy_rejected = sequence_logprob(model, r_input_ids, r_attn, r_labels)

            with torch.no_grad():
                with model.disable_adapter():
                    ref_chosen = sequence_logprob(model, c_input_ids, c_attn, c_labels)
                    ref_rejected = sequence_logprob(model, r_input_ids, r_attn, r_labels)

            loss = dpo_loss(
                policy_chosen=policy_chosen,
                policy_rejected=policy_rejected,
                ref_chosen=ref_chosen,
                ref_rejected=ref_rejected,
                beta=args.beta,
            )

            loss.backward()
            optimizer.step()

            step += 1
            running_losses.append(loss.item())

            print(
                json.dumps(
                    {
                        "step": step,
                        "loss": round(loss.item(), 6),
                        "avg_loss": round(sum(running_losses) / len(running_losses), 6),
                    },
                    ensure_ascii=False,
                )
            )

            if step % args.save_steps == 0 or step == args.max_steps:
                ckpt_dir = output_dir / f"checkpoint-{step}"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(ckpt_dir)
                tokenizer.save_pretrained(ckpt_dir)

    final_eval = evaluate(model, tokenizer, eval_dataset, device, args.beta) if eval_dataset else None
    if final_eval is not None:
        print(json.dumps({"final_eval_loss": round(final_eval, 6)}, ensure_ascii=False))

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    print(f"DPO smoke training finished. Output saved to: {output_dir}")


if __name__ == "__main__":
    main()