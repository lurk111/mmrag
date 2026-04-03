import os
from functools import lru_cache

import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel


QWEN_MODEL_PATH = os.getenv(
    "QWEN_MODEL_PATH",
    "/root/autodl-tmp/mmrag/models/Qwen__Qwen2.5-VL-3B-Instruct",
)

QWEN_ADAPTER_PATH = os.getenv(
    "QWEN_ADAPTER_PATH",
    "/root/autodl-tmp/mmrag/project/outputs/sft/qwen2.5-vl-3b-lora-sft-v1",
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32


class GenerateRequest(BaseModel):
    system_prompt: str
    user_prompt: str
    max_new_tokens: int = Field(default=256, ge=1, le=1024)
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.1, le=1.0)


class GenerateResponse(BaseModel):
    answer: str
    model_path: str
    adapter_path: str
    device: str


@lru_cache
def get_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(
        QWEN_MODEL_PATH,
        trust_remote_code=True,
        local_files_only=True,
    )
    return tokenizer


@lru_cache
def get_model():
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_MODEL_PATH,
        torch_dtype=DTYPE,
        trust_remote_code=True,
        local_files_only=True,
    )

    model = PeftModel.from_pretrained(
        base_model,
        QWEN_ADAPTER_PATH,
        is_trainable=False,
    )

    model.to(DEVICE)
    model.eval()
    return model


app = FastAPI(title="Qwen LoRA Inference Service", version="0.1.0")


@app.get("/health")
def health():
    return {
        "ok": True,
        "model_path": QWEN_MODEL_PATH,
        "adapter_path": QWEN_ADAPTER_PATH,
        "device": DEVICE,
    }


@app.post("/generate", response_model=GenerateResponse)
def generate(payload: GenerateRequest):
    tokenizer = get_tokenizer()
    model = get_model()

    messages = [
        {"role": "system", "content": payload.system_prompt},
        {"role": "user", "content": payload.user_prompt},
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(text, return_tensors="pt")
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    input_len = inputs["input_ids"].shape[1]
    do_sample = payload.temperature > 0.15

    gen_kwargs = {
        "max_new_tokens": payload.max_new_tokens,
        "pad_token_id": tokenizer.eos_token_id,
        "do_sample": do_sample,
    }

    if do_sample:
        gen_kwargs["temperature"] = payload.temperature
        gen_kwargs["top_p"] = payload.top_p

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            **gen_kwargs,
        )

    new_tokens = output_ids[0][input_len:]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    return GenerateResponse(
        answer=answer,
        model_path=QWEN_MODEL_PATH,
        adapter_path=QWEN_ADAPTER_PATH,
        device=DEVICE,
    )