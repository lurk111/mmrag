import json
from pathlib import Path

import httpx

from app.core.config import settings


RUNTIME_CONFIG_PATH = Path("configs/runtime.json")


def infer_default_model_key():
    url = settings.qwen_infer_url
    if ":6011/" in url:
        return "dpo"
    if ":6010/" in url:
        return "sft"
    return "baseline"


def default_runtime_config():
    return {
        "active_model_key": infer_default_model_key(),
        "models": {
            "baseline": {
                "label": "Qwen Baseline",
                "url": "http://127.0.0.1:6009/generate",
                "health_url": "http://127.0.0.1:6009/health",
                "description": "原始基座模型，适合作为对照基线。",
                "strengths": [
                    "原始通用能力",
                    "无监督微调偏置",
                    "适合做 baseline 对比"
                ],
                "recommendation": "用于对照实验，不建议作为正式企业默认模型。"
            },
            "sft": {
                "label": "Qwen SFT",
                "url": "http://127.0.0.1:6010/generate",
                "health_url": "http://127.0.0.1:6010/health",
                "description": "经过 LoRA + SFT 微调后的模型。",
                "strengths": [
                    "更适合知识库问答",
                    "回答格式更稳定",
                    "引用风格更统一"
                ],
                "recommendation": "适合作为知识库问答主模型。"
            },
            "dpo": {
                "label": "Qwen DPO",
                "url": "http://127.0.0.1:6011/generate",
                "health_url": "http://127.0.0.1:6011/health",
                "description": "在 SFT 基础上进一步做了偏好对齐。",
                "strengths": [
                    "更 grounded",
                    "拒答更稳",
                    "更少幻觉",
                    "更适合企业问答"
                ],
                "recommendation": "推荐作为企业环境默认问答模型。"
            },
        },
    }


def ensure_runtime_config():
    cfg = default_runtime_config()

    if not RUNTIME_CONFIG_PATH.exists():
        RUNTIME_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        RUNTIME_CONFIG_PATH.write_text(
            json.dumps(cfg, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return cfg

    current = json.loads(RUNTIME_CONFIG_PATH.read_text(encoding="utf-8"))

    if "models" not in current:
        current["models"] = cfg["models"]

    for key, value in cfg["models"].items():
        if key not in current["models"]:
            current["models"][key] = value
        else:
            # 自动补字段
            for sub_k, sub_v in value.items():
                if sub_k not in current["models"][key]:
                    current["models"][key][sub_k] = sub_v

    if "active_model_key" not in current:
        current["active_model_key"] = cfg["active_model_key"]

    RUNTIME_CONFIG_PATH.write_text(
        json.dumps(current, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return current


def load_runtime_config():
    return ensure_runtime_config()


def save_runtime_config(cfg: dict):
    RUNTIME_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    RUNTIME_CONFIG_PATH.write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def get_active_model():
    cfg = load_runtime_config()
    key = cfg.get("active_model_key", "baseline")
    model = cfg["models"].get(key) or next(iter(cfg["models"].values()))
    return {
        "key": key,
        **model,
    }


def set_active_model(model_key: str):
    cfg = load_runtime_config()
    if model_key not in cfg["models"]:
        raise ValueError(f"unknown model key: {model_key}")

    cfg["active_model_key"] = model_key
    save_runtime_config(cfg)


def get_model_cards():
    cfg = load_runtime_config()
    active_key = cfg.get("active_model_key", "baseline")

    cards = []
    with httpx.Client(timeout=3.0) as client:
        for key, model in cfg["models"].items():
            ok = False
            detail = ""
            try:
                resp = client.get(model["health_url"])
                if resp.status_code == 200:
                    data = resp.json()
                    ok = bool(data.get("ok", False))
                    detail = data.get("device", "")
                else:
                    detail = f"HTTP {resp.status_code}"
            except Exception as e:
                detail = str(e)

            cards.append(
                {
                    "key": key,
                    "label": model["label"],
                    "url": model["url"],
                    "health_url": model["health_url"],
                    "description": model.get("description", ""),
                    "strengths": model.get("strengths", []),
                    "recommendation": model.get("recommendation", ""),
                    "active": key == active_key,
                    "ok": ok,
                    "detail": detail,
                }
            )

    return cards