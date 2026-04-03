import httpx

from app.core.config import settings
from app.services.runtime_config import get_active_model


def generate_with_qwen(system_prompt: str, user_prompt: str) -> dict:
    active_model = get_active_model()

    payload = {
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "max_new_tokens": settings.qwen_max_new_tokens,
        "temperature": settings.qwen_temperature,
        "top_p": settings.qwen_top_p,
    }

    with httpx.Client(timeout=300.0) as client:
        resp = client.post(active_model["url"], json=payload)
        resp.raise_for_status()
        data = resp.json()

    data["active_model_key"] = active_model["key"]
    data["active_model_label"] = active_model["label"]
    return data