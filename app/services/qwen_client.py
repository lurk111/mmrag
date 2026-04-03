import httpx

from app.core.config import settings


def generate_with_qwen(system_prompt: str, user_prompt: str) -> dict:
    payload = {
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "max_new_tokens": settings.qwen_max_new_tokens,
        "temperature": settings.qwen_temperature,
        "top_p": settings.qwen_top_p,
    }

    with httpx.Client(timeout=300.0) as client:
        resp = client.post(settings.qwen_infer_url, json=payload)
        resp.raise_for_status()
        return resp.json()