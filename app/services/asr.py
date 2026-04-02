from functools import lru_cache

import whisper

from app.core.config import settings


@lru_cache
def get_asr_model():
    download_root = f"{settings.app_workdir}/models/whisper"
    return whisper.load_model(
        settings.asr_model_size,
        device=settings.asr_device,
        download_root=download_root,
    )


def transcribe_audio(audio_path: str) -> dict:
    model = get_asr_model()

    language = settings.asr_language.strip() or None

    result = model.transcribe(
        audio_path,
        language=language,
        fp16=settings.asr_device.startswith("cuda"),
        verbose=False,
        task="transcribe",
    )

    segments = []
    for idx, seg in enumerate(result.get("segments", []), start=1):
        text = (seg.get("text") or "").strip()
        if not text:
            continue

        segments.append(
            {
                "seq_no": idx,
                "start_sec": float(seg.get("start", 0.0)),
                "end_sec": float(seg.get("end", 0.0)),
                "text": text,
            }
        )

    return {
        "language": result.get("language"),
        "segments": segments,
    }