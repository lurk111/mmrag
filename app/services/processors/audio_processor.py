from pathlib import Path

from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.asset import Asset
from app.models.asset_segment import AssetSegment
from app.models.chunk import Chunk
from app.services.asr import transcribe_audio
from app.services.media import extract_audio_for_asr
from app.services.storage import download_object_to_path
from app.services.text_chunks import chunk_text


def process_audio(asset: Asset, db: Session) -> dict:
    workdir = Path(settings.app_workdir) / asset.id / "audio"
    workdir.mkdir(parents=True, exist_ok=True)

    suffix = Path(asset.original_filename).suffix or ".bin"
    local_input = workdir / f"source{suffix}"
    local_wav = workdir / "asr.wav"

    download_object_to_path(asset.object_key, str(local_input))
    extract_audio_for_asr(str(local_input), str(local_wav))

    asr_result = transcribe_audio(str(local_wav))
    segments = asr_result.get("segments", [])

    segment_count = 0
    chunk_count = 0

    for seg in segments:
        seg_row = AssetSegment(
            asset_id=asset.id,
            segment_kind="audio_asr",
            seq_no=seg["seq_no"],
            start_sec=seg["start_sec"],
            end_sec=seg["end_sec"],
            bucket_name=None,
            object_key=None,
            transcript_text=seg["text"],
            ocr_text=None,
        )
        db.add(seg_row)
        db.flush()

        for seq_no, piece in enumerate(chunk_text(seg["text"]), start=1):
            row = Chunk(
                asset_id=asset.id,
                source_kind="audio_segment",
                source_ref_id=seg_row.id,
                seq_no=seq_no,
                page_no=None,
                start_sec=seg["start_sec"],
                end_sec=seg["end_sec"],
                text=piece,
                char_count=len(piece),
                bucket_name=None,
                object_key=None,
            )
            db.add(row)
            chunk_count += 1

        segment_count += 1

    db.commit()

    return {
        "segments_created": segment_count,
        "chunks_created": chunk_count,
        "language": asr_result.get("language"),
    }