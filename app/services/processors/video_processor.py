from pathlib import Path

from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.asset import Asset
from app.models.asset_segment import AssetSegment
from app.models.chunk import Chunk
from app.services.asr import transcribe_audio
from app.services.media import extract_audio_for_asr, extract_video_frame, probe_duration
from app.services.ocr import ocr_image
from app.services.storage import download_object_to_path, upload_file
from app.services.text_chunks import chunk_text


def _merge_text(transcript_text: str | None, ocr_text: str | None) -> str:
    transcript_text = (transcript_text or "").strip()
    ocr_text = (ocr_text or "").strip()

    if transcript_text and ocr_text:
        if ocr_text in transcript_text:
            return transcript_text
        return f"{transcript_text}\n{ocr_text}"

    return transcript_text or ocr_text or ""


def process_video(asset: Asset, db: Session) -> dict:
    workdir = Path(settings.app_workdir) / asset.id / "video"
    workdir.mkdir(parents=True, exist_ok=True)

    suffix = Path(asset.original_filename).suffix or ".mp4"
    local_video = workdir / f"source{suffix}"
    local_audio = workdir / "audio.wav"

    download_object_to_path(asset.object_key, str(local_video))

    try:
        duration_sec = probe_duration(str(local_video))
    except Exception:
        duration_sec = 0.0

    asr_segments = []
    asr_language = None

    try:
        extract_audio_for_asr(str(local_video), str(local_audio))
        asr_result = transcribe_audio(str(local_audio))
        asr_segments = asr_result.get("segments", [])
        asr_language = asr_result.get("language")
    except Exception:
        asr_segments = []
        asr_language = None

    segment_count = 0
    chunk_count = 0

    if not asr_segments:
        # 没有音频或没有识别结果时，做一个 OCR fallback
        mid_sec = duration_sec / 2 if duration_sec > 0 else 0.0
        local_frame = workdir / "seg_0001.jpg"
        extract_video_frame(str(local_video), mid_sec, str(local_frame))

        object_key = f"processed/video_keyframes/{asset.id}/seg_0001.jpg"
        upload_file(str(local_frame), object_key, content_type="image/jpeg")

        ocr_text = ocr_image(str(local_frame))

        seg_row = AssetSegment(
            asset_id=asset.id,
            segment_kind="video_fallback",
            seq_no=1,
            start_sec=0.0,
            end_sec=duration_sec if duration_sec > 0 else None,
            bucket_name=settings.s3_bucket,
            object_key=object_key,
            transcript_text=None,
            ocr_text=ocr_text,
        )
        db.add(seg_row)
        db.flush()

        merged_text = _merge_text(None, ocr_text)
        if merged_text:
            for seq_no, piece in enumerate(chunk_text(merged_text), start=1):
                row = Chunk(
                    asset_id=asset.id,
                    source_kind="video_segment",
                    source_ref_id=seg_row.id,
                    seq_no=seq_no,
                    page_no=None,
                    start_sec=0.0,
                    end_sec=duration_sec if duration_sec > 0 else None,
                    text=piece,
                    char_count=len(piece),
                    bucket_name=settings.s3_bucket,
                    object_key=object_key,
                )
                db.add(row)
                chunk_count += 1

        segment_count = 1
        db.commit()

        return {
            "segments_created": segment_count,
            "chunks_created": chunk_count,
            "language": asr_language,
        }

    for seg in asr_segments:
        seq_no = seg["seq_no"]
        start_sec = seg["start_sec"]
        end_sec = seg["end_sec"]
        transcript_text = seg["text"]

        mid_sec = start_sec if end_sec <= start_sec else (start_sec + end_sec) / 2
        if duration_sec > 0:
            mid_sec = min(mid_sec, max(duration_sec - 0.05, 0.0))

        local_frame = workdir / f"seg_{seq_no:04d}.jpg"
        extract_video_frame(str(local_video), mid_sec, str(local_frame))

        object_key = f"processed/video_keyframes/{asset.id}/seg_{seq_no:04d}.jpg"
        upload_file(str(local_frame), object_key, content_type="image/jpeg")

        ocr_text = ocr_image(str(local_frame))

        seg_row = AssetSegment(
            asset_id=asset.id,
            segment_kind="video_segment",
            seq_no=seq_no,
            start_sec=start_sec,
            end_sec=end_sec,
            bucket_name=settings.s3_bucket,
            object_key=object_key,
            transcript_text=transcript_text,
            ocr_text=ocr_text,
        )
        db.add(seg_row)
        db.flush()

        merged_text = _merge_text(transcript_text, ocr_text)
        for piece_seq_no, piece in enumerate(chunk_text(merged_text), start=1):
            row = Chunk(
                asset_id=asset.id,
                source_kind="video_segment",
                source_ref_id=seg_row.id,
                seq_no=piece_seq_no,
                page_no=None,
                start_sec=start_sec,
                end_sec=end_sec,
                text=piece,
                char_count=len(piece),
                bucket_name=settings.s3_bucket,
                object_key=object_key,
            )
            db.add(row)
            chunk_count += 1

        segment_count += 1

    db.commit()

    return {
        "segments_created": segment_count,
        "chunks_created": chunk_count,
        "language": asr_language,
    }