import subprocess
from pathlib import Path


def run_cmd(cmd: list[str]) -> str:
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed: {' '.join(cmd)}\n"
            f"stderr:\n{result.stderr[-4000:]}"
        )
    return result.stdout.strip()


def probe_duration(input_path: str) -> float:
    out = run_cmd(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            input_path,
        ]
    )
    return float(out) if out else 0.0


def extract_audio_for_asr(input_path: str, output_wav: str) -> None:
    output = Path(output_wav)
    output.parent.mkdir(parents=True, exist_ok=True)

    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            input_path,
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "wav",
            str(output),
        ]
    )


def extract_video_frame(input_path: str, at_sec: float, output_image: str) -> None:
    output = Path(output_image)
    output.parent.mkdir(parents=True, exist_ok=True)

    safe_sec = max(float(at_sec), 0.0)

    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-ss",
            f"{safe_sec:.3f}",
            "-i",
            input_path,
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(output),
        ]
    )