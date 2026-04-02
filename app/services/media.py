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