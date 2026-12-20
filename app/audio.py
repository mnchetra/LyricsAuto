"""Audio and video inspection and WAV extraction using FFmpeg."""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

AUDIO_EXTENSIONS = {
    ".mp3",
    ".wav",
    ".flac",
    ".ogg",
    ".opus",
    ".m4a",
    ".aac",
    ".wma",
    ".aiff",
    ".alac",
}

VIDEO_EXTENSIONS = {
    ".mp4",
    ".mkv",
    ".webm",
    ".mov",
    ".avi",
    ".m4v",
    ".flv",
    ".wmv",
    ".mpeg",
    ".mpg",
    ".ts",
}

SUPPORTED_EXTENSIONS = AUDIO_EXTENSIONS | VIDEO_EXTENSIONS

_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_VIDEO_STREAM_RE = re.compile(r"Stream\s+#\d+:\d+.*:\s*Video:")


@dataclass
class MediaInfo:
    """Basic metadata probed from an uploaded media file."""

    duration: float
    has_video: bool
    media_type: str  # "audio" or "video"


def get_ffmpeg_executable() -> str:
    """Return a working ffmpeg binary path from PATH or imageio-ffmpeg."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "FFmpeg executable not found. Install ffmpeg or imageio-ffmpeg."
        ) from exc


def infer_media_type(filename: str) -> str:
    """Infer 'video' or 'audio' from file extension."""
    ext = Path(filename).suffix.lower()
    if ext in VIDEO_EXTENSIONS:
        return "video"
    return "audio"


def probe_media(media_path: Path) -> MediaInfo:
    """Inspect duration and stream type via ``ffmpeg -i`` stderr output."""
    ffmpeg_exe = get_ffmpeg_executable()
    proc = subprocess.run(
        [ffmpeg_exe, "-hide_banner", "-i", str(media_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    stderr = proc.stderr or ""
    duration = 0.0
    match = _DURATION_RE.search(stderr)
    if match:
        hours, minutes, secs = match.groups()
        duration = int(hours) * 3600 + int(minutes) * 60 + float(secs)

    ext_type = infer_media_type(media_path.name)
    has_video = bool(_VIDEO_STREAM_RE.search(stderr)) and ext_type == "video"
    media_type = "video" if (ext_type == "video" or has_video) else "audio"
    return MediaInfo(duration=duration, has_video=has_video, media_type=media_type)


def extract_wav_16k(
    media_path: Path,
    output_wav: Path,
    vocal_focus: bool = False,
) -> Path:
    """Extract a mono 16 kHz PCM WAV file from any audio or video input."""
    ffmpeg_exe = get_ffmpeg_executable()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(media_path),
        "-vn",
    ]
    if vocal_focus:
        # Gentle vocal frequency bandpass + dynamic normalization to lift vocals over loud backing tracks
        cmd.extend(["-af", "highpass=f=85,lowpass=f=7800,dynaudnorm=f=150:g=15"])

    cmd.extend(["-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", str(output_wav)])

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0 or not output_wav.exists():
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"FFmpeg failed to extract audio: {detail or 'unknown error'}")
    return output_wav


def extract_wav_stereo_44k(media_path: Path, output_wav: Path) -> Path:
    """Extract a stereo 44.1 kHz PCM WAV file for neural vocal separation."""
    ffmpeg_exe = get_ffmpeg_executable()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(media_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "44100",
        "-ac",
        "2",
        str(output_wav),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0 or not output_wav.exists():
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"FFmpeg failed to extract stereo audio: {detail or 'unknown error'}")
    return output_wav
