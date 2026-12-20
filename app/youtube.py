"""YouTube URL validation and audio download helper using yt-dlp."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

from app.audio import get_ffmpeg_executable
from app.lrc import sanitize_filename

_ALLOWED_YT_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
    "youtube-nocookie.com",
    "www.youtube-nocookie.com",
}


@dataclass
class YouTubeDownloadResult:
    """Metadata and local file path for a downloaded YouTube track."""

    media_path: Path
    display_filename: str
    title: str
    artist: str
    album: str


def is_valid_youtube_url(url: str) -> bool:
    """Validate that the URL is an HTTP(S) link pointing to YouTube."""
    raw = url.strip()
    if not raw:
        return False
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    return host in _ALLOWED_YT_HOSTS


def fetch_youtube_metadata(url: str) -> dict[str, str]:
    """Fetch title/artist/album metadata from a YouTube link without downloading audio."""
    clean_url = url.strip()
    if not is_valid_youtube_url(clean_url):
        raise ValueError("Please enter a valid YouTube URL.")
    import yt_dlp

    ydl_opts = {
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(clean_url, download=False) or {}
    return {
        "title": (info.get("track") or info.get("title") or "").strip(),
        "artist": (info.get("artist") or info.get("creator") or info.get("uploader") or info.get("channel") or "").strip(),
        "album": (info.get("album") or "").strip(),
    }


def download_youtube_audio(
    url: str,
    output_dir: Path,
    on_progress: Callable[[int, str], None] | None = None,
) -> YouTubeDownloadResult:
    """Download the best playable audio stream from a YouTube URL via yt-dlp."""
    clean_url = url.strip()
    if not is_valid_youtube_url(clean_url):
        raise ValueError("Please enter a valid YouTube URL (youtube.com, music.youtube.com, or youtu.be).")

    try:
        import yt_dlp
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("yt-dlp is not installed. Run pip install yt-dlp.") from exc

    if on_progress:
        on_progress(5, "Fetching song info from YouTube...")

    def _progress_hook(data: dict) -> None:
        if not on_progress:
            return
        status = data.get("status")
        if status == "downloading":
            total = data.get("total_bytes") or data.get("total_bytes_estimate") or 0
            downloaded = data.get("downloaded_bytes") or 0
            if total > 0:
                ratio = min(1.0, downloaded / total)
                pct = 5 + int(ratio * 8)
                on_progress(pct, f"Downloading audio from YouTube... ({int(ratio * 100)}%)")
            else:
                on_progress(9, "Downloading audio from YouTube...")
        elif status == "finished":
            on_progress(13, "YouTube download finished. Preparing audio...")

    ffmpeg_exe = get_ffmpeg_executable()
    outtmpl = str(output_dir / "yt_source.%(ext)s")
    ydl_opts = {
        "format": "bestaudio[ext=m4a]/bestaudio[ext=webm]/bestaudio/best",
        "outtmpl": outtmpl,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "ffmpeg_location": ffmpeg_exe,
        "progress_hooks": [_progress_hook],
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(clean_url, download=True)
            if not info:
                raise RuntimeError("Could not extract media info from YouTube URL.")
            prepared = Path(ydl.prepare_filename(info))
    except Exception as exc:
        raise RuntimeError(f"YouTube download failed: {exc}") from exc

    media_path = prepared if prepared.exists() else None
    if media_path is None:
        candidates = sorted(output_dir.glob("yt_source.*"))
        if candidates:
            media_path = candidates[0]

    if media_path is None or not media_path.exists():
        raise RuntimeError("YouTube download completed, but the audio file could not be located.")

    raw_title = (info.get("track") or info.get("title") or "youtube_track").strip()
    raw_artist = (
        info.get("artist")
        or info.get("creator")
        or info.get("uploader")
        or info.get("channel")
        or ""
    ).strip()
    raw_album = (info.get("album") or "").strip()

    ext = media_path.suffix or ".m4a"
    safe_base = sanitize_filename(raw_title, fallback="youtube_track")
    display_filename = f"{safe_base}{ext}"

    return YouTubeDownloadResult(
        media_path=media_path,
        display_filename=display_filename,
        title=raw_title,
        artist=raw_artist,
        album=raw_album,
    )
