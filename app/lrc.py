"""LRC formatting and helper utilities."""

from __future__ import annotations

import re

from app.models import LrcFormat, LyricLine, TrackMetadata


def format_lrc_timestamp(seconds: float) -> str:
    """Format seconds as LRC timestamp ``mm:ss.xx`` (centiseconds)."""
    total_cs = max(0, round(seconds * 100))
    minutes, rem_cs = divmod(total_cs, 6000)
    secs, cs = divmod(rem_cs, 100)
    return f"{minutes:02d}:{secs:02d}.{cs:02d}"


def format_duration_tag(seconds: float) -> str:
    """Format duration seconds as ``mm:ss`` for the ``[length:]`` tag."""
    total_secs = max(0, round(seconds))
    minutes, secs = divmod(total_secs, 60)
    return f"{minutes:02d}:{secs:02d}"


def _build_header_tags(metadata: TrackMetadata) -> list[str]:
    tags: list[str] = []
    if metadata.title.strip():
        tags.append(f"[ti:{metadata.title.strip()}]")
    if metadata.artist.strip():
        tags.append(f"[ar:{metadata.artist.strip()}]")
    if metadata.album.strip():
        tags.append(f"[al:{metadata.album.strip()}]")
    if metadata.author.strip():
        tags.append(f"[by:{metadata.author.strip()}]")
    if metadata.duration and metadata.duration > 0:
        tags.append(f"[length:{format_duration_tag(metadata.duration)}]")
    if metadata.offset_ms != 0:
        sign = "+" if metadata.offset_ms > 0 else ""
        tags.append(f"[offset:{sign}{metadata.offset_ms}]")
    return tags


def generate_lrc(
    lines: list[LyricLine],
    metadata: TrackMetadata | None = None,
    lrc_format: LrcFormat = LrcFormat.STANDARD,
) -> str:
    """Render lyric lines and metadata as standard or enhanced LRC text."""
    meta = metadata or TrackMetadata()
    output: list[str] = _build_header_tags(meta)
    if output and lines:
        output.append("")

    sorted_lines = sorted(lines, key=lambda item: item.start)
    for line in sorted_lines:
        text = line.text.strip()
        if not text:
            continue

        line_ts = format_lrc_timestamp(line.start)
        if lrc_format == LrcFormat.ENHANCED and line.words:
            word_parts = [
                f"<{format_lrc_timestamp(word.start)}> {word.text.strip()}"
                for word in line.words
                if word.text.strip()
            ]
            if word_parts:
                output.append(f"[{line_ts}] {' '.join(word_parts)}")
                continue

        output.append(f"[{line_ts}] {text}")

    return "\n".join(output) + ("\n" if output else "")


def sanitize_filename(name: str, fallback: str = "lyrics") -> str:
    """Create a filesystem-safe base filename without extension."""
    cleaned = re.sub(r"[\\/:*?\"<>|\r\n]+", "_", name).strip(" .")
    if not cleaned:
        return fallback
    return cleaned[:120]
