"""LRCLIB lyrics search and track title cleanup utilities."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import httpx

_EXT_RE = re.compile(r"\.(?:mp3|wav|flac|ogg|opus|m4a|aac|wma|mp4|mkv|webm|mov|avi)$", re.IGNORECASE)
_BRACKETED_RE = re.compile(r"\s*[\(\[][^\)\]]*[\)\]]")
_NOISE_WORDS_RE = re.compile(
    r"\b(?:official\s+(?:music\s+)?video|official\s+audio|lyrics?|hd|4k|nightcore|audio|premiere)\b",
    re.IGNORECASE,
)


def clean_track_query(raw: str) -> str:
    """Strip file extensions, parenthetical remix/video tags, and punctuation separators."""
    text = raw.strip()
    text = _EXT_RE.sub("", text)
    text = _BRACKETED_RE.sub(" ", text)
    text = _NOISE_WORDS_RE.sub(" ", text)
    text = re.sub(r"[-_|/\\]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text and raw.strip():
        return Path(raw.strip()).stem
    return text


def search_lyrics_lrclib(query: str, limit: int = 8) -> list[dict[str, Any]]:
    """Search LRCLIB's public API for matching track lyrics."""
    cleaned = clean_track_query(query) or query.strip()
    if not cleaned:
        return []

    with httpx.Client(timeout=12.0) as client:
        resp = client.get(
            "https://lrclib.net/api/search",
            params={"q": cleaned},
            headers={"User-Agent": "LyricsAuto/0.1"},
        )
        resp.raise_for_status()
        items = resp.json()

    results: list[dict[str, Any]] = []
    for item in items[:limit]:
        plain = (item.get("plainLyrics") or "").strip()
        synced = (item.get("syncedLyrics") or "").strip()
        if not plain and not synced:
            continue
        results.append(
            {
                "id": item.get("id"),
                "title": item.get("trackName") or item.get("name") or "",
                "artist": item.get("artistName") or "",
                "album": item.get("albumName") or "",
                "duration": item.get("duration"),
                "plain_lyrics": plain,
                "synced_lyrics": synced,
            }
        )
    return results
