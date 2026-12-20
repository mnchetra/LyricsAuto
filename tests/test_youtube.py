"""Unit and API tests for YouTube URL validation and job flow."""

from __future__ import annotations

import math
import struct
import time
import wave
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from app.models import LyricLine, WordTiming
from app.transcriber import TranscriptionOutput
from app.youtube import YouTubeDownloadResult, is_valid_youtube_url

client = TestClient(app)


def _create_sine_wav(path: Path, duration_sec: float = 1.5, sample_rate: int = 22050) -> None:
    total_samples = int(duration_sec * sample_rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(total_samples):
            val = int(12000 * math.sin(2 * math.pi * 440.0 * i / sample_rate))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))


def test_is_valid_youtube_url() -> None:
    assert is_valid_youtube_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    assert is_valid_youtube_url("https://youtu.be/dQw4w9WgXcQ")
    assert is_valid_youtube_url("https://music.youtube.com/watch?v=dQw4w9WgXcQ")
    assert not is_valid_youtube_url("https://example.com/song.mp3")
    assert not is_valid_youtube_url("ftp://youtube.com/watch?v=123")
    assert not is_valid_youtube_url("not a url")


def test_youtube_invalid_url_returns_400() -> None:
    resp = client.post(
        "/api/jobs",
        data={
            "youtube_url": "https://example.com/not-youtube",
            "mode": "transcribe",
            "model_size": "base",
        },
    )
    assert resp.status_code == 400
    assert "valid YouTube URL" in resp.json()["detail"]


def test_youtube_job_align_and_media_stream(tmp_path: Path) -> None:
    def fake_yt_download(url: str, output_dir: Path, on_progress=None) -> YouTubeDownloadResult:
        wav_path = output_dir / "yt_source.wav"
        _create_sine_wav(wav_path, duration_sec=2.0)
        return YouTubeDownloadResult(
            media_path=wav_path,
            display_filename="Circles.wav",
            title="Circles",
            artist="Post Malone",
            album="Hollywood's Bleeding",
        )

    mock_output = TranscriptionOutput(
        words=[
            WordTiming(text="Seasons", start=0.3, end=0.8),
            WordTiming(text="change", start=0.9, end=1.4),
        ],
        lines=[
            LyricLine(
                id="line-1",
                start=0.3,
                end=1.4,
                text="Seasons change",
                words=[
                    WordTiming(text="Seasons", start=0.3, end=0.8),
                    WordTiming(text="change", start=0.9, end=1.4),
                ],
            )
        ],
        detected_language="en",
        device_used="cpu (int8)",
    )

    with (
        patch("app.jobs.download_youtube_audio", side_effect=fake_yt_download),
        patch("app.jobs.transcribe_wav", return_value=mock_output),
    ):
        resp = client.post(
            "/api/jobs",
            data={
                "youtube_url": "https://www.youtube.com/watch?v=wXhTHyIgQ_U",
                "mode": "align",
                "model_size": "base",
                "language": "en",
                "lyrics_text": "Seasons change",
                "isolate_vocals": "false",
            },
        )
        assert resp.status_code == 200
        job_id = resp.json()["job_id"]

        final_state = None
        for _ in range(30):
            poll = client.get(f"/api/jobs/{job_id}")
            assert poll.status_code == 200
            final_state = poll.json()
            if final_state["status"] in ("completed", "failed"):
                break
            time.sleep(0.1)

        assert final_state is not None
        assert final_state["status"] == "completed", final_state.get("error")
        result = final_state["result"]
        assert result["metadata"]["title"] == "Circles"
        assert result["metadata"]["artist"] == "Post Malone"
        assert "[ti:Circles]" in result["lrc_standard"]
        assert "[ar:Post Malone]" in result["lrc_standard"]
        assert "[00:00.30] Seasons change" in result["lrc_standard"]

        media_resp = client.get(result["media_url"])
        assert media_resp.status_code == 200
