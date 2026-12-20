"""Integration tests for FastAPI endpoints and audio extraction."""

from __future__ import annotations

import math
import struct
import subprocess
import time
import wave
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.audio import extract_wav_16k, get_ffmpeg_executable, probe_media
from app.main import app
from app.models import LyricLine, WordTiming
from app.transcriber import TranscriptionOutput, load_wav_float32, transcribe_wav

client = TestClient(app)


def _create_sine_wav(path: Path, duration_sec: float = 2.0, sample_rate: int = 22050) -> None:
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


def test_health_endpoint() -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "base" in data["models"]
    assert "cached_models" in data
    assert data["model_sizes_mb"]["medium"] > 1000
    assert ".mp3" in data["supported_extensions"]
    assert ".mp4" in data["supported_extensions"]


def test_ffmpeg_probe_and_extract(tmp_path: Path) -> None:
    src = tmp_path / "tone.wav"
    out = tmp_path / "out_16k.wav"
    _create_sine_wav(src, duration_sec=1.5)

    info = probe_media(src)
    assert info.media_type == "audio"
    assert 1.3 <= info.duration <= 1.7

    extracted = extract_wav_16k(src, out, vocal_focus=True)
    assert extracted.exists()
    with wave.open(str(extracted), "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1


def test_ffmpeg_video_probe_and_extract(tmp_path: Path) -> None:
    src_wav = tmp_path / "tone.wav"
    src_mp4 = tmp_path / "sample.mp4"
    out_wav = tmp_path / "video_audio.wav"
    _create_sine_wav(src_wav, duration_sec=1.2)

    ffmpeg_exe = get_ffmpeg_executable()
    proc = subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x120:d=1.2",
            "-i",
            str(src_wav),
            "-shortest",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            str(src_mp4),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    info = probe_media(src_mp4)
    assert info.media_type == "video"
    assert info.has_video is True
    assert 1.0 <= info.duration <= 1.5

    extracted = extract_wav_16k(src_mp4, out_wav)
    assert extracted.exists()
    with wave.open(str(extracted), "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1


def test_lrc_preview_and_download_endpoints() -> None:
    payload = {
        "lines": [
            {
                "id": "line-1",
                "start": 1.25,
                "end": 3.5,
                "text": "Dancing in the moonlight",
                "words": [
                    {"text": "Dancing", "start": 1.25, "end": 1.8},
                    {"text": "in", "start": 1.85, "end": 2.0},
                    {"text": "the", "start": 2.05, "end": 2.2},
                    {"text": "moonlight", "start": 2.25, "end": 3.5},
                ],
            }
        ],
        "metadata": {
            "title": "Moonlight",
            "artist": "Band",
            "album": "Night",
            "author": "LyricsAuto",
        },
        "lrc_format": "enhanced",
        "filename": "moonlight",
    }

    preview_resp = client.post("/api/lrc/preview", json=payload)
    assert preview_resp.status_code == 200
    assert "[ti:Moonlight]" in preview_resp.text
    assert "[00:01.25] <00:01.25> Dancing" in preview_resp.text

    dl_resp = client.post("/api/lrc/download", json=payload)
    assert dl_resp.status_code == 200
    assert 'filename="Moonlight.lrc"' in dl_resp.headers["content-disposition"]
    assert "[00:01.25] <00:01.25> Dancing" in dl_resp.text


def test_job_upload_and_alignment_flow(tmp_path: Path) -> None:
    wav_file = tmp_path / "sample_song.wav"
    _create_sine_wav(wav_file, duration_sec=2.0)

    mock_output = TranscriptionOutput(
        words=[
            WordTiming(text="Hello", start=0.2, end=0.6),
            WordTiming(text="world", start=0.8, end=1.3),
        ],
        lines=[
            LyricLine(
                id="line-1",
                start=0.2,
                end=1.3,
                text="Hello world",
                words=[
                    WordTiming(text="Hello", start=0.2, end=0.6),
                    WordTiming(text="world", start=0.8, end=1.3),
                ],
            )
        ],
        detected_language="en",
        device_used="cpu (int8)",
    )

    with patch("app.jobs.transcribe_wav", return_value=mock_output):
        with wav_file.open("rb") as fh:
            create_resp = client.post(
                "/api/jobs",
                files={"file": ("sample_song.wav", fh, "audio/wav")},
                data={
                    "mode": "align",
                    "model_size": "base",
                    "language": "en",
                    "lyrics_text": "Hello bright world",
                    "isolate_vocals": "false",
                    "title": "Sample Song",
                },
            )
        assert create_resp.status_code == 200
        job_id = create_resp.json()["job_id"]

        final_state = None
        for _ in range(30):
            poll_resp = client.get(f"/api/jobs/{job_id}")
            assert poll_resp.status_code == 200
            final_state = poll_resp.json()
            if final_state["status"] in ("completed", "failed"):
                break
            time.sleep(0.1)

        assert final_state is not None
        assert final_state["status"] == "completed", final_state.get("error")
        result = final_state["result"]
        assert result["granularity"] == "line"
        assert result["lines"][0]["text"] == "Hello bright world"
        assert result["lines"][0]["words"] == []
        assert "[00:00.20] Hello bright world" in result["lrc_standard"]

        media_resp = client.get(result["media_url"])
        assert media_resp.status_code == 200


def test_transcribe_wav_passes_float32_ndarray_bypassing_pyav(tmp_path: Path) -> None:
    import numpy as np

    src = tmp_path / "tone.wav"
    wav_16k = tmp_path / "tone_16k.wav"
    _create_sine_wav(src, duration_sec=0.5)
    extract_wav_16k(src, wav_16k)

    samples = load_wav_float32(wav_16k)
    assert samples.dtype == np.float32
    assert samples.ndim == 1
    assert len(samples) > 0

    captured_inputs: list[object] = []

    class FakeModel:
        def transcribe(self, audio, **kwargs):  # type: ignore[no-untyped-def]
            captured_inputs.append(audio)
            return [], type("Info", (), {"language": "en"})()

    with patch("app.transcriber._get_model", return_value=(FakeModel(), "cpu (int8)")):
        out = transcribe_wav(wav_16k, duration=0.5)

    assert len(captured_inputs) == 1
    assert isinstance(captured_inputs[0], np.ndarray)
    assert out.detected_language == "en"


def test_concurrent_multi_tab_jobs(tmp_path: Path) -> None:
    wav_a = tmp_path / "song_a.wav"
    wav_b = tmp_path / "song_b.wav"
    _create_sine_wav(wav_a, duration_sec=1.5)
    _create_sine_wav(wav_b, duration_sec=1.5)

    def fake_transcribe(wav_path: Path, **kwargs):  # type: ignore[no-untyped-def]
        time.sleep(0.15)
        return TranscriptionOutput(
            words=[WordTiming(text="Line", start=0.3, end=0.8)],
            lines=[LyricLine(id="line-1", start=0.3, end=0.8, text="Line")],
            detected_language="en",
            device_used="cpu (int8)",
        )

    with patch("app.jobs.transcribe_wav", side_effect=fake_transcribe):
        with wav_a.open("rb") as fa, wav_b.open("rb") as fb:
            resp_a = client.post(
                "/api/jobs",
                files={"file": ("song_a.wav", fa, "audio/wav")},
                data={"mode": "align", "lyrics_text": "First song line", "isolate_vocals": "false"},
            )
            resp_b = client.post(
                "/api/jobs",
                files={"file": ("song_b.wav", fb, "audio/wav")},
                data={"mode": "align", "lyrics_text": "Second song line", "isolate_vocals": "false"},
            )

        assert resp_a.status_code == 200
        assert resp_b.status_code == 200
        id_a = resp_a.json()["job_id"]
        id_b = resp_b.json()["job_id"]
        assert id_a != id_b

        results = {}
        for _ in range(40):
            for jid in (id_a, id_b):
                if jid not in results:
                    st = client.get(f"/api/jobs/{jid}").json()
                    if st["status"] in ("completed", "failed"):
                        results[jid] = st
            if len(results) == 2:
                break
            time.sleep(0.1)

        assert results[id_a]["status"] == "completed"
        assert results[id_b]["status"] == "completed"
        assert results[id_a]["result"]["lines"][0]["text"] == "First song line"
        assert results[id_b]["result"]["lines"][0]["text"] == "Second song line"


def test_lyrics_search_endpoint_cleans_remix_title() -> None:
    from app.lyrics_search import clean_track_query

    assert (
        clean_track_query("POWERS - Beat Of My Drum (The White Panda Remix) [Premiere].opus")
        == "POWERS Beat Of My Drum"
    )

    mock_matches = [
        {
            "id": 1,
            "title": "Beat of My Drum",
            "artist": "POWERS",
            "album": "",
            "duration": 195,
            "plain_lyrics": "All day, I was out\nFalling, thinking 'bout you",
        }
    ]
    with patch("app.main.search_lyrics_lrclib", return_value=mock_matches) as mocked:
        resp = client.get(
            "/api/lyrics/search",
            params={"q": "POWERS - Beat Of My Drum (The White Panda Remix) [Premiere]"},
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["query"] == "POWERS Beat Of My Drum"
    assert data["results"][0]["title"] == "Beat of My Drum"
    mocked.assert_called_once_with("POWERS Beat Of My Drum")
