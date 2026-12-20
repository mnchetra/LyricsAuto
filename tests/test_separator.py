"""Unit tests for the ONNX vocal separator pipeline."""

from __future__ import annotations

import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app.audio import extract_wav_stereo_44k
from app.separator import (
    _load_stereo_44k_wav,
    _resolve_model_path,
    _save_stereo_44k_wav,
    separate_vocals_wav,
)


def test_separate_vocals_preserves_exact_sample_count(tmp_path: Path) -> None:
    src_wav = tmp_path / "mix.wav"
    stereo_44k = tmp_path / "stereo_44k.wav"
    vocals_44k = tmp_path / "vocals_44k.wav"

    sr = 44100
    duration_samples = int(sr * 1.4)
    t = np.arange(duration_samples, dtype=np.float32) / sr
    signal = 0.25 * np.sin(2 * np.pi * 440.0 * t)
    stereo = np.stack([signal, signal], axis=0)
    _save_stereo_44k_wav(stereo, src_wav)

    extract_wav_stereo_44k(src_wav, stereo_44k)

    class _FakeTensorMeta:
        def __init__(self, name: str) -> None:
            self.name = name

    class _FakeSession:
        def get_inputs(self):
            return [_FakeTensorMeta("input")]

        def run(self, _outputs, feed_dict):
            # Identity pass-through in STFT domain
            return [feed_dict["input"]]

    with patch("app.separator._get_separator_session", return_value=_FakeSession()):
        out_path = separate_vocals_wav(stereo_44k, vocals_44k)

    assert out_path.exists()
    orig = _load_stereo_44k_wav(stereo_44k)
    sep = _load_stereo_44k_wav(out_path)
    assert sep.shape == orig.shape

    with wave.open(str(out_path), "rb") as wf:
        assert wf.getframerate() == 44100
        assert wf.getnchannels() == 2


def test_resolve_model_path_falls_back_across_sources() -> None:
    calls: list[tuple[str, bool]] = []

    def fake_download(repo_id: str, filename: str, local_files_only: bool = False) -> str:
        calls.append((repo_id, local_files_only))
        if local_files_only or repo_id == "Acapellas/Kim_Vocal_2.onnx":
            raise FileNotFoundError("not cached / 404")
        return "/tmp/Kim_Vocal_2.onnx"

    with patch("huggingface_hub.hf_hub_download", side_effect=fake_download):
        resolved = _resolve_model_path()

    assert resolved == "/tmp/Kim_Vocal_2.onnx"
    assert any(local for _, local in calls)
    assert ("Acapellas/Kim_Vocal_2.onnx", False) in calls
