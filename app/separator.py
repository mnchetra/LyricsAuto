"""ONNX neural vocal separation using Kim_Vocal_2 (MDX-Net) and NumPy."""

from __future__ import annotations

import logging
import threading
import wave
from pathlib import Path
from typing import Callable

import numpy as np

logger = logging.getLogger(__name__)

_MODEL_SOURCES = [
    ("Acapellas/Kim_Vocal_2.onnx", "Kim_Vocal_2.onnx"),
    ("diarizeapp/uvr-kim-vocal-2", "Kim_Vocal_2.onnx"),
]

_N_FFT = 7680
_HOP_LENGTH = 1024
_DIM_F = 3072
_DIM_T = 256
_SAMPLE_RATE = 44100
_CHUNK_SAMPLES = _HOP_LENGTH * (_DIM_T - 1)  # 261,120 samples (~5.92s)
_TRIM = _N_FFT // 2  # 3,840 samples
_STEP = _CHUNK_SAMPLES - 2 * _TRIM  # 253,440 samples (~5.75s)

_WINDOW = np.hanning(_N_FFT + 1)[:-1].astype(np.float32)
_WINDOW_SQ = _WINDOW**2

_SESSION_LOCK = threading.Lock()
_SESSION: object | None = None


def _resolve_model_path() -> str:
    """Locate Kim_Vocal_2.onnx from local HF cache first, then download if needed."""
    from huggingface_hub import hf_hub_download

    for repo_id, filename in _MODEL_SOURCES:
        try:
            return hf_hub_download(repo_id=repo_id, filename=filename, local_files_only=True)
        except Exception:
            continue

    last_error: Exception | None = None
    for repo_id, filename in _MODEL_SOURCES:
        try:
            return hf_hub_download(repo_id=repo_id, filename=filename)
        except Exception as exc:
            last_error = exc
            logger.warning("Could not download %s/%s: %s", repo_id, filename, exc)

    raise RuntimeError(f"Could not obtain Kim_Vocal_2.onnx: {last_error}")


def _get_separator_session():
    """Load and cache the Kim_Vocal_2 ONNX inference session."""
    global _SESSION
    with _SESSION_LOCK:
        if _SESSION is not None:
            return _SESSION

        import onnxruntime as ort

        model_path = _resolve_model_path()
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        _SESSION = ort.InferenceSession(
            model_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        return _SESSION


def _stft_stereo(audio: np.ndarray) -> np.ndarray:
    """Compute centered periodic-Hann STFT for stereo audio shape (2, N)."""
    pad = _N_FFT // 2
    padded = np.pad(audio, ((0, 0), (pad, pad)), mode="reflect")
    n_frames = 1 + (padded.shape[1] - _N_FFT) // _HOP_LENGTH
    idx = np.arange(_N_FFT)[None, :] + np.arange(n_frames)[:, None] * _HOP_LENGTH
    frames = padded[:, idx] * _WINDOW[None, None, :]
    return np.fft.rfft(frames, axis=-1).transpose(0, 2, 1)


def _istft_stereo(spec: np.ndarray, length: int) -> np.ndarray:
    """Reconstruct stereo waveform from STFT tensor shape (2, n_bins, n_frames)."""
    frames_time = np.fft.irfft(spec.transpose(0, 2, 1), n=_N_FFT, axis=-1) * _WINDOW[None, None, :]
    n_frames = frames_time.shape[1]
    out_len = (n_frames - 1) * _HOP_LENGTH + _N_FFT
    out = np.zeros((2, out_len), dtype=np.float32)
    win_sq = np.zeros(out_len, dtype=np.float32)
    for t in range(n_frames):
        pos = t * _HOP_LENGTH
        out[:, pos : pos + _N_FFT] += frames_time[:, t, :]
        win_sq[pos : pos + _N_FFT] += _WINDOW_SQ
    mask = win_sq > 1e-8
    out[:, mask] /= win_sq[mask]
    pad = _N_FFT // 2
    return out[:, pad : pad + length]


def _load_stereo_44k_wav(wav_path: Path) -> np.ndarray:
    """Load a 44.1 kHz stereo 16-bit PCM WAV into float32 shape (2, N)."""
    with wave.open(str(wav_path), "rb") as wf:
        if wf.getnchannels() != 2 or wf.getsampwidth() != 2 or wf.getframerate() != _SAMPLE_RATE:
            raise ValueError(
                f"Expected 44.1kHz stereo 16-bit PCM WAV, got "
                f"{wf.getframerate()}Hz, {wf.getnchannels()}ch, {wf.getsampwidth() * 8}-bit"
            )
        pcm_bytes = wf.readframes(wf.getnframes())

    if not pcm_bytes:
        return np.zeros((2, 0), dtype=np.float32)
    interleaved = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    return interleaved.reshape(-1, 2).T


def _save_stereo_44k_wav(audio: np.ndarray, out_path: Path) -> None:
    """Write float32 stereo audio shape (2, N) as 44.1 kHz 16-bit PCM WAV."""
    clipped = np.clip(audio.T, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(_SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


def separate_vocals_wav(
    stereo_44k_wav: Path,
    vocals_44k_wav: Path,
    on_progress: Callable[[int, str], None] | None = None,
) -> Path:
    """Isolate the vocal stem from a 44.1 kHz stereo WAV while preserving exact length."""
    if on_progress:
        on_progress(15, "Loading AI vocal separator (Kim_Vocal_2)...")

    session = _get_separator_session()
    input_name = session.get_inputs()[0].name

    mix = _load_stereo_44k_wav(stereo_44k_wav)
    total_samples = mix.shape[1]
    if total_samples == 0:
        _save_stereo_44k_wav(mix, vocals_44k_wav)
        return vocals_44k_wav

    padded = np.pad(mix, ((0, 0), (_TRIM, _TRIM)), mode="constant")
    num_chunks = max(1, (total_samples + _STEP - 1) // _STEP)
    out = np.zeros_like(mix)

    for chunk_idx in range(num_chunks):
        start = chunk_idx * _STEP
        chunk = padded[:, start : start + _CHUNK_SAMPLES]
        if chunk.shape[1] < _CHUNK_SAMPLES:
            chunk = np.pad(chunk, ((0, 0), (0, _CHUNK_SAMPLES - chunk.shape[1])), mode="constant")

        spec = _stft_stereo(chunk)  # (2, 3841, 256)
        inp = np.stack(
            [
                spec[0, :_DIM_F].real,
                spec[0, :_DIM_F].imag,
                spec[1, :_DIM_F].real,
                spec[1, :_DIM_F].imag,
            ],
            axis=0,
        )[None, ...].astype(np.float32)

        pred = session.run(None, {input_name: inp})[0][0]  # (4, 3072, 256)
        out_spec = np.zeros_like(spec)
        out_spec[0, :_DIM_F] = pred[0] + 1j * pred[1]
        out_spec[1, :_DIM_F] = pred[2] + 1j * pred[3]
        rec = _istft_stereo(out_spec, _CHUNK_SAMPLES)

        valid_len = min(_STEP, total_samples - start)
        out[:, start : start + valid_len] = rec[:, _TRIM : _TRIM + valid_len]

        if on_progress:
            pct = 16 + int(((chunk_idx + 1) / num_chunks) * 24)
            on_progress(
                pct,
                f"Isolating vocals from music ({chunk_idx + 1}/{num_chunks})...",
            )

    _save_stereo_44k_wav(out, vocals_44k_wav)
    return vocals_44k_wav
