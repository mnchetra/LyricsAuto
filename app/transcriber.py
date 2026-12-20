"""Whisper transcription and lyric line grouping via faster-whisper."""

from __future__ import annotations

import logging
import os
import re
import threading
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from app.models import LyricLine, WordTiming

logger = logging.getLogger(__name__)

SUPPORTED_MODELS = [
    "tiny",
    "base",
    "small",
    "medium",
    "turbo",
    "large-v3",
]

MODEL_APPROX_SIZES_MB: dict[str, int] = {
    "tiny": 75,
    "base": 145,
    "small": 465,
    "medium": 1460,
    "turbo": 1550,
    "large-v3": 2950,
}

_XET_BYTES_RE = re.compile(r"observed bytes sent so far\s*=\s*(\d+)")

_MODEL_CACHE: dict[tuple[str, str, str], object] = {}
_CACHE_LOCK = threading.Lock()
_MODEL_RUN_LOCK = threading.Lock()


@dataclass
class TranscriptionOutput:
    """Raw words and grouped lyric lines produced by Whisper."""

    words: list[WordTiming]
    lines: list[LyricLine]
    detected_language: Optional[str]
    device_used: str
    audio_samples: Optional[np.ndarray] = None


def _resolve_device_and_compute(preferred_device: str = "auto") -> list[tuple[str, str]]:
    """Return ordered (device, compute_type) candidates to try."""
    if preferred_device == "cpu":
        return [("cpu", "int8")]

    candidates: list[tuple[str, str]] = []
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            candidates.append(("cuda", "int8_float16"))
            candidates.append(("cuda", "float16"))
    except Exception:
        pass

    if preferred_device != "cuda":
        candidates.append(("cpu", "int8"))
    elif not candidates:
        candidates.append(("cpu", "int8"))

    return candidates


def get_cached_models() -> list[str]:
    """Return the subset of supported Whisper models already downloaded locally."""
    from faster_whisper.utils import download_model

    cached: list[str] = []
    for name in SUPPORTED_MODELS:
        try:
            download_model(name, local_files_only=True)
            cached.append(name)
        except Exception:
            continue
    return cached


def _read_active_download_bytes(model_size: str) -> int:
    """Estimate downloaded bytes from incomplete HF blobs or active xet logs."""
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    total = 0

    repo_dir = hf_home / "hub" / f"models--Systran--faster-whisper-{model_size}"
    if repo_dir.exists():
        for p in repo_dir.glob("blobs/*.incomplete"):
            try:
                total = max(total, p.stat().st_size)
            except OSError:
                pass

    xet_logs = sorted(
        (hf_home / "xet" / "logs").glob("xet_*.log"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    ) if (hf_home / "xet" / "logs").exists() else []
    if xet_logs:
        try:
            tail = xet_logs[0].read_text(encoding="utf-8", errors="ignore")[-16384:]
            matches = _XET_BYTES_RE.findall(tail)
            if matches:
                total = max(total, int(matches[-1]))
        except OSError:
            pass

    return total


def _ensure_model_downloaded(
    model_size: str,
    on_progress: Callable[[int, str], None] | None = None,
) -> str:
    """Ensure Whisper model weights are cached locally, reporting live download MB."""
    from faster_whisper.utils import download_model

    try:
        return download_model(model_size, local_files_only=True)
    except Exception:
        pass

    est_mb = MODEL_APPROX_SIZES_MB.get(model_size, 500)
    if on_progress:
        on_progress(
            45,
            f"Downloading Whisper '{model_size}' (~{est_mb} MB, first time only)...",
        )

    stop_event = threading.Event()

    def _monitor() -> None:
        while not stop_event.wait(1.5):
            if not on_progress:
                continue
            dl_bytes = _read_active_download_bytes(model_size)
            if dl_bytes > 0:
                dl_mb = dl_bytes / (1024 * 1024)
                frac = min(0.98, dl_mb / max(1, est_mb))
                pct = 45 + int(frac * 6)
                on_progress(
                    pct,
                    f"Downloading Whisper '{model_size}' ({dl_mb:.0f} / ~{est_mb} MB)...",
                )

    monitor_thread = threading.Thread(target=_monitor, daemon=True)
    monitor_thread.start()
    try:
        return download_model(model_size, local_files_only=False)
    finally:
        stop_event.set()
        monitor_thread.join(timeout=1.0)


def _get_model(
    model_size: str,
    device_pref: str = "auto",
    on_progress: Callable[[int, str], None] | None = None,
) -> tuple[object, str]:
    """Load or return cached faster-whisper WhisperModel with safe CPU fallback."""
    from faster_whisper import WhisperModel

    if model_size not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model '{model_size}'. Choose from: {', '.join(SUPPORTED_MODELS)}"
        )

    candidates = _resolve_device_and_compute(device_pref)
    last_error: Exception | None = None

    with _CACHE_LOCK:
        for device, compute_type in candidates:
            key = (model_size, device, compute_type)
            if key in _MODEL_CACHE:
                return _MODEL_CACHE[key], f"{device} ({compute_type})"

        model_path = _ensure_model_downloaded(model_size, on_progress=on_progress)
        if on_progress:
            on_progress(51, f"Loading Whisper '{model_size}' into memory...")

        for device, compute_type in candidates:
            key = (model_size, device, compute_type)
            try:
                model = WhisperModel(model_path, device=device, compute_type=compute_type)
                _MODEL_CACHE[key] = model
                return model, f"{device} ({compute_type})"
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Failed to load Whisper model '%s' on %s (%s): %s",
                    model_size,
                    device,
                    compute_type,
                    exc,
                )

    raise RuntimeError(f"Could not load Whisper model '{model_size}': {last_error}")


def group_words_into_lyric_lines(
    raw_segments_words: list[list[tuple[str, float, float, float | None]]],
) -> list[LyricLine]:
    """Split Whisper word streams into natural, readable lyric lines."""
    lines: list[LyricLine] = []
    line_counter = 1

    def flush(bucket: list[tuple[str, float, float, float | None]]) -> None:
        nonlocal line_counter
        if not bucket:
            return
        text = "".join(item[0] for item in bucket).strip()
        if not text:
            return
        words = [
            WordTiming(
                text=item[0].strip() or item[0],
                start=round(max(0.0, item[1]), 3),
                end=round(max(item[1], item[2]), 3),
                confidence=round(item[3], 3) if item[3] is not None else None,
            )
            for item in bucket
            if item[0].strip()
        ]
        if not words:
            return
        lines.append(
            LyricLine(
                id=f"line-{line_counter}",
                start=words[0].start,
                end=max(words[-1].end, words[0].start),
                text=text,
                words=words,
            )
        )
        line_counter += 1

    for seg_words in raw_segments_words:
        bucket: list[tuple[str, float, float, float | None]] = []
        for raw_text, start, end, prob in seg_words:
            if not raw_text.strip():
                continue

            if bucket:
                prev_raw, _, prev_end, _ = bucket[-1]
                gap = start - prev_end
                line_dur = end - bucket[0][1]
                ends_sentence = prev_raw.rstrip().endswith((".", "!", "?", "。", "！", "？"))
                ends_clause = prev_raw.rstrip().endswith((",", ";", "、", "，"))
                if (
                    gap >= 0.75
                    or ends_sentence
                    or (ends_clause and len(bucket) >= 5)
                    or len(bucket) >= 11
                    or line_dur >= 6.0
                ):
                    flush(bucket)
                    bucket = []

            bucket.append((raw_text, start, end, prob))

        flush(bucket)

    return lines


def load_wav_float32(wav_path: Path) -> np.ndarray:
    """Load a 16 kHz mono 16-bit PCM WAV file into a normalized float32 array."""
    with wave.open(str(wav_path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != 16000:
            raise ValueError(
                f"Expected 16kHz mono 16-bit PCM WAV, got "
                f"{wf.getframerate()}Hz, {wf.getnchannels()}ch, {wf.getsampwidth() * 8}-bit"
            )
        pcm_bytes = wf.readframes(wf.getnframes())

    if not pcm_bytes:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0


def transcribe_wav(
    wav_path: Path,
    model_size: str = "base",
    language: str = "auto",
    device_pref: str = "auto",
    use_vad: bool = False,
    initial_prompt: str | None = None,
    duration: float = 0.0,
    on_progress: Callable[[int, str], None] | None = None,
) -> TranscriptionOutput:
    """Transcribe a 16kHz mono WAV file and return word timings + grouped lines."""
    if on_progress:
        on_progress(45, f"Preparing Whisper '{model_size}' model...")

    model, device_used = _get_model(
        model_size=model_size,
        device_pref=device_pref,
        on_progress=on_progress,
    )

    if on_progress:
        on_progress(52, f"Transcribing vocals on {device_used}...")

    audio_samples = load_wav_float32(wav_path)
    lang_arg = None if not language or language == "auto" else language
    vad_params = (
        {
            "threshold": 0.25,
            "neg_threshold": 0.15,
            "min_speech_duration_ms": 150,
            "min_silence_duration_ms": 450,
            "speech_pad_ms": 350,
        }
        if use_vad
        else None
    )

    def _run_decode(vad_enabled: bool):
        with _MODEL_RUN_LOCK:
            segments_iter, info_obj = model.transcribe(  # type: ignore[attr-defined]
                audio_samples,
                language=lang_arg,
                word_timestamps=True,
                vad_filter=vad_enabled,
                vad_parameters=vad_params if vad_enabled else None,
                initial_prompt=initial_prompt,
                condition_on_previous_text=False,
                max_initial_timestamp=30.0,
                no_speech_threshold=0.90,
                log_prob_threshold=-1.8,
                compression_ratio_threshold=3.2,
                hallucination_silence_threshold=1.5,
            )
            words_out: list[WordTiming] = []
            seg_buckets: list[list[tuple[str, float, float, float | None]]] = []

            for seg in segments_iter:
                seg_bucket: list[tuple[str, float, float, float | None]] = []
                if seg.words:
                    for w in seg.words:
                        clean = w.word.strip()
                        if not clean:
                            continue
                        start_t = max(0.0, float(w.start))
                        end_t = max(start_t + 0.04, float(w.end))
                        prob = float(w.probability) if w.probability is not None else None
                        seg_bucket.append((w.word, start_t, end_t, prob))
                        words_out.append(
                            WordTiming(
                                text=clean,
                                start=round(start_t, 3),
                                end=round(end_t, 3),
                                confidence=round(prob, 3) if prob is not None else None,
                            )
                        )
                elif seg.text and seg.text.strip():
                    start_t = max(0.0, float(seg.start))
                    end_t = max(start_t + 0.2, float(seg.end))
                    seg_bucket.append((seg.text, start_t, end_t, None))
                    words_out.append(
                        WordTiming(
                            text=seg.text.strip(),
                            start=round(start_t, 3),
                            end=round(end_t, 3),
                        )
                    )

                if seg_bucket:
                    seg_buckets.append(seg_bucket)

                if on_progress and duration > 0:
                    pct = min(90, 52 + int((float(seg.end) / duration) * 38))
                    on_progress(
                        pct,
                        f"Generating timestamps... ({min(100, int(float(seg.end) / duration * 100))}%)",
                    )

        return words_out, seg_buckets, info_obj

    all_words, raw_segments_words, info = _run_decode(use_vad)
    if use_vad and not all_words and len(audio_samples) > 0:
        logger.info("VAD yielded no words; retrying transcription without VAD filter.")
        all_words, raw_segments_words, info = _run_decode(False)

    lines = group_words_into_lyric_lines(raw_segments_words)
    detected_lang = getattr(info, "language", None)

    return TranscriptionOutput(
        words=all_words,
        lines=lines,
        detected_language=detected_lang,
        device_used=device_used,
        audio_samples=audio_samples,
    )
