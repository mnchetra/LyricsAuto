"""Background job orchestration and media storage for LyricsAuto."""

from __future__ import annotations

import logging
import shutil
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from app.aligner import align_lyrics_to_words, snap_lines_to_vocal_onset
from app.audio import extract_wav_16k, extract_wav_stereo_44k, probe_media
from app.lrc import generate_lrc
from app.models import (
    JobState,
    JobStatus,
    LrcFormat,
    LyricsResult,
    ProcessingMode,
    TimestampGranularity,
    TrackMetadata,
)
from app.separator import separate_vocals_wav
from app.transcriber import transcribe_wav
from app.youtube import download_youtube_audio

logger = logging.getLogger(__name__)


class JobManager:
    """Manages uploaded media files and async transcription/alignment jobs."""

    def __init__(self, work_dir: Path | None = None, max_workers: int = 4) -> None:
        self.work_dir = work_dir or Path(tempfile.gettempdir()) / "lyricsauto_jobs"
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, JobState] = {}
        self._media_paths: dict[str, Path] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=max_workers)

    def create_job(
        self,
        original_filename: str,
        source_path: Path,
        mode: ProcessingMode,
        model_size: str,
        language: str,
        lyrics_text: str = "",
        granularity: TimestampGranularity = TimestampGranularity.LINE,
        isolate_vocals: bool = False,
        vocal_focus: bool = False,
        use_vad: bool = False,
        title: str = "",
        artist: str = "",
        album: str = "",
    ) -> JobState:
        """Register a job and submit it for background processing."""
        job_id = uuid.uuid4().hex[:12]
        job_dir = self.work_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        ext = Path(original_filename).suffix.lower() or ".bin"
        stored_media = job_dir / f"input{ext}"
        shutil.move(str(source_path), str(stored_media))

        return self._submit_job(
            job_id=job_id,
            job_dir=job_dir,
            original_filename=original_filename,
            media_path=stored_media,
            youtube_url="",
            mode=mode,
            granularity=granularity,
            model_size=model_size,
            language=language,
            lyrics_text=lyrics_text,
            isolate_vocals=isolate_vocals,
            vocal_focus=vocal_focus,
            use_vad=use_vad,
            title=title,
            artist=artist,
            album=album,
        )

    def create_youtube_job(
        self,
        youtube_url: str,
        mode: ProcessingMode,
        model_size: str,
        language: str,
        lyrics_text: str = "",
        granularity: TimestampGranularity = TimestampGranularity.LINE,
        isolate_vocals: bool = False,
        vocal_focus: bool = False,
        use_vad: bool = False,
        title: str = "",
        artist: str = "",
        album: str = "",
    ) -> JobState:
        """Register a YouTube URL job and submit it for background processing."""
        job_id = uuid.uuid4().hex[:12]
        job_dir = self.work_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        return self._submit_job(
            job_id=job_id,
            job_dir=job_dir,
            original_filename="youtube_track.m4a",
            media_path=None,
            youtube_url=youtube_url,
            mode=mode,
            granularity=granularity,
            model_size=model_size,
            language=language,
            lyrics_text=lyrics_text,
            isolate_vocals=isolate_vocals,
            vocal_focus=vocal_focus,
            use_vad=use_vad,
            title=title,
            artist=artist,
            album=album,
        )

    def _submit_job(
        self,
        *,
        job_id: str,
        job_dir: Path,
        original_filename: str,
        media_path: Path | None,
        youtube_url: str,
        mode: ProcessingMode,
        granularity: TimestampGranularity,
        model_size: str,
        language: str,
        lyrics_text: str,
        isolate_vocals: bool,
        vocal_focus: bool,
        use_vad: bool,
        title: str,
        artist: str,
        album: str,
    ) -> JobState:
        state = JobState(
            job_id=job_id,
            status=JobStatus.QUEUED,
            progress=4,
            message="Queued for processing...",
        )
        with self._lock:
            self._jobs[job_id] = state
            if media_path is not None:
                self._media_paths[job_id] = media_path

        self._executor.submit(
            self._run_job,
            job_id=job_id,
            original_filename=original_filename,
            media_path=media_path,
            youtube_url=youtube_url,
            job_dir=job_dir,
            mode=mode,
            granularity=granularity,
            model_size=model_size,
            language=language,
            lyrics_text=lyrics_text,
            isolate_vocals=isolate_vocals,
            vocal_focus=vocal_focus,
            use_vad=use_vad,
            title=title,
            artist=artist,
            album=album,
        )
        return state

    def get_job(self, job_id: str) -> Optional[JobState]:
        """Return the latest snapshot of a job."""
        with self._lock:
            state = self._jobs.get(job_id)
            return state.model_copy(deep=True) if state else None

    def get_media_path(self, job_id: str) -> Optional[Path]:
        """Return the stored audio/video file path for playback."""
        with self._lock:
            path = self._media_paths.get(job_id)
        if path and path.exists():
            return path
        return None

    def _update(
        self,
        job_id: str,
        *,
        status: JobStatus | None = None,
        progress: int | None = None,
        message: str | None = None,
        error: str | None = None,
        result: LyricsResult | None = None,
    ) -> None:
        with self._lock:
            state = self._jobs.get(job_id)
            if not state:
                return
            if status is not None:
                state.status = status
            if progress is not None:
                state.progress = progress
            if message is not None:
                state.message = message
            if error is not None:
                state.error = error
            if result is not None:
                state.result = result

    def _run_job(
        self,
        *,
        job_id: str,
        original_filename: str,
        media_path: Path | None,
        youtube_url: str,
        job_dir: Path,
        mode: ProcessingMode,
        granularity: TimestampGranularity,
        model_size: str,
        language: str,
        lyrics_text: str,
        isolate_vocals: bool,
        vocal_focus: bool,
        use_vad: bool,
        title: str,
        artist: str,
        album: str,
    ) -> None:
        try:
            if youtube_url:
                def on_yt_progress(pct: int, msg: str) -> None:
                    self._update(
                        job_id,
                        status=JobStatus.DOWNLOADING_YOUTUBE,
                        progress=pct,
                        message=msg,
                    )

                yt_result = download_youtube_audio(
                    youtube_url,
                    job_dir,
                    on_progress=on_yt_progress,
                )
                media_path = yt_result.media_path
                original_filename = yt_result.display_filename
                title = title.strip() or yt_result.title
                artist = artist.strip() or yt_result.artist
                album = album.strip() or yt_result.album
                with self._lock:
                    self._media_paths[job_id] = media_path

            if media_path is None:
                raise RuntimeError("No media source was provided.")

            self._update(
                job_id,
                status=JobStatus.EXTRACTING_AUDIO,
                progress=14,
                message="Extracting audio track with FFmpeg...",
            )
            media_info = probe_media(media_path)
            wav_path = job_dir / "audio_16k.wav"
            vocal_isolated = False

            if isolate_vocals:
                try:
                    stereo_44k = job_dir / "stereo_44k.wav"
                    vocals_44k = job_dir / "vocals_44k.wav"
                    extract_wav_stereo_44k(media_path, stereo_44k)

                    def on_sep_progress(pct: int, msg: str) -> None:
                        self._update(
                            job_id,
                            status=JobStatus.SEPARATING_VOCALS,
                            progress=pct,
                            message=msg,
                        )

                    separate_vocals_wav(stereo_44k, vocals_44k, on_progress=on_sep_progress)
                    extract_wav_16k(vocals_44k, wav_path, vocal_focus=vocal_focus)
                    vocal_isolated = True
                except Exception as sep_exc:
                    logger.warning("Vocal separation failed, using FFmpeg fallback: %s", sep_exc)
                    self._update(
                        job_id,
                        status=JobStatus.EXTRACTING_AUDIO,
                        progress=40,
                        message="Vocal isolation unavailable; using vocal filter...",
                    )
                    extract_wav_16k(media_path, wav_path, vocal_focus=True)
            else:
                extract_wav_16k(media_path, wav_path, vocal_focus=vocal_focus)

            prompt_hint = None
            if mode == ProcessingMode.ALIGN_LYRICS and lyrics_text.strip():
                prompt_hint = " ".join(lyrics_text.strip().splitlines()[:4])[:220]

            def on_progress(pct: int, msg: str) -> None:
                status = (
                    JobStatus.LOADING_MODEL if pct <= 48 else JobStatus.TRANSCRIBING
                )
                self._update(job_id, status=status, progress=pct, message=msg)

            asr = transcribe_wav(
                wav_path=wav_path,
                model_size=model_size,
                language=language,
                use_vad=use_vad,
                initial_prompt=prompt_hint,
                duration=media_info.duration,
                on_progress=on_progress,
            )

            if mode == ProcessingMode.ALIGN_LYRICS and lyrics_text.strip():
                self._update(
                    job_id,
                    status=JobStatus.ALIGNING,
                    progress=92,
                    message="Aligning your lyrics to detected timestamps...",
                )
                lines = align_lyrics_to_words(
                    raw_lyrics=lyrics_text,
                    asr_words=asr.words,
                    duration=media_info.duration,
                )
            else:
                lines = asr.lines

            if vocal_isolated:
                lines = snap_lines_to_vocal_onset(lines, asr.audio_samples)
            if granularity == TimestampGranularity.LINE:
                for line in lines:
                    line.words = []

            stem_title = title.strip() or Path(original_filename).stem
            meta = TrackMetadata(
                title=stem_title,
                artist=artist.strip(),
                album=album.strip(),
                author="LyricsAuto",
                duration=round(media_info.duration, 2) if media_info.duration > 0 else None,
            )
            lrc_standard = generate_lrc(lines, metadata=meta, lrc_format=LrcFormat.STANDARD)
            lrc_enhanced = generate_lrc(lines, metadata=meta, lrc_format=LrcFormat.ENHANCED)

            result = LyricsResult(
                job_id=job_id,
                filename=original_filename,
                media_type=media_info.media_type,
                media_url=f"/api/jobs/{job_id}/media",
                duration=round(media_info.duration, 3),
                language=language,
                detected_language=asr.detected_language,
                mode=mode,
                granularity=granularity,
                model_size=model_size,
                lines=lines,
                metadata=meta,
                lrc_standard=lrc_standard,
                lrc_enhanced=lrc_enhanced,
            )

            self._update(
                job_id,
                status=JobStatus.COMPLETED,
                progress=100,
                message=f"Done! Generated {len(lines)} synced lines on {asr.device_used}.",
                result=result,
            )
        except Exception as exc:
            self._update(
                job_id,
                status=JobStatus.FAILED,
                progress=100,
                message="Processing failed.",
                error=str(exc),
            )
