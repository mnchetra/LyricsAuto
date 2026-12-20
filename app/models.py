"""Pydantic data models for LyricsAuto."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class ProcessingMode(str, Enum):
    """How lyrics and timestamps are generated."""

    AUTO_TRANSCRIBE = "transcribe"
    ALIGN_LYRICS = "align"


class LrcFormat(str, Enum):
    """Supported LRC output formats."""

    STANDARD = "standard"
    ENHANCED = "enhanced"


class TimestampGranularity(str, Enum):
    """Granularity of generated timestamps."""

    LINE = "line"
    WORD = "word"


class JobStatus(str, Enum):
    """Lifecycle states of a processing job."""

    QUEUED = "queued"
    DOWNLOADING_YOUTUBE = "downloading_youtube"
    EXTRACTING_AUDIO = "extracting_audio"
    SEPARATING_VOCALS = "separating_vocals"
    LOADING_MODEL = "loading_model"
    TRANSCRIBING = "transcribing"
    ALIGNING = "aligning"
    COMPLETED = "completed"
    FAILED = "failed"


class WordTiming(BaseModel):
    """A single word with start and end timestamps in seconds."""

    text: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    confidence: Optional[float] = None


class LyricLine(BaseModel):
    """A single line of lyrics with line-level and optional word-level timings."""

    id: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    text: str
    words: list[WordTiming] = Field(default_factory=list)


class TrackMetadata(BaseModel):
    """Optional LRC ID tags for the track."""

    title: str = ""
    artist: str = ""
    album: str = ""
    author: str = "LyricsAuto"
    offset_ms: int = 0
    duration: Optional[float] = None


class LyricsResult(BaseModel):
    """Complete result returned after processing an audio or video file."""

    job_id: str
    filename: str
    media_type: str  # "audio" or "video"
    media_url: str
    duration: float = 0.0
    language: str = "auto"
    detected_language: Optional[str] = None
    mode: ProcessingMode
    granularity: TimestampGranularity = TimestampGranularity.LINE
    model_size: str
    lines: list[LyricLine] = Field(default_factory=list)
    metadata: TrackMetadata = Field(default_factory=TrackMetadata)
    lrc_standard: str = ""
    lrc_enhanced: str = ""


class JobState(BaseModel):
    """Current status and progress of a processing job."""

    job_id: str
    status: JobStatus
    progress: int = Field(default=0, ge=0, le=100)
    message: str = ""
    error: Optional[str] = None
    result: Optional[LyricsResult] = None


class ExportLrcRequest(BaseModel):
    """Request payload to format and download edited lyrics as LRC."""

    lines: list[LyricLine]
    metadata: TrackMetadata = Field(default_factory=TrackMetadata)
    lrc_format: LrcFormat = LrcFormat.STANDARD
    filename: str = "lyrics"
