"""FastAPI application entry point for LyricsAuto."""

from __future__ import annotations

import mimetypes
import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles

from app.audio import SUPPORTED_EXTENSIONS
from app.jobs import JobManager
from app.lrc import generate_lrc, sanitize_filename
from app.lyrics_search import clean_track_query, search_lyrics_lrclib
from app.models import ExportLrcRequest, JobState, ProcessingMode, TimestampGranularity
from app.transcriber import MODEL_APPROX_SIZES_MB, SUPPORTED_MODELS, get_cached_models
from app.youtube import fetch_youtube_metadata, is_valid_youtube_url

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="LyricsAuto",
    description="Automatic lyrics timestamp generator and LRC exporter for audio & video.",
    version="0.1.0",
)

job_manager = JobManager()


@app.get("/api/health")
def health() -> dict[str, object]:
    """Health check and supported capabilities."""
    return {
        "status": "ok",
        "models": SUPPORTED_MODELS,
        "cached_models": get_cached_models(),
        "model_sizes_mb": MODEL_APPROX_SIZES_MB,
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
    }


@app.get("/api/lyrics/search")
def search_real_lyrics(q: str = "", youtube_url: str = "") -> dict[str, object]:
    """Search LRCLIB for real song lyrics from a query or YouTube URL."""
    query = q.strip()
    yt_meta: dict[str, str] = {}
    if not query and youtube_url.strip():
        try:
            yt_meta = fetch_youtube_metadata(youtube_url.strip())
            query = f"{yt_meta.get('title', '')} {yt_meta.get('artist', '')}".strip()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not read YouTube title: {exc}") from exc

    query = clean_track_query(query)
    if not query:
        raise HTTPException(status_code=400, detail="Enter a song name/artist or YouTube URL to search lyrics.")

    try:
        matches = search_lyrics_lrclib(query)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Lyrics lookup failed: {exc}") from exc

    return {"query": query, "youtube_meta": yt_meta, "results": matches}


@app.post("/api/jobs", response_model=JobState)
async def create_lyrics_job(
    file: UploadFile | None = File(None),
    youtube_url: str = Form(""),
    mode: ProcessingMode = Form(ProcessingMode.AUTO_TRANSCRIBE),
    granularity: TimestampGranularity = Form(TimestampGranularity.LINE),
    model_size: str = Form("small"),
    language: str = Form("auto"),
    lyrics_text: str = Form(""),
    isolate_vocals: bool = Form(False),
    vocal_focus: bool = Form(False),
    use_vad: bool = Form(False),
    title: str = Form(""),
    artist: str = Form(""),
    album: str = Form(""),
) -> JobState:
    """Upload a file or provide a YouTube URL and start lyrics timestamping."""
    if model_size not in SUPPORTED_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported model '{model_size}'. Supported: {', '.join(SUPPORTED_MODELS)}",
        )

    if mode == ProcessingMode.ALIGN_LYRICS and not lyrics_text.strip():
        raise HTTPException(
            status_code=400,
            detail="Please paste your lyrics text when using 'Align My Lyrics' mode.",
        )

    clean_yt = youtube_url.strip()
    if clean_yt:
        if not is_valid_youtube_url(clean_yt):
            raise HTTPException(
                status_code=400,
                detail="Please enter a valid YouTube URL (youtube.com, music.youtube.com, or youtu.be).",
            )
        return job_manager.create_youtube_job(
            youtube_url=clean_yt,
            mode=mode,
            granularity=granularity,
            model_size=model_size,
            language=language.strip() or "auto",
            lyrics_text=lyrics_text,
            isolate_vocals=isolate_vocals,
            vocal_focus=vocal_focus,
            use_vad=use_vad,
            title=title,
            artist=artist,
            album=album,
        )

    if file is None or not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Please upload an audio/video file or paste a YouTube URL.",
        )

    filename = file.filename
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file format '{ext}'. Supported: "
                + ", ".join(sorted(SUPPORTED_EXTENSIONS))
            ),
        )

    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp_path = Path(tmp.name)
        shutil.copyfileobj(file.file, tmp)

    return job_manager.create_job(
        original_filename=filename,
        source_path=tmp_path,
        mode=mode,
        granularity=granularity,
        model_size=model_size,
        language=language.strip() or "auto",
        lyrics_text=lyrics_text,
        isolate_vocals=isolate_vocals,
        vocal_focus=vocal_focus,
        use_vad=use_vad,
        title=title,
        artist=artist,
        album=album,
    )


@app.get("/api/jobs/{job_id}", response_model=JobState)
def get_job_status(job_id: str) -> JobState:
    """Poll job progress and retrieve generated lyrics once complete."""
    state = job_manager.get_job(job_id)
    if not state:
        raise HTTPException(status_code=404, detail="Job not found.")
    return state


@app.get("/api/jobs/{job_id}/media")
def stream_job_media(job_id: str) -> FileResponse:
    """Serve the uploaded audio/video file for synchronized browser playback."""
    media_path = job_manager.get_media_path(job_id)
    if not media_path:
        raise HTTPException(status_code=404, detail="Media file not found.")

    state = job_manager.get_job(job_id)
    orig_name = state.result.filename if state and state.result else media_path.name
    guessed_type, _ = mimetypes.guess_type(orig_name)
    return FileResponse(
        path=media_path,
        media_type=guessed_type or "application/octet-stream",
        filename=orig_name,
    )


@app.post("/api/lrc/preview", response_class=PlainTextResponse)
def preview_lrc(payload: ExportLrcRequest) -> PlainTextResponse:
    """Render edited lyric lines and tags as formatted LRC text."""
    content = generate_lrc(
        lines=payload.lines,
        metadata=payload.metadata,
        lrc_format=payload.lrc_format,
    )
    return PlainTextResponse(content=content, media_type="text/plain; charset=utf-8")


@app.post("/api/lrc/download")
def download_lrc(payload: ExportLrcRequest) -> Response:
    """Generate and return a downloadable ``.lrc`` file."""
    content = generate_lrc(
        lines=payload.lines,
        metadata=payload.metadata,
        lrc_format=payload.lrc_format,
    )
    safe_name = sanitize_filename(payload.metadata.title or payload.filename, fallback="lyrics")
    headers = {
        "Content-Disposition": f'attachment; filename="{safe_name}.lrc"',
    }
    return Response(
        content=content.encode("utf-8"),
        media_type="application/octet-stream",
        headers=headers,
    )


if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
