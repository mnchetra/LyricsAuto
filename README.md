# LyricsAuto

Automatic lyrics timestamp generator and `.lrc` exporter for any music audio or video file.

## Features

- **Any Audio, Video, or YouTube Link**: Upload local MP3, WAV, FLAC, OGG, OPUS, M4A, AAC, MP4, MKV, WEBM, MOV, AVI files, or paste a YouTube / YouTube Music URL directly (via `yt-dlp` + FFmpeg).
- **AI Vocal Isolation (`Kim_Vocal_2`)**: Automatically separates singing vocals from drums and backing instruments via ONNX Runtime before timestamping, preventing instrumental intros/breaks from drifting or skipping verses.
- **Two Modes**:
  - **Auto-Transcribe**: Automatically detects language, transcribes singing/speech with `faster-whisper`, and generates line + word timestamps.
  - **Align My Lyrics**: Paste your existing lyrics (even with `[Verse]` / `[Chorus]` headers) and align them to the track's audio using dynamic programming sequence alignment.
- **Interactive Synced Studio**:
  - Built-in audio & video player with real-time karaoke line and word highlighting.
  - Click any timestamp to jump there, edit lyrics or timestamps inline, stamp lines live (`⏱`), or shift global offset (`-0.1s` / `+0.1s`).
- **Standard & Enhanced LRC Export**:
  - Standard `[mm:ss.xx]` line-by-line LRC.
  - Enhanced `[mm:ss.xx] <mm:ss.xx> word` karaoke LRC.
  - Optional LRC ID tags (`[ti:]`, `[ar:]`, `[al:]`, `[by:]`, `[length:]`) and one-click `.lrc` download.

## Quick Start

```powershell
O
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```
