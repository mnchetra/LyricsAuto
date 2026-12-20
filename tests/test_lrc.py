"""Unit tests for LRC formatting and filename sanitization."""

from app.lrc import format_lrc_timestamp, generate_lrc, sanitize_filename
from app.models import LrcFormat, LyricLine, TrackMetadata, WordTiming


def test_format_lrc_timestamp_centisecond_rounding() -> None:
    assert format_lrc_timestamp(0.0) == "00:00.00"
    assert format_lrc_timestamp(5.999) == "00:06.00"
    assert format_lrc_timestamp(75.25) == "01:15.25"
    assert format_lrc_timestamp(-2.5) == "00:00.00"


def test_generate_standard_lrc_with_metadata() -> None:
    lines = [
        LyricLine(id="2", start=12.5, end=15.0, text="Second line"),
        LyricLine(id="1", start=3.2, end=6.1, text="First line"),
    ]
    meta = TrackMetadata(
        title="Midnight Song",
        artist="Test Artist",
        album="Test Album",
        author="LyricsAuto",
        duration=185.0,
        offset_ms=-150,
    )

    lrc = generate_lrc(lines, metadata=meta, lrc_format=LrcFormat.STANDARD)
    assert "[ti:Midnight Song]" in lrc
    assert "[ar:Test Artist]" in lrc
    assert "[al:Test Album]" in lrc
    assert "[length:03:05]" in lrc
    assert "[offset:-150]" in lrc
    # Lines must be sorted by timestamp
    first_pos = lrc.index("[00:03.20] First line")
    second_pos = lrc.index("[00:12.50] Second line")
    assert first_pos < second_pos


def test_generate_enhanced_lrc_with_words() -> None:
    lines = [
        LyricLine(
            id="1",
            start=1.5,
            end=3.0,
            text="Hello world",
            words=[
                WordTiming(text="Hello", start=1.5, end=2.1),
                WordTiming(text="world", start=2.2, end=3.0),
            ],
        )
    ]
    lrc = generate_lrc(
        lines,
        metadata=TrackMetadata(author=""),
        lrc_format=LrcFormat.ENHANCED,
    )
    assert lrc.strip() == "[00:01.50] <00:01.50> Hello <00:02.20> world"


def test_sanitize_filename() -> None:
    assert sanitize_filename('My:Song/Title*?"<>|') == "My_Song_Title_"
    assert sanitize_filename("   ...") == "lyrics"
