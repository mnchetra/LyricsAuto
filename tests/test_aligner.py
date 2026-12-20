"""Unit tests for lyric-to-word sequence alignment."""

import numpy as np

from app.aligner import (
    align_lyrics_to_words,
    parse_lyrics_lines,
    snap_lines_to_vocal_onset,
)
from app.models import LyricLine, WordTiming


def test_parse_lyrics_skips_blank_and_section_headers() -> None:
    raw = """
    [Verse 1]
    Walking down the street

    [Chorus]
    Underneath the stars
    """
    lines = parse_lyrics_lines(raw)
    assert lines == ["Walking down the street", "Underneath the stars"]


def test_align_lyrics_anchors_matches_and_interpolates_gaps() -> None:
    raw_lyrics = """
    [Verse 1]
    Hello bright world
    Sing this melody tonight
    """
    asr_words = [
        WordTiming(text="Hello", start=1.0, end=1.4),
        WordTiming(text="world", start=2.4, end=2.9),
        WordTiming(text="Sing", start=4.0, end=4.3),
        WordTiming(text="dis", start=4.4, end=4.6),
        WordTiming(text="melody", start=4.8, end=5.3),
        WordTiming(text="2nite", start=5.5, end=6.0),
    ]

    aligned = align_lyrics_to_words(raw_lyrics, asr_words, duration=10.0)
    assert len(aligned) == 2

    line1, line2 = aligned
    assert line1.text == "Hello bright world"
    assert line1.words[0].start == 1.0  # Hello anchored
    assert 1.4 <= line1.words[1].start <= 2.4  # bright interpolated in gap
    assert line1.words[2].start == 2.4  # world anchored

    assert line2.text == "Sing this melody tonight"
    assert line2.words[0].start == 4.0  # Sing anchored
    assert line2.words[2].start == 4.8  # melody anchored
    assert line2.start <= line2.end


def test_align_lyrics_fallback_without_asr_words() -> None:
    aligned = align_lyrics_to_words("Line one\nLine two", [], duration=8.0)
    assert len(aligned) == 2
    assert aligned[0].start == 0.0
    assert aligned[0].end <= aligned[1].start
    assert aligned[1].end <= 8.0


def test_align_lyrics_prunes_isolated_short_outlier_anchor() -> None:
    raw_lyrics = "Oh seasons change and our love went cold"
    # Stray "Oh" hallucinated at 0.5s during an 18s instrumental intro, while actual singing starts at 18.0s
    asr_words = [
        WordTiming(text="Oh", start=0.5, end=0.7),
        WordTiming(text="seasons", start=18.0, end=18.6),
        WordTiming(text="change", start=18.7, end=19.2),
        WordTiming(text="and", start=19.3, end=19.5),
        WordTiming(text="our", start=19.6, end=19.8),
        WordTiming(text="love", start=19.9, end=20.3),
        WordTiming(text="went", start=20.4, end=20.7),
        WordTiming(text="cold", start=20.8, end=21.5),
    ]
    aligned = align_lyrics_to_words(raw_lyrics, asr_words, duration=25.0)
    assert len(aligned) == 1
    # "Oh" should be placed just before "seasons" (~17.6s), NOT anchored to 0.5s
    assert aligned[0].start > 15.0


def test_align_lyrics_attaches_leading_unmatched_word_to_next_line() -> None:
    raw_lyrics = """
    First line ends here
    We start after pause
    """
    # Suppose Whisper missed "We" at the start of line 2 after a 5s pause
    asr_words = [
        WordTiming(text="First", start=10.0, end=10.4),
        WordTiming(text="line", start=10.5, end=10.9),
        WordTiming(text="ends", start=11.0, end=11.4),
        WordTiming(text="here", start=11.5, end=12.0),
        WordTiming(text="start", start=18.0, end=18.5),
        WordTiming(text="after", start=18.6, end=19.0),
        WordTiming(text="pause", start=19.1, end=19.6),
    ]
    aligned = align_lyrics_to_words(raw_lyrics, asr_words, duration=25.0)
    assert len(aligned) == 2
    # Line 2 ("We start after pause") must start right before 18.0s, NOT at 12.0s
    assert aligned[1].start > 17.0
    assert aligned[1].start < 18.0


def test_snap_lines_to_vocal_onset_moves_from_silence_to_singing() -> None:
    sr = 16000
    # 2 seconds of silence followed by 2 seconds of vocal-level signal
    samples = np.zeros(sr * 4, dtype=np.float32)
    t = np.arange(sr * 2, dtype=np.float32) / sr
    samples[sr * 2 :] = 0.25 * np.sin(2 * np.pi * 300.0 * t)

    # Line start estimated 0.35s too early (1.65s while still in silence)
    lines = [LyricLine(id="line-1", start=1.65, end=3.5, text="Vocal starts here")]
    snapped = snap_lines_to_vocal_onset(lines, samples, sample_rate=sr)
    assert 1.90 <= snapped[0].start <= 2.05


def test_align_lyrics_matches_phonetic_homophones() -> None:
    raw_lyrics = "I'm the one at the sail"
    asr_words = [
        WordTiming(text="I'm", start=35.0, end=35.2),
        WordTiming(text="the", start=35.2, end=35.3),
        WordTiming(text="one", start=35.3, end=35.6),
        WordTiming(text="at", start=35.6, end=35.8),
        WordTiming(text="the", start=35.8, end=36.0),
        WordTiming(text="sale", start=36.0, end=36.7),
    ]
    aligned = align_lyrics_to_words(raw_lyrics, asr_words, duration=40.0)
    assert len(aligned) == 1
    assert aligned[0].words[-1].text == "sail"
    assert aligned[0].words[-1].start == 36.0


def test_parse_genius_copy_paste_cleanup() -> None:
    genius_paste = """[Verse 1][All day, I was outFalling, thinking 'bout you](https://genius.com/10069225/Powers-beat-of-my-drum/All-day)Buzzing by myself at night
    You might also like
    [Loved By YouPOWERS](https://genius.com/Powers-loved-by-you-lyrics)[POVBrett Miller](https://ads.genius.app/v/c?t=abc)
    [Pre-Chorus]For better or worse, this is all just a dream"""
    lines = parse_lyrics_lines(genius_paste)
    assert "You might also like" not in lines
    assert all("genius" not in l.lower() for l in lines)
    assert "All day, I was out" in lines
    assert "Falling, thinking 'bout you" in lines
    assert "Buzzing by myself at night" in lines
    assert "For better or worse, this is all just a dream" in lines
