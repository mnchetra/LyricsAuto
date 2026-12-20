"""Sequence alignment between user-supplied lyrics and ASR word timestamps."""

from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass

import numpy as np

from app.models import LyricLine, WordTiming

_SECTION_HEADER_RE = re.compile(r"^\[[^\]]+\]$")
_INLINE_SECTION_RE = re.compile(
    r"^\s*\[(?:verse|chorus|pre-chorus|post-chorus|bridge|intro|outro|hook|refrain|interlude|instrumental|solo|break|part)[^\]]*\]\s*",
    re.IGNORECASE,
)
_GENIUS_ANNOTATION_LINK_RE = re.compile(
    r"\[([^\]]+)\]\((https?://(?:genius\.com/\d+/[^\s)]+|[^\s)]*genius[^\s)]*))\)",
    re.IGNORECASE,
)
_GENIUS_PROMO_LINE_RE = re.compile(
    r"^(?:you might also like|see .+ live|get tickets as low as|\d*\s*embed)$",
    re.IGNORECASE,
)
_CAMEL_JOIN_RE = re.compile(r"(?<=[a-z,!?\"'])(?=[A-Z][a-z])")
_CJK_CHAR_RE = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]"
)


@dataclass
class _LineToken:
    line_idx: int
    display_text: str
    norm_text: str


def normalize_token(text: str) -> str:
    """Normalize a token for fuzzy comparison (lowercase, strip punctuation)."""
    decomposed = unicodedata.normalize("NFKC", text).lower()
    stripped = "".join(ch for ch in decomposed if ch.isalnum())
    return stripped


def tokenize_line(line: str) -> list[str]:
    """Split a lyric line into display words, splitting CJK runs into characters."""
    tokens: list[str] = []
    for chunk in line.strip().split():
        if _CJK_CHAR_RE.search(chunk):
            buf = ""
            for ch in chunk:
                if _CJK_CHAR_RE.match(ch):
                    if buf:
                        tokens.append(buf)
                        buf = ""
                    tokens.append(ch)
                else:
                    buf += ch
            if buf:
                tokens.append(buf)
        else:
            tokens.append(chunk)
    return tokens


def parse_lyrics_lines(raw_lyrics: str, ignore_section_headers: bool = True) -> list[str]:
    """Split raw pasted lyrics into clean non-empty lines, cleaning Genius copy-paste artifacts."""
    lines: list[str] = []
    for raw in raw_lyrics.splitlines():
        cleaned = raw.strip()
        if not cleaned:
            continue

        if _GENIUS_PROMO_LINE_RE.match(cleaned):
            continue

        if ignore_section_headers:
            if _SECTION_HEADER_RE.match(cleaned):
                continue
            cleaned = _INLINE_SECTION_RE.sub("", cleaned).strip()
            if not cleaned:
                continue

        # Handle Genius markdown links: keep numeric annotation links (/12345/...) as lyrics,
        # drop promo/ad links (e.g. ads.genius.app or genius.com/<artist>-lyrics).
        if _GENIUS_ANNOTATION_LINK_RE.search(cleaned):
            parts: list[str] = []
            last_end = 0
            for match in _GENIUS_ANNOTATION_LINK_RE.finditer(cleaned):
                before = cleaned[last_end : match.start()].strip()
                if before:
                    parts.append(before)
                link_text, url = match.group(1), match.group(2)
                is_annotation = bool(re.search(r"genius\.com/\d+/", url, re.IGNORECASE))
                if is_annotation:
                    for sub in _CAMEL_JOIN_RE.split(link_text):
                        if sub.strip():
                            parts.append(sub.strip())
                last_end = match.end()
            after = cleaned[last_end:].strip()
            if after:
                parts.append(after)
            lines.extend(parts)
            continue

        lines.append(cleaned)
    return lines


def _phonetic_code(word: str) -> str:
    """Compact Soundex-style key for ASCII words to match homophones (e.g. sale/sail)."""
    letters = [c for c in word if "a" <= c <= "z"]
    if not letters:
        return ""
    mapping = {
        "b": "1", "f": "1", "p": "1", "v": "1",
        "c": "2", "g": "2", "j": "2", "k": "2", "q": "2", "s": "2", "x": "2", "z": "2",
        "d": "3", "t": "3",
        "l": "4",
        "m": "5", "n": "5",
        "r": "6",
    }
    code = [letters[0]]
    prev = mapping.get(letters[0], "")
    for ch in letters[1:]:
        digit = mapping.get(ch, "")
        if digit and digit != prev:
            code.append(digit)
        prev = digit
    return "".join(code[:5])


def _token_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    char_sim = difflib.SequenceMatcher(None, a, b).ratio()
    if len(a) >= 3 and len(b) >= 3:
        pa, pb = _phonetic_code(a), _phonetic_code(b)
        if pa and pb:
            phon_sim = difflib.SequenceMatcher(None, pa, pb).ratio()
            return max(char_sim, 0.85 * phon_sim)
    return char_sim


def _align_tokens_dp(
    user_tokens: list[_LineToken],
    asr_words: list[WordTiming],
) -> list[int | None]:
    """Return mapping user_idx -> matched asr_idx (or None if unanchored)."""
    n = len(user_tokens)
    m = len(asr_words)
    if n == 0 or m == 0:
        return [None] * n

    asr_norms = [normalize_token(w.text) for w in asr_words]
    gap_penalty = -0.55

    # DP score and backpointer tables: 0 = diag, 1 = up (skip user), 2 = left (skip asr)
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    ptr = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i * gap_penalty
        ptr[i][0] = 1
    for j in range(1, m + 1):
        dp[0][j] = j * gap_penalty
        ptr[0][j] = 2

    for i in range(1, n + 1):
        u_norm = user_tokens[i - 1].norm_text
        row_dp = dp[i]
        prev_dp = dp[i - 1]
        row_ptr = ptr[i]
        for j in range(1, m + 1):
            sim = _token_similarity(u_norm, asr_norms[j - 1])
            distinctiveness = 0.72 + 0.38 * (min(4, len(u_norm)) / 4.0)
            match_score = ((2.2 * sim - 0.35) * distinctiveness) if sim >= 0.55 else -0.85

            diag = prev_dp[j - 1] + match_score
            up = prev_dp[j] + gap_penalty
            left = row_dp[j - 1] + gap_penalty

            if diag >= up and diag >= left:
                row_dp[j] = diag
                row_ptr[j] = 0
            elif up >= left:
                row_dp[j] = up
                row_ptr[j] = 1
            else:
                row_dp[j] = left
                row_ptr[j] = 2

    mapping: list[int | None] = [None] * n
    i, j = n, m
    while i > 0 or j > 0:
        move = ptr[i][j]
        if i > 0 and j > 0 and move == 0:
            sim = _token_similarity(user_tokens[i - 1].norm_text, asr_norms[j - 1])
            if sim >= 0.55:
                mapping[i - 1] = j - 1
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or move == 1):
            i -= 1
        else:
            j -= 1

    return mapping


def _prune_outlier_anchors(
    user_tokens: list[_LineToken],
    token_times: list[tuple[float, float] | None],
    anchors: list[int],
) -> list[int]:
    """Drop isolated tiny-word anchors that sit far outside local timing continuity."""
    if len(anchors) <= 2:
        return anchors

    to_drop: set[int] = set()
    for pos, idx in enumerate(anchors):
        norm = user_tokens[idx].norm_text
        t_start = token_times[idx][0]  # type: ignore[index]
        prev_idx = anchors[pos - 1] if pos > 0 else None
        next_idx = anchors[pos + 1] if pos + 1 < len(anchors) else None

        near_prev = (
            prev_idx is not None
            and (idx - prev_idx) <= 4
            and abs(t_start - token_times[prev_idx][1]) <= 6.0  # type: ignore[index]
        )
        near_next = (
            next_idx is not None
            and (next_idx - idx) <= 4
            and abs(token_times[next_idx][0] - t_start) <= 6.0  # type: ignore[index]
        )

        if len(norm) <= 2 and not near_prev and not near_next:
            to_drop.add(idx)

    for idx in to_drop:
        token_times[idx] = None

    return [idx for idx in anchors if idx not in to_drop]


def align_lyrics_to_words(
    raw_lyrics: str,
    asr_words: list[WordTiming],
    duration: float = 0.0,
    ignore_section_headers: bool = True,
) -> list[LyricLine]:
    """Align user-provided lyrics text onto recognized ASR word timings."""
    lines_text = parse_lyrics_lines(raw_lyrics, ignore_section_headers=ignore_section_headers)
    if not lines_text:
        return []

    user_tokens: list[_LineToken] = []
    line_token_ranges: list[tuple[int, int]] = []

    for idx, line_text in enumerate(lines_text):
        start_tok = len(user_tokens)
        raw_tokens = tokenize_line(line_text)
        for tok in raw_tokens:
            norm = normalize_token(tok)
            user_tokens.append(
                _LineToken(
                    line_idx=idx,
                    display_text=tok,
                    norm_text=norm or tok.lower(),
                )
            )
        line_token_ranges.append((start_tok, len(user_tokens)))

    total_tokens = len(user_tokens)
    if total_tokens == 0:
        return []

    mapping = _align_tokens_dp(user_tokens, asr_words)

    # Build initial anchor timings
    token_times: list[tuple[float, float] | None] = [None] * total_tokens
    anchors: list[int] = []
    for idx, asr_idx in enumerate(mapping):
        if asr_idx is not None:
            w = asr_words[asr_idx]
            start_t = max(0.0, float(w.start))
            end_t = max(start_t + 0.05, float(w.end))
            token_times[idx] = (start_t, end_t)
            anchors.append(idx)

    anchors = _prune_outlier_anchors(user_tokens, token_times, anchors)

    effective_duration = duration
    if effective_duration <= 0.0:
        effective_duration = asr_words[-1].end + 1.0 if asr_words else total_tokens * 0.45

    if not anchors:
        # Fallback: distribute proportionally across available audio span
        span = max(effective_duration, total_tokens * 0.35)
        weights = [max(1, len(tok.display_text)) for tok in user_tokens]
        total_weight = sum(weights)
        cursor = 0.0
        for idx, weight in enumerate(weights):
            seg = span * (weight / total_weight)
            token_times[idx] = (cursor, cursor + min(0.8, max(0.08, seg)))
            cursor += seg
    else:
        # Interpolate leading unanchored tokens before the first anchor
        first_anchor = anchors[0]
        if first_anchor > 0:
            first_start = token_times[first_anchor][0]  # type: ignore[index]
            step = min(0.38, first_start / max(1, first_anchor))
            start_cursor = max(0.0, first_start - step * first_anchor)
            for k in range(first_anchor):
                t0 = start_cursor + k * step
                t1 = t0 + max(0.05, step * 0.9)
                token_times[k] = (t0, t1)

        # Interpolate gaps between consecutive anchors with line-boundary awareness
        for a_pos in range(len(anchors) - 1):
            left_idx = anchors[a_pos]
            right_idx = anchors[a_pos + 1]
            if right_idx - left_idx <= 1:
                continue

            left_line = user_tokens[left_idx].line_idx
            right_line = user_tokens[right_idx].line_idx
            left_end = token_times[left_idx][1]  # type: ignore[index]
            right_start = max(left_end, token_times[right_idx][0])  # type: ignore[index]
            gap_span = right_start - left_end
            gap_indices = list(range(left_idx + 1, right_idx))

            if left_line == right_line:
                weights = [max(1, len(user_tokens[k].display_text)) for k in gap_indices]
                total_w = sum(weights)
                cursor = left_end
                for k, w in zip(gap_indices, weights):
                    seg = (gap_span * (w / total_w)) if gap_span > 0 else 0.0
                    word_dur = min(0.65, max(0.04, seg * 0.9)) if seg > 0 else 0.04
                    token_times[k] = (cursor, cursor + word_dur)
                    cursor += seg
                continue

            # Across a line break: trailing words attach after left_end;
            # leading words of right_line attach right before right_start!
            tail_indices = [k for k in gap_indices if user_tokens[k].line_idx == left_line]
            head_indices = [k for k in gap_indices if user_tokens[k].line_idx == right_line]
            mid_indices = [
                k for k in gap_indices if left_line < user_tokens[k].line_idx < right_line
            ]

            tail_est = sum(min(0.32, 0.14 + 0.03 * len(user_tokens[k].display_text)) for k in tail_indices)
            head_est = sum(min(0.30, 0.14 + 0.03 * len(user_tokens[k].display_text)) for k in head_indices)
            total_edge_est = tail_est + head_est
            if gap_span > 0 and total_edge_est > gap_span * 0.85 and not mid_indices:
                scale = (gap_span * 0.85) / max(1e-6, total_edge_est)
                tail_est *= scale
                head_est *= scale
            elif gap_span > 0 and total_edge_est > gap_span * 0.55 and mid_indices:
                scale = (gap_span * 0.55) / max(1e-6, total_edge_est)
                tail_est *= scale
                head_est *= scale

            cursor = left_end
            if tail_indices:
                tail_w = [max(1, len(user_tokens[k].display_text)) for k in tail_indices]
                sum_tw = sum(tail_w)
                for k, w in zip(tail_indices, tail_w):
                    seg = tail_est * (w / sum_tw)
                    token_times[k] = (cursor, cursor + max(0.04, seg * 0.9))
                    cursor += seg

            after_tail = cursor
            before_head = max(after_tail, right_start - head_est)

            if mid_indices:
                mid_span = max(0.0, before_head - after_tail)
                mid_w = [max(1, len(user_tokens[k].display_text)) for k in mid_indices]
                sum_mw = sum(mid_w)
                m_cursor = after_tail
                for k, w in zip(mid_indices, mid_w):
                    seg = (mid_span * (w / sum_mw)) if mid_span > 0 else 0.0
                    word_dur = min(0.60, max(0.04, seg * 0.88)) if seg > 0 else 0.04
                    token_times[k] = (m_cursor, m_cursor + word_dur)
                    m_cursor += seg

            if head_indices:
                head_w = [max(1, len(user_tokens[k].display_text)) for k in head_indices]
                sum_hw = sum(head_w)
                h_cursor = before_head
                avail_head = max(0.0, right_start - before_head)
                for k, w in zip(head_indices, head_w):
                    seg = avail_head * (w / sum_hw)
                    token_times[k] = (h_cursor, h_cursor + max(0.04, seg * 0.9))
                    h_cursor += seg

        # Extrapolate trailing unanchored tokens after the last anchor
        last_anchor = anchors[-1]
        if last_anchor < total_tokens - 1:
            last_end = token_times[last_anchor][1]  # type: ignore[index]
            rem_count = total_tokens - 1 - last_anchor
            avail = max(0.4 * rem_count, effective_duration - last_end)
            step = min(0.45, avail / rem_count)
            cursor = last_end
            for k in range(last_anchor + 1, total_tokens):
                t0 = cursor
                t1 = min(effective_duration, t0 + max(0.08, step * 0.9)) if duration > 0 else t0 + step
                token_times[k] = (t0, max(t0, t1))
                cursor += step

    # Enforce monotonic non-decreasing timestamps across all tokens
    prev_start = 0.0
    final_words: list[WordTiming] = []
    for idx, tok in enumerate(user_tokens):
        raw_t0, raw_t1 = token_times[idx] or (prev_start, prev_start + 0.2)
        t0 = max(prev_start, raw_t0)
        if duration > 0:
            t0 = min(t0, duration)
        t1 = max(t0, raw_t1)
        if duration > 0:
            t1 = min(t1, duration)
        prev_start = t0
        final_words.append(
            WordTiming(
                text=tok.display_text,
                start=round(t0, 3),
                end=round(t1, 3),
            )
        )

    result_lines: list[LyricLine] = []
    for line_idx, (start_tok, end_tok) in enumerate(line_token_ranges):
        line_words = final_words[start_tok:end_tok]
        if not line_words:
            continue
        result_lines.append(
            LyricLine(
                id=f"line-{line_idx + 1}",
                start=line_words[0].start,
                end=max(line_words[-1].end, line_words[0].start),
                text=lines_text[line_idx],
                words=line_words,
            )
        )

    return result_lines


def snap_lines_to_vocal_onset(
    lines: list[LyricLine],
    audio_samples: np.ndarray | None,
    sample_rate: int = 16000,
) -> list[LyricLine]:
    """Refine each line's start timestamp using local vocal RMS energy onsets."""
    if not lines or audio_samples is None or len(audio_samples) < sample_rate // 2:
        return lines

    hop = max(1, int(sample_rate * 0.02))  # 20ms frames
    n_frames = len(audio_samples) // hop
    if n_frames < 10:
        return lines

    frames = audio_samples[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1))

    noise_floor = float(np.percentile(rms, 15))
    active_ref = float(np.percentile(rms, 85))
    if active_ref <= max(1e-5, noise_floor * 1.5):
        return lines

    thresh = max(noise_floor * 2.5, active_ref * 0.14)
    frame_dt = hop / sample_rate

    prev_limit = 0.0
    for idx, line in enumerate(lines):
        orig_start = line.start
        next_start = lines[idx + 1].start if idx + 1 < len(lines) else (n_frames * frame_dt)
        center_f = max(0, min(n_frames - 1, int(round(orig_start / frame_dt))))

        # Average energy right around orig_start (+/- 40ms)
        lo_f = max(0, center_f - 2)
        hi_f = min(n_frames, center_f + 3)
        local_rms = float(np.mean(rms[lo_f:hi_f]))

        new_start = orig_start
        if local_rms < thresh:
            # Currently sitting in silence: look forward up to +0.65s for vocal onset
            max_f = min(n_frames - 1, int((min(next_start - 0.1, orig_start + 0.65)) / frame_dt))
            for f in range(center_f, max_f):
                if rms[f] >= thresh and rms[f + 1] >= thresh:
                    new_start = max(prev_limit, f * frame_dt - 0.04)
                    break
        else:
            # Check if singing actually started slightly earlier after a silence gap (up to -0.45s)
            min_t = max(prev_limit, orig_start - 0.45)
            min_f = max(1, int(min_t / frame_dt))
            for f in range(center_f, min_f, -1):
                if rms[f - 1] < thresh and rms[f] >= thresh:
                    new_start = max(prev_limit, f * frame_dt - 0.04)
                    break

        new_start = round(max(prev_limit, new_start), 3)
        delta = new_start - line.start
        if abs(delta) >= 0.02:
            line.start = new_start
            line.end = round(max(line.start, line.end + delta), 3)
            for w in line.words:
                w.start = round(max(new_start, w.start + delta), 3)
                w.end = round(max(w.start, w.end + delta), 3)

        prev_limit = line.start + 0.15

    return lines
