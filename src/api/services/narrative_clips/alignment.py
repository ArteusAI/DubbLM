"""Transcript alignment to final dubbed video audio, silence snapping, and subtitles."""

from __future__ import annotations

import difflib
import hashlib
import json
import logging
import math
import re
import subprocess
import wave
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .models import AlignedCue, AlignedWord

logger = logging.getLogger(__name__)

_ANGLE_TAG_RE = re.compile(r"<[^<>]{1,48}>")
_BRACKET_TAG_RE = re.compile(r"\[[^\[\]]{1,48}\]")
_PIPE_TAG_RE = re.compile(r"\|([^|]{1,60})\|")
_SRT_TIME_RE = re.compile(r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?…»\"])\s+(?=[A-ZА-ЯЁ0-9«\"(])")

# Russian & English function words that must never dangle at the end of a subtitle line/cue.
BAD_END_WORDS = {
    # Russian
    "в", "во", "и", "на", "с", "со", "к", "ко", "о", "об", "обо", "по", "за",
    "из", "изо", "у", "а", "но", "что", "как", "не", "ни", "от", "ото", "до",
    "для", "при", "над", "под", "про", "без", "через", "между", "или", "то",
    "же", "ли", "бы", "хотя", "если", "ведь", "чтобы", "даже", "лишь",
    "наш", "наша", "нашу", "наши", "моя", "мой", "мои", "моих", "свою", "своей",
    "этих", "этой", "этот", "эту", "такой", "такую", "самой", "самом", "самого",
    "его", "её", "их", "все", "всех", "всю", "одну", "одной", "около", "почти",
    "столь", "—", "–", "-",
    # English
    "a", "an", "the", "to", "of", "in", "on", "at", "by", "for", "from", "with",
    "and", "or", "but", "if", "as", "into", "onto", "that", "this", "these",
    "those", "my", "your", "our", "their", "his", "her", "its",
}

_NUM_NORMALIZATION = {
    "ноль": "0", "один": "1", "одна": "1", "одну": "1", "два": "2", "две": "2",
    "три": "3", "четыре": "4", "пять": "5", "шесть": "6", "семь": "7",
    "восемь": "8", "девять": "9", "десять": "10", "десяти": "10",
    "двадцать": "20", "двадцати": "20", "тридцать": "30", "сорок": "40",
    "пятьдесят": "50", "сто": "100", "тысяча": "1000", "тысячи": "1000",
    "восьмидесятые": "80е", "девяностые": "90е",
}


def strip_tts_markup(text: str) -> str:
    """Remove DubbLM TTS markup tags so clean prose remains."""
    if not text:
        return ""
    cleaned = _BRACKET_TAG_RE.sub(" ", text)
    cleaned = _ANGLE_TAG_RE.sub(" ", cleaned)
    cleaned = _PIPE_TAG_RE.sub(lambda m: f" {m.group(1)} ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def _norm_token(tok: str) -> str:
    t = tok.lower().replace("ё", "е")
    return re.sub(r"[^a-zа-я0-9]+", "", t)


def _norm_match(tok: str) -> str:
    n = _norm_token(tok)
    return _NUM_NORMALIZATION.get(n, n)


def _parse_srt_time(raw: str) -> float:
    m = _SRT_TIME_RE.search(raw)
    if not m:
        return 0.0
    h, mi, s, ms = m.groups()
    ms_val = int(ms.ljust(3, "0")[:3])
    return int(h) * 3600 + int(mi) * 60 + int(s) + ms_val / 1000.0


def parse_srt_file(path: Path) -> List[Dict[str, Any]]:
    """Parse an SRT file into {start, end, text} entries."""
    if not path.exists():
        return []
    content = path.read_text(encoding="utf-8-sig", errors="replace")
    blocks = re.split(r"\r?\n\s*\r?\n", content.strip())
    entries: List[Dict[str, Any]] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        time_idx = 1 if "-->" in lines[1] else (0 if "-->" in lines[0] else -1)
        if time_idx < 0:
            continue
        parts = lines[time_idx].split("-->")
        if len(parts) != 2:
            continue
        text = strip_tts_markup(" ".join(lines[time_idx + 1 :]))
        if not text:
            continue
        entries.append(
            {
                "start": _parse_srt_time(parts[0]),
                "end": _parse_srt_time(parts[1]),
                "text": text,
                "speaker": "SPEAKER",
            }
        )
    return entries


def split_into_sentences(text: str) -> List[str]:
    """Split a paragraph of prose into clean sentence strings."""
    cleaned = strip_tts_markup(text)
    if not cleaned:
        return []
    raw_sents = [s.strip() for s in _SENT_SPLIT_RE.split(cleaned) if s.strip()]
    # Merge tiny accidental splits (e.g. "т. е." or single initials)
    merged: List[str] = []
    for s in raw_sents:
        if merged and len(merged[-1]) <= 4:
            merged[-1] = merged[-1] + " " + s
        else:
            merged.append(s)
    return merged


def extract_mono_wav_16k(video_path: Path, wav_path: Path) -> Path:
    """Extract 16kHz mono PCM WAV from the final rendered video for ASR + silence analysis."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        str(wav_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg audio extraction failed: {res.stderr[-600:]}")
    return wav_path


def extract_wav_slice_16k(
    video_path: Path,
    start: float,
    end: float,
    wav_path: Path,
) -> Tuple[Path, float]:
    """Extract only a small ``[start, end]`` 16kHz mono WAV slice via fast input seek.

    Returns ``(wav_path, actual_start_offset_sec)``.
    """
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    s = max(0.0, float(start))
    dur = max(0.1, float(end) - s)
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{s:.3f}", "-t", f"{dur:.3f}",
        "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        str(wav_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg slice audio extraction failed: {res.stderr[-600:]}")
    return wav_path, s


def build_cues_from_timed_segments(
    timed_segments: Sequence[Dict[str, Any]],
    *,
    time_scale: float = 1.0,
) -> List[AlignedCue]:
    """Build sentence-level ``AlignedCue``s directly from existing timed artifacts (no ASR).

    Each item in ``timed_segments`` should have ``start``, ``end``, ``text``,
    and optional ``speaker``. Sentence and word timings inside each segment are
    distributed proportionally by character length.
    """
    cues: List[AlignedCue] = []
    cue_idx = 0
    scale = float(time_scale) if time_scale and time_scale > 0 else 1.0

    for seg in timed_segments:
        speaker = str(seg.get("speaker") or "SPEAKER")
        text = strip_tts_markup(str(seg.get("text") or ""))
        if not text:
            continue
        seg_s = max(0.0, float(seg.get("start", 0.0)) * scale)
        seg_e = max(seg_s + 0.05, float(seg.get("end", seg_s + 0.5)) * scale)
        seg_dur = seg_e - seg_s

        sents = split_into_sentences(text)
        if not sents:
            continue

        sent_lens = [max(1, len(s)) for s in sents]
        tot_sent_chars = sum(sent_lens)
        cur_s = seg_s

        for sent, slen in zip(sents, sent_lens):
            s_dur = seg_dur * (slen / tot_sent_chars)
            s_end = min(seg_e, cur_s + s_dur)
            raw_tokens = sent.split()
            tok_items: List[Dict[str, Any]] = []
            for tok in raw_tokens:
                if tok in ("—", "–", "-"):
                    if tok_items:
                        tok_items[-1]["trail_dash"] = True
                    continue
                tok_items.append({"text": tok, "trail_dash": False})
            if not tok_items:
                cur_s = s_end
                continue

            w_lens = [max(1, len(t["text"])) for t in tok_items]
            tot_w = sum(w_lens)
            cur_w = cur_s
            words: List[AlignedWord] = []
            for item, wl in zip(tok_items, w_lens):
                w_dur = max(0.04, (s_end - cur_s) * (wl / tot_w))
                w_end = min(s_end, cur_w + w_dur)
                disp = item["text"] + (" —" if item["trail_dash"] else "")
                words.append(AlignedWord(text=disp, start=round(cur_w, 3), end=round(max(cur_w + 0.04, w_end), 3)))
                cur_w = w_end

            cues.append(
                AlignedCue(
                    cue_id=cue_idx,
                    start=words[0].start,
                    end=words[-1].end,
                    speaker=speaker,
                    text=" ".join(w.text for w in words),
                    words=words,
                )
            )
            cue_idx += 1
            cur_s = s_end

    return cues


def merge_search_windows(
    windows: Sequence[Tuple[float, float]],
    *,
    gap_threshold: float = 18.0,
) -> List[Tuple[float, float]]:
    """Merge overlapping or nearby ``(start, end)`` search windows."""
    valid = sorted((max(0.0, float(a)), max(0.0, float(b))) for a, b in windows if b > a)
    if not valid:
        return []
    merged: List[List[float]] = [[valid[0][0], valid[0][1]]]
    for a, b in valid[1:]:
        if a <= merged[-1][1] + gap_threshold:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(round(x[0], 3), round(x[1], 3)) for x in merged]


def align_cues_in_local_window(
    target_cues: Sequence[AlignedCue],
    window_asr_words: Sequence[Dict[str, Any]],
    *,
    prefix_cues: Sequence[AlignedCue] = (),
    suffix_cues: Sequence[AlignedCue] = (),
) -> Tuple[List[AlignedWord], float, Optional[float], Optional[float]]:
    """Align ``target_cues`` against ASR words from a padded local audio window.

    Optional ``prefix_cues`` and ``suffix_cues`` act as context anchors so even
    very short beats (e.g. 3–5 words) lock onto the exact occurrence inside the
    window without drifting into surrounding padding.

    Returns ``(aligned_target_words, match_ratio, prev_asr_word_end, next_asr_word_start)``.
    """
    all_gt: List[Dict[str, Any]] = []
    target_start_idx = 0
    target_end_idx = 0

    def _append_cues(cue_seq: Sequence[AlignedCue]) -> None:
        for cue in cue_seq:
            for w in cue.words:
                clean = w.text.strip()
                if not clean:
                    continue
                all_gt.append({"text": clean, "n": _norm_match(clean)})

    _append_cues(prefix_cues)
    target_start_idx = len(all_gt)
    _append_cues(target_cues)
    target_end_idx = len(all_gt)
    _append_cues(suffix_cues)

    target_count = target_end_idx - target_start_idx
    if target_count <= 0:
        return [], 0.0, None, None

    aw = [w for w in window_asr_words if w.get("n")]
    if not aw:
        return [], 0.0, None, None

    a_seq = [_norm_match(w["w"]) for w in aw]
    g_seq = [g["n"] for g in all_gt]
    sm = difflib.SequenceMatcher(None, g_seq, a_seq, autojunk=False)

    aligned_opt: List[Optional[Tuple[float, float]]] = [None] * len(all_gt)
    matched_target_tokens = 0
    first_target_j: Optional[int] = None
    last_target_j: Optional[int] = None

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                gi = i1 + k
                aj = j1 + k
                aligned_opt[gi] = (float(aw[aj]["s"]), float(aw[aj]["e"]))
                if target_start_idx <= gi < target_end_idx:
                    matched_target_tokens += 1
                    if first_target_j is None or aj < first_target_j:
                        first_target_j = aj
                    if last_target_j is None or aj > last_target_j:
                        last_target_j = aj
        elif tag == "replace":
            # Only accept replace spans bounded by reasonable length ratio (skip huge padding mismatches)
            g_len = i2 - i1
            a_len = j2 - j1
            if a_len <= max(4, g_len * 3):
                span_s = float(aw[j1]["s"])
                span_e = float(aw[j2 - 1]["e"])
                if span_e <= span_s:
                    span_e = span_s + 0.1 * g_len
                sub = all_gt[i1:i2]
                lens = [max(1, len(x["n"]) or len(x["text"])) for x in sub]
                tot = sum(lens)
                cur = span_s
                for idx, L in enumerate(lens):
                    part = (span_e - span_s) * (L / tot)
                    gi = i1 + idx
                    aligned_opt[gi] = (cur, cur + part)
                    if target_start_idx <= gi < target_end_idx:
                        if first_target_j is None or j1 < first_target_j:
                            first_target_j = j1
                        if last_target_j is None or (j2 - 1) > last_target_j:
                            last_target_j = j2 - 1
                    cur += part

    match_ratio = matched_target_tokens / max(1, target_count)
    # Require at least one anchored target token
    if not any(aligned_opt[i] is not None for i in range(target_start_idx, target_end_idx)):
        return [], 0.0, None, None

    # Interpolate any unanchored tokens inside [target_start_idx, target_end_idx)
    for i in range(target_start_idx, target_end_idx):
        if aligned_opt[i] is not None:
            continue
        p = i - 1
        while p >= 0 and aligned_opt[p] is None:
            p -= 1
        q = i + 1
        while q < len(all_gt) and aligned_opt[q] is None:
            q += 1
        if p >= 0 and q < len(all_gt):
            lo = aligned_opt[p][1]  # type: ignore[index]
            hi = aligned_opt[q][0]  # type: ignore[index]
            if hi <= lo:
                hi = lo + 0.12 * (q - p - 1)
            step = (hi - lo) / (q - p - 1)
            pos = i - p - 1
            aligned_opt[i] = (lo + pos * step, lo + (pos + 1) * step)
        elif p >= 0:
            prev_e = aligned_opt[p][1]  # type: ignore[index]
            step = 0.22
            pos = i - p - 1
            aligned_opt[i] = (prev_e + pos * step, prev_e + (pos + 1) * step)
        elif q < len(all_gt):
            next_s = aligned_opt[q][0]  # type: ignore[index]
            step = 0.22
            dist = q - i
            aligned_opt[i] = (max(0.0, next_s - dist * step), max(0.04, next_s - (dist - 1) * step))

    out_words: List[AlignedWord] = []
    for i in range(target_start_idx, target_end_idx):
        span = aligned_opt[i]
        assert span is not None
        s, e = span
        out_words.append(AlignedWord(text=all_gt[i]["text"], start=round(s, 3), end=round(max(s + 0.04, e), 3)))

    prev_asr_end = float(aw[first_target_j - 1]["e"]) if (first_target_j is not None and first_target_j > 0) else None
    next_asr_start = (
        float(aw[last_target_j + 1]["s"])
        if (last_target_j is not None and last_target_j + 1 < len(aw))
        else None
    )
    return out_words, round(match_ratio, 3), prev_asr_end, next_asr_start


def run_faster_whisper_words(
    wav_path: Path,
    *,
    language: Optional[str] = None,
    model_size: str = "base",
    compute_type: str = "int8",
    cpu_threads: int = 4,
    time_offset: float = 0.0,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Tuple[List[Dict[str, Any]], float]:
    """Run faster-whisper on 16kHz WAV and return (word_list, total_audio_duration)."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is required to align subtitles to the final dubbed video"
        ) from exc

    if progress_callback:
        progress_callback(0.05, f"Загружаю Whisper ({model_size})…")

    lang = (language or "").strip().lower()
    if lang in ("", "auto"):
        lang = None

    model = WhisperModel(
        model_size,
        device="cpu",
        compute_type=compute_type,
        cpu_threads=max(1, int(cpu_threads)),
    )
    segments_iter, info = model.transcribe(
        str(wav_path),
        language=lang,
        beam_size=5,
        vad_filter=True,
        word_timestamps=True,
        condition_on_previous_text=False,
    )
    total_dur = float(getattr(info, "duration", 0.0) or 0.0)
    words: List[Dict[str, Any]] = []
    last_reported = 0.0
    off = float(time_offset or 0.0)

    for seg in segments_iter:
        for w in seg.words or []:
            txt = (w.word or "").strip()
            if not txt:
                continue
            s = max(0.0, float(w.start)) + off
            e = max(s + 0.02, float(w.end) + off)
            words.append({"w": txt, "s": round(s, 3), "e": round(e, 3), "n": _norm_token(txt)})
        if progress_callback and total_dur > 0:
            frac = min(0.95, float(seg.end) / total_dur)
            if frac - last_reported >= 0.05:
                last_reported = frac
                progress_callback(frac, f"Синхронизирую аудио ({int(frac * 100)}%)…")

    if progress_callback:
        progress_callback(1.0, "Выравнивание аудио завершено")
    return words, total_dur


def align_segments_to_asr_words(
    gt_segments: Sequence[Dict[str, Any]],
    asr_words: Sequence[Dict[str, Any]],
    total_duration: float,
) -> List[AlignedCue]:
    """Monotonically align clean ground-truth translated segments to final-audio ASR words.

    ``gt_segments`` is a sequence of dicts with ``text`` and optional ``speaker``.
    Returns sentence-level ``AlignedCue`` items whose timestamps match the actual
    audio of the dubbed video while preserving exact ground-truth orthography.
    """
    # 1. Expand ground-truth segments into sentence records + flat display token list
    sent_records: List[Dict[str, Any]] = []
    flat_gt: List[Dict[str, Any]] = []

    for seg in gt_segments:
        speaker = str(seg.get("speaker") or "SPEAKER")
        text = strip_tts_markup(str(seg.get("text") or ""))
        if not text:
            continue
        for sent in split_into_sentences(text):
            raw_tokens = sent.split()
            start_idx = len(flat_gt)
            for tok in raw_tokens:
                if tok in ("—", "–", "-"):
                    if len(flat_gt) > start_idx:
                        flat_gt[-1]["trail_dash"] = True
                    continue
                flat_gt.append(
                    {
                        "text": tok,
                        "n": _norm_match(tok),
                        "trail_dash": False,
                    }
                )
            end_idx = len(flat_gt)
            if end_idx > start_idx:
                sent_records.append(
                    {
                        "speaker": speaker,
                        "text": sent,
                        "tok_start": start_idx,
                        "tok_end": end_idx,
                    }
                )

    if not flat_gt:
        return []

    aw = [w for w in asr_words if w.get("n")]
    if not aw:
        # Fallback: proportional distribution over total_duration if ASR produced no words
        dur = max(1.0, float(total_duration or len(flat_gt) * 0.4))
        total_chars = sum(max(1, len(g["text"])) for g in flat_gt)
        cur = 0.0
        aligned: List[Tuple[float, float]] = []
        for g in flat_gt:
            span = dur * (max(1, len(g["text"])) / total_chars)
            aligned.append((cur, cur + span))
            cur += span
    else:
        a_seq = [_norm_match(w["w"]) for w in aw]
        g_seq = [g["n"] for g in flat_gt]
        sm = difflib.SequenceMatcher(None, g_seq, a_seq, autojunk=False)
        aligned_opt: List[Optional[Tuple[float, float]]] = [None] * len(flat_gt)

        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for k in range(i2 - i1):
                    w = aw[j1 + k]
                    aligned_opt[i1 + k] = (float(w["s"]), float(w["e"]))
            elif tag == "replace":
                span_s = float(aw[j1]["s"])
                span_e = float(aw[j2 - 1]["e"])
                if span_e <= span_s:
                    span_e = span_s + 0.1 * max(1, i2 - i1)
                sub = flat_gt[i1:i2]
                lens = [max(1, len(x["n"]) or len(x["text"])) for x in sub]
                tot = sum(lens)
                cur = span_s
                for idx, L in enumerate(lens):
                    part = (span_e - span_s) * (L / tot)
                    aligned_opt[i1 + idx] = (cur, cur + part)
                    cur += part

        # Interpolate any unmatched GT tokens between nearest anchors
        n_gt = len(flat_gt)
        max_t = max(float(total_duration or 0.0), float(aw[-1]["e"]))
        for i in range(n_gt):
            if aligned_opt[i] is not None:
                continue
            p = i - 1
            while p >= 0 and aligned_opt[p] is None:
                p -= 1
            q = i + 1
            while q < n_gt and aligned_opt[q] is None:
                q += 1
            lo = aligned_opt[p][1] if p >= 0 else 0.0
            hi = aligned_opt[q][0] if q < n_gt else max_t
            if hi <= lo:
                hi = lo + 0.12 * (q - p - 1)
            count = q - p - 1
            pos = i - p - 1
            step = (hi - lo) / count
            aligned_opt[i] = (lo + pos * step, lo + (pos + 1) * step)

        aligned = [(a[0], max(a[0] + 0.04, a[1])) for a in aligned_opt if a is not None]

    # 2. Rebuild AlignedCues from sentence records
    cues: List[AlignedCue] = []
    for idx, rec in enumerate(sent_records):
        words: List[AlignedWord] = []
        for ti in range(rec["tok_start"], rec["tok_end"]):
            item = flat_gt[ti]
            s, e = aligned[ti]
            disp = item["text"] + (" —" if item["trail_dash"] else "")
            words.append(AlignedWord(text=disp, start=round(s, 3), end=round(e, 3)))
        if not words:
            continue
        cues.append(
            AlignedCue(
                cue_id=idx,
                start=words[0].start,
                end=words[-1].end,
                speaker=rec["speaker"],
                text=" ".join(w.text for w in words),
                words=words,
            )
        )
    return cues


def video_fingerprint(video_path: Path) -> str:
    """Fast content fingerprint for alignment cache keying (size + head/tail bytes)."""
    st = video_path.stat()
    h = hashlib.sha256()
    h.update(f"{video_path.name}:{st.st_size}:{int(st.st_mtime)}".encode("utf-8"))
    with video_path.open("rb") as f:
        h.update(f.read(65536))
        if st.st_size > 65536:
            f.seek(max(0, st.st_size - 65536))
            h.update(f.read(65536))
    return h.hexdigest()[:12]


def load_or_build_aligned_cues(
    video_path: Path,
    gt_segments: Sequence[Dict[str, Any]],
    cache_dir: Path,
    *,
    language: Optional[str] = None,
    wav_out_path: Optional[Path] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Tuple[List[AlignedCue], Path, float]:
    """Load cached alignment for ``video_path`` or run Whisper + monotone alignment.

    Also guarantees a 16kHz mono WAV exists at ``wav_out_path`` for silence snapping.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    fp = video_fingerprint(video_path)
    cache_json = cache_dir / f"_aligned_{fp}.json"
    wav_path = wav_out_path or (cache_dir / f"_audio_{fp}_16k.wav")

    if not wav_path.exists():
        if progress_callback:
            progress_callback(0.02, "Извлекаю аудиодорожку финального видео…")
        extract_mono_wav_16k(video_path, wav_path)

    if cache_json.exists():
        try:
            payload = json.loads(cache_json.read_text(encoding="utf-8"))
            cues = [AlignedCue.from_dict(c) for c in payload.get("cues") or []]
            total_dur = float(payload.get("duration") or 0.0)
            if cues:
                if progress_callback:
                    progress_callback(1.0, "Использован кэш синхронизации субтитров")
                return cues, wav_path, total_dur
        except Exception as exc:
            logger.warning("Failed to read alignment cache %s: %s", cache_json, exc)

    asr_words, total_dur = run_faster_whisper_words(
        wav_path,
        language=language,
        model_size="base",
        progress_callback=progress_callback,
    )
    cues = align_segments_to_asr_words(gt_segments, asr_words, total_dur)

    try:
        cache_json.write_text(
            json.dumps(
                {"fingerprint": fp, "duration": total_dur, "cues": [c.to_dict() for c in cues]},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    except OSError as exc:
        logger.warning("Failed to write alignment cache %s: %s", cache_json, exc)

    return cues, wav_path, total_dur


class WavEnergyIndex:
    """Fast 10ms RMS energy lookup over a 16kHz mono WAV (full or local slice)."""

    def __init__(self, wav_path: Path, bin_ms: int = 10, offset_sec: float = 0.0):
        self.bin_sec = bin_ms / 1000.0
        self.offset_sec = float(offset_sec)
        with wave.open(str(wav_path), "rb") as wf:
            self.sr = wf.getframerate()
            n_frames = wf.getnframes()
            raw = np.frombuffer(wf.readframes(n_frames), dtype=np.int16).astype(np.float32) / 32768.0
        step = max(1, int(self.sr * self.bin_sec))
        n_bins = max(1, len(raw) // step)
        if len(raw) >= n_bins * step:
            trimmed = raw[: n_bins * step].reshape(n_bins, step)
            rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
        else:
            rms = np.array([1e-6], dtype=np.float32)
        self.db = 20.0 * np.log10(rms)
        self.duration = n_bins * self.bin_sec
        self.end_time = self.offset_sec + self.duration

    def _to_bin(self, t: float) -> int:
        rel = t - self.offset_sec
        return max(0, min(len(self.db) - 1, int(math.floor(rel / self.bin_sec))))

    def _from_bin(self, idx: int) -> float:
        return self.offset_sec + idx * self.bin_sec

    def _window_min_db_time(self, t_lo: float, t_hi: float) -> Tuple[float, float]:
        lo = self._to_bin(t_lo)
        hi = max(lo, min(len(self.db) - 1, int(math.ceil((t_hi - self.offset_sec) / self.bin_sec))))
        if hi <= lo:
            return self._from_bin(lo), float(self.db[lo])
        sub = self.db[lo : hi + 1]
        best_rel = int(np.argmin(sub))
        best_idx = lo + best_rel
        return self.offset_sec + (best_idx + 0.5) * self.bin_sec, float(sub[best_rel])

    def snap_start(self, word_start: float, prev_word_end: Optional[float] = None) -> float:
        """Find cleanest silence just before ``word_start`` without bleeding previous word."""
        earliest = max(self.offset_sec, word_start - 0.30)
        if prev_word_end is not None and prev_word_end < word_start:
            earliest = max(earliest, prev_word_end + 0.03)
        latest = min(self.end_time, word_start + 0.04)
        if latest <= earliest:
            return max(self.offset_sec, word_start - 0.05)

        t_min, db_min = self._window_min_db_time(earliest, latest)
        if db_min > -36.0:
            return round(t_min, 3)

        hi = self._to_bin(word_start)
        lo = self._to_bin(earliest)
        onset_idx = hi
        for k in range(hi, lo - 1, -1):
            if self.db[k] < -42.0:
                onset_idx = k
                break
        lead_bins = int(0.08 / self.bin_sec)
        target_idx = max(lo, onset_idx - lead_bins)
        return round(self._from_bin(target_idx), 3)

    def snap_end(self, word_end: float, next_word_start: Optional[float] = None) -> float:
        """Find cleanest silence just after ``word_end`` without bleeding next word."""
        earliest = max(self.offset_sec, word_end - 0.03)
        latest = min(self.end_time, word_end + 0.42)
        if next_word_start is not None and next_word_start > word_end:
            latest = min(latest, next_word_start - 0.04)
        if latest <= earliest:
            return min(self.end_time, word_end + 0.08)

        t_min, db_min = self._window_min_db_time(earliest, latest)
        if db_min > -36.0:
            return round(t_min, 3)

        lo = self._to_bin(word_end)
        hi = self._to_bin(latest)
        drop_idx = lo
        for k in range(lo, hi + 1):
            if self.db[k] < -42.0:
                drop_idx = k
                break
        tail_bins = int(0.16 / self.bin_sec)
        target_idx = min(hi, drop_idx + tail_bins)
        return round(self._from_bin(target_idx), 3)


# -------------------- Subtitle Chunking & Writers --------------------


def is_bad_end(token_text: str) -> bool:
    if token_text.endswith(("—", "–")):
        return True
    cleaned = token_text.lower().strip("«»\"'.,!?;:()—–-")
    return cleaned in BAD_END_WORDS


def wrap_two_lines(text: str, max_line: int) -> str:
    """Wrap text into 1 or 2 visually balanced lines without dangling prepositions."""
    if len(text) <= max_line:
        return text
    toks = text.split()
    if len(toks) <= 1:
        return text
    best: Optional[Tuple[Tuple[int, int], str]] = None
    for k in range(1, len(toks)):
        l1 = " ".join(toks[:k])
        l2 = " ".join(toks[k:])
        if len(l1) > max_line + 6 or len(l2) > max_line + 6:
            continue
        pen = abs(len(l1) - len(l2))
        if is_bad_end(toks[k - 1]):
            pen += 28
        if toks[k - 1].endswith((",", ".", ":", ";", "?", "!")):
            pen -= 12
        score = (pen, max(len(l1), len(l2)))
        if best is None or score < best[0]:
            best = (score, l1 + "\n" + l2)
    return best[1] if best else text


def chunk_words_standard(
    words: Sequence[AlignedWord],
    *,
    max_line_chars: int = 44,
    max_lines: int = 2,
    max_dur: float = 5.2,
) -> List[Dict[str, Any]]:
    """Group aligned words into clean 1-2 line subtitle cues."""
    if not words:
        return []
    max_total = max_line_chars * max_lines
    raw_groups: List[List[AlignedWord]] = []
    cur: List[AlignedWord] = []

    for w in words:
        if cur:
            cand = " ".join(x.text for x in cur) + " " + w.text
            gap = w.start - cur[-1].end
            dur = w.end - cur[0].start
            prev_end = cur[-1].text.endswith((".", "!", "?"))
            prev_soft = cur[-1].text.endswith((",", ":", ";"))
            should_break = (
                len(cand) > max_total
                or (dur > max_dur and len(cur) >= 4)
                or (prev_end and (len(cur) >= 3 or dur >= 1.6))
                or (gap > 0.55 and len(cur) >= 3)
                or (prev_soft and len(cand) > max_line_chars + 14)
            )
            if should_break:
                raw_groups.append(cur)
                cur = []
        cur.append(w)
    if cur:
        raw_groups.append(cur)

    # Pull dangling prepositions/conjunctions to start of next cue
    for i in range(len(raw_groups) - 1):
        while len(raw_groups[i]) > 2 and is_bad_end(raw_groups[i][-1].text):
            raw_groups[i + 1].insert(0, raw_groups[i].pop())

    cues: List[Dict[str, Any]] = []
    for buf in raw_groups:
        txt = " ".join(x.text for x in buf)
        cues.append(
            {
                "s": buf[0].start,
                "e": buf[-1].end,
                "text": wrap_two_lines(txt, max_line_chars),
                "words": buf,
            }
        )
    for i in range(len(cues) - 1):
        if cues[i]["e"] > cues[i + 1]["s"] - 0.03:
            cues[i]["e"] = max(cues[i]["s"] + 0.18, cues[i + 1]["s"] - 0.03)
        elif cues[i + 1]["s"] - cues[i]["e"] < 0.22:
            cues[i]["e"] = cues[i + 1]["s"] - 0.03
    return cues


def chunk_words_kinetic(
    words: Sequence[AlignedWord],
    *,
    max_line_chars: int = 24,
    max_words: int = 5,
) -> List[Dict[str, Any]]:
    """Group aligned words into punchy semantic chunks for kinetic active-word captions."""
    if not words:
        return []
    groups: List[List[AlignedWord]] = []
    cur: List[AlignedWord] = []
    max_total = max_line_chars * 2 - 4

    for w in words:
        if cur:
            cand = " ".join(x.text for x in cur) + " " + w.text
            prev_end = cur[-1].text.endswith((".", "!", "?"))
            prev_soft = cur[-1].text.endswith((",", ":", ";"))
            gap = w.start - cur[-1].end
            if (
                len(cur) >= max_words
                or len(cand) > max_total
                or (prev_end and len(cur) >= 2)
                or (prev_soft and len(cur) >= 3)
                or (gap > 0.45 and len(cur) >= 2)
            ):
                groups.append(cur)
                cur = []
        cur.append(w)
    if cur:
        groups.append(cur)

    # Avoid ending a chunk with a dangling preposition (unless single-word)
    for i in range(len(groups) - 1):
        while len(groups[i]) > 1 and is_bad_end(groups[i][-1].text):
            groups[i + 1].insert(0, groups[i].pop())

    # Merge tiny 1-word trailing orphans when close in time
    merged: List[List[AlignedWord]] = []
    for g in groups:
        if merged and len(g) == 1:
            comb = " ".join(x.text for x in merged[-1] + g)
            if len(comb) <= max_total + 8 and (g[0].start - merged[-1][-1].end) < 0.45:
                merged[-1].extend(g)
                continue
        merged.append(g)

    chunks: List[Dict[str, Any]] = []
    for buf in merged:
        txt = " ".join(x.text for x in buf)
        wrapped = wrap_two_lines(txt, max_line_chars)
        lines = wrapped.split("\n")
        if len(lines) == 2:
            line1_words = [t for t in lines[0].split() if t not in ("—", "–", "-")]
            split_at = len(line1_words)
        else:
            split_at = len(buf)
        chunks.append(
            {
                "s": buf[0].start,
                "e": buf[-1].end,
                "text": wrapped,
                "words": buf,
                "split_at": split_at,
            }
        )
    return chunks


def format_srt_time(sec: float) -> str:
    ms = max(0, int(round(sec * 1000)))
    h = ms // 3600000
    m = (ms % 3600000) // 60000
    s = (ms % 60000) // 1000
    r = ms % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{r:03d}"


def format_ass_time(sec: float) -> str:
    cs = max(0, int(round(sec * 100)))
    h = cs // 360000
    m = (cs % 360000) // 6000
    s = (cs % 6000) // 100
    r = cs % 100
    return f"{h}:{m:02d}:{s:02d}.{r:02d}"


def write_srt(cues: Sequence[Dict[str, Any]], path: Path) -> None:
    lines: List[str] = []
    for idx, c in enumerate(cues, 1):
        lines.append(f"{idx}\n{format_srt_time(c['s'])} --> {format_srt_time(c['e'])}\n{c['text']}\n")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_ass_standard(
    cues: Sequence[Dict[str, Any]],
    path: Path,
    *,
    width: int,
    height: int,
    is_vertical: bool,
    font_family: str = "Lato",
) -> None:
    """Write adaptive standard ASS subtitles for narrative clips (16:9, 9:16, or original)."""
    if is_vertical:
        font_size = max(36, int(round(width * 0.044)))  # ~48px on 1080x1920
        margin_x = max(44, int(round(width * 0.055)))
        pos_y = int(round(height * 0.798))  # clean caption band below square window
        alignment = 5
        margin_v = 0
        outline = 3.2
    else:
        font_size = max(32, int(round(height * 0.046)))  # ~50px on 1920x1080
        margin_x = max(60, int(round(width * 0.058)))
        pos_y = None
        alignment = 2
        margin_v = max(32, int(round(height * 0.05)))
        outline = 2.8

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {width}\n"
        f"PlayResY: {height}\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{font_family},{font_size},&H00FFFFFF,&H00FFFFFF,&H00120A06,&HA0000000,"
        f"-1,0,0,0,100,100,0.4,0,1,{outline:.1f},1.8,{alignment},{margin_x},{margin_x},{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    events: List[str] = []
    for c in cues:
        txt = str(c["text"]).replace("\n", "\\N")
        prefix = f"{{\\pos({width // 2},{pos_y})}}" if pos_y is not None else ""
        events.append(
            f"Dialogue: 0,{format_ass_time(c['s'])},{format_ass_time(c['e'])},Default,,0,0,0,,{prefix}{txt}"
        )
    path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")


def write_ass_kinetic(
    chunks: Sequence[Dict[str, Any]],
    path: Path,
    *,
    width: int,
    height: int,
    is_vertical: bool,
    font_family: str = "Lato Black",
) -> None:
    """Write adaptive word-highlighted kinetic ASS subtitles for hook videos (vertical or horizontal)."""
    if is_vertical:
        font_size = max(40, int(round(width * 0.048)))  # 52px on 1080x1920
        margin_x = max(44, int(round(width * 0.05)))
        pos_x, pos_y = width // 2, int(round(height * 0.799))  # y=1535 on 1920
        outline = 3.4
    else:
        font_size = max(36, int(round(height * 0.054)))  # 58px on 1920x1080
        margin_x = max(80, int(round(width * 0.06)))
        pos_x, pos_y = width // 2, int(round(height * 0.885))  # y=956 on 1080 (over bottom scrim)
        outline = 3.2

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {width}\n"
        f"PlayResY: {height}\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Kinetic,{font_family},{font_size},&H00FFFFFF,&H0066D1FF,&H00160A06,&HB0000000,"
        f"0,0,0,0,100,100,0.4,0,1,{outline:.1f},2.0,5,{margin_x},{margin_x},0,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    events: List[str] = []
    for idx, ch in enumerate(chunks):
        words: List[AlignedWord] = ch["words"]
        split_at = int(ch.get("split_at", len(words)))
        chunk_end = float(ch["e"])
        if idx + 1 < len(chunks) and float(chunks[idx + 1]["s"]) - chunk_end < 0.18:
            chunk_end = max(chunk_end, float(chunks[idx + 1]["s"]) - 0.02)

        for wi, w in enumerate(words):
            t_a = w.start if wi > 0 else float(ch["s"])
            t_b = words[wi + 1].start if wi + 1 < len(words) else chunk_end
            if t_b <= t_a + 0.02:
                t_b = t_a + 0.05

            parts: List[str] = []
            for j, wj in enumerate(words):
                tok = wj.text
                if j == wi:
                    tok = "{\\c&H0066D1FF&}" + tok + "{\\c&H00FFFFFF&}"
                parts.append(tok)

            if 0 < split_at < len(parts):
                disp = " ".join(parts[:split_at]) + "\\N" + " ".join(parts[split_at:])
            else:
                disp = " ".join(parts)

            events.append(
                f"Dialogue: 0,{format_ass_time(t_a)},{format_ass_time(t_b)},Kinetic,,0,0,0,,"
                f"{{\\pos({pos_x},{pos_y})}}{disp}"
            )
    path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
