"""Orchestrator service for AI narrative clips and hook trailer generation."""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from sqlalchemy.orm import Session

from ...database.models import NarrativeClipJob, Project, ProjectStatus, Segment
from ...database.session import get_db_session
from ..object_storage import get_object_storage
from ..project_manager import ProjectManager
from ..settings_service import apply_api_keys_to_env
from .alignment import (
    WavEnergyIndex,
    align_cues_in_local_window,
    build_cues_from_timed_segments,
    extract_wav_slice_16k,
    load_or_build_aligned_cues,
    merge_search_windows,
    parse_srt_file,
    run_faster_whisper_words,
    strip_tts_markup,
    video_fingerprint,
)
from .models import (
    AlignedCue,
    AlignedWord,
    DEFAULT_BRAND_URL,
    GenerateClipsOptions,
    NarrativePlan,
)
from .planner import plan_narrative_clips
from .renderer import (
    RenderCancelledError,
    probe_video_stream,
    render_hook_video,
    render_narrative_clip,
    resolve_target_canvas,
)

logger = logging.getLogger(__name__)


def _fmt_mmss(sec: float) -> str:
    s = max(0, int(round(sec)))
    m, r = divmod(s, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}:{m:02d}:{r:02d}"
    return f"{m:02d}:{r:02d}"


def resolve_brand_url(project: Project, explicit_url: str = "") -> str:
    """Resolve CTA URL: explicit override -> published ИИ Борщ link -> default."""
    if explicit_url and explicit_url.strip():
        return explicit_url.strip()
    cfg = project.config or {}
    borsch = cfg.get("borsch") if isinstance(cfg, dict) else None
    if isinstance(borsch, dict):
        url = str(borsch.get("url") or "").strip()
        if url:
            return url
    return DEFAULT_BRAND_URL


def _resolve_result_video(project_id: str, project: Project) -> Path:
    pm = ProjectManager(project_id)
    target_lang = (project.config or {}).get("targetLang", "ru")

    candidate = pm.get_result_video_path(target_lang)
    if candidate.exists():
        return candidate
    if pm.results_dir.exists():
        videos = sorted(pm.results_dir.glob("*.mp4"))
        if videos:
            return videos[0]

    store = get_object_storage()
    if store.is_enabled():
        restored = store.ensure_local_result_video(project_id, project)
        if restored and restored.exists():
            return restored

    raise FileNotFoundError("Финальное дублированное видео не найдено (ни локально, ни в S3).")


def _load_report_segment_texts(project_id: str, project: Project) -> List[Dict[str, Any]]:
    pm = ProjectManager(project_id)
    report_json = pm.artifacts_dir / "report.json"
    if not report_json.exists():
        try:
            store = get_object_storage()
            if store.is_enabled():
                restored = store.ensure_local_report(project_id, project, kind="json")
                if restored:
                    report_json = restored
        except Exception as exc:
            logger.debug("Could not restore report.json for %s: %s", project_id, exc)

    if not report_json.exists():
        return []
    try:
        data = json.loads(report_json.read_text(encoding="utf-8"))
        out: List[Dict[str, Any]] = []
        for s in data.get("segments") or []:
            txt = strip_tts_markup(str(s.get("text") or ""))
            if txt:
                out.append({"speaker": str(s.get("speaker") or "SPEAKER"), "text": txt})
        return out
    except Exception as exc:
        logger.warning("Failed reading report.json for %s: %s", project_id, exc)
        return []


def load_artifact_cues(
    project_id: str,
    project: Project,
    db: Session,
    *,
    video_path: Path,
    result_duration: float,
) -> Tuple[List[AlignedCue], str, bool, List[Dict[str, Any]]]:
    """Load transcript cues directly from existing dubbing artifacts (zero ASR / zero audio extraction).

    Priority:
      1. ``artifacts/timing_map.json`` (result-timed, persisted for new dubs)
      2. ``results/*_<lang>.result.srt`` (explicitly result-timed SRT)
      3. Cached ``clips/_cache/_aligned_<fp>.json`` (word-level aligned cache)
      4. DB ``Segment`` rows (+ clean text from ``report.json`` if available) or
         source-timed ``results/*_<lang>.srt`` (scaled proportionally to result_duration)

    Returns ``(cues, alignment_mode, is_result_timed, gt_segments_for_fallback)``.
    """
    pm = ProjectManager(project_id)
    target_lang = (project.config or {}).get("targetLang", "ru")

    # 1. timing_map.json (local or S3)
    timing_map_path = pm.artifacts_dir / "timing_map.json"
    if not timing_map_path.exists():
        try:
            store = get_object_storage()
            if store.is_enabled():
                restored = store.ensure_local_timing_map(project_id, project)
                if restored:
                    timing_map_path = restored
        except Exception as exc:
            logger.debug("Could not restore timing_map.json for %s: %s", project_id, exc)

    if timing_map_path.exists():
        try:
            payload = json.loads(timing_map_path.read_text(encoding="utf-8"))
            segs = payload.get("segments") or []
            cues = build_cues_from_timed_segments(segs)
            if cues:
                return cues, "timing_map", True, segs
        except Exception as exc:
            logger.warning("Failed reading timing_map.json for %s: %s", project_id, exc)

    # 2. Explicitly result-timed *.result.srt (local or S3)
    result_srt = pm.get_result_timed_subtitles_path(target_lang, "srt")
    if not result_srt.exists() and pm.results_dir.exists():
        matches = list(pm.results_dir.glob(f"*_{target_lang}.result.srt"))
        if matches:
            result_srt = matches[0]
    if not result_srt.exists():
        try:
            store = get_object_storage()
            if store.is_enabled():
                restored = store.ensure_local_result_timed_subtitle(project_id, project, target_lang, "srt")
                if restored:
                    result_srt = restored
        except Exception as exc:
            logger.debug("Could not restore result.srt for %s: %s", project_id, exc)

    if result_srt.exists():
        entries = parse_srt_file(result_srt)
        cues = build_cues_from_timed_segments(entries)
        if cues:
            return cues, "result_srt", True, entries

    # 3. Cached alignment JSON from a previous run on this exact video
    cache_dir = pm.clips_dir / "_cache"
    fp = video_fingerprint(video_path)
    cache_json = cache_dir / f"_aligned_{fp}.json"
    if cache_json.exists():
        try:
            payload = json.loads(cache_json.read_text(encoding="utf-8"))
            cues = [AlignedCue.from_dict(c) for c in payload.get("cues") or []]
            if cues:
                gt = [{"speaker": c.speaker, "text": c.text} for c in cues]
                return cues, "cache", True, gt
        except Exception as exc:
            logger.warning("Failed reading alignment cache %s: %s", cache_json, exc)

    # 4. Legacy artifacts (source-timed DB segments / report.json / _ru.srt)
    source_dur = float(project.source_duration or 0.0)
    time_scale = (result_duration / source_dur) if (source_dur > 0 and result_duration > 0) else 1.0

    report_segs = _load_report_segment_texts(project_id, project)
    db_rows = (
        db.query(Segment)
        .filter(Segment.project_id == project_id)
        .order_by(Segment.sequence.asc(), Segment.start_time.asc())
        .all()
    )
    active_rows = [r for r in db_rows if not r.is_muted]

    if active_rows:
        timed_segs: List[Dict[str, Any]] = []
        use_report_text = len(report_segs) == len(active_rows)
        for idx, r in enumerate(active_rows):
            txt = (
                report_segs[idx]["text"]
                if use_report_text
                else strip_tts_markup(r.translated_text or r.original_text or "")
            )
            if not txt:
                continue
            timed_segs.append(
                {
                    "speaker": r.speaker or "SPEAKER",
                    "start": float(r.start_time),
                    "end": float(r.end_time),
                    "text": txt,
                }
            )
        cues = build_cues_from_timed_segments(timed_segs, time_scale=time_scale)
        if cues:
            gt = report_segs if report_segs else timed_segs
            return cues, "local_window_asr", False, gt

    # Fallback to source-timed translated SRT
    srt_path = pm.get_result_subtitles_path(target_lang, "srt")
    if not srt_path.exists() and pm.results_dir.exists():
        matches = list(pm.results_dir.glob(f"*_{target_lang}.srt"))
        if matches:
            srt_path = matches[0]
    if not srt_path.exists():
        try:
            store = get_object_storage()
            if store.is_enabled():
                restored = store.ensure_local_subtitle(project_id, project, target_lang, "srt")
                if restored:
                    srt_path = restored
        except Exception:
            pass
    if srt_path.exists():
        entries = parse_srt_file(srt_path)
        if entries:
            srt_end = max(e["end"] for e in entries)
            scale = (result_duration / srt_end) if (srt_end > 0 and result_duration > 0 and abs(srt_end - result_duration) > 5.0) else 1.0
            cues = build_cues_from_timed_segments(entries, time_scale=scale)
            if cues:
                gt = report_segs if report_segs else entries
                return cues, "local_window_asr", False, gt

    raise RuntimeError("Не найден переведённый транскрипт проекта в артефактах.")


def _shift_words_to_local_timeline(
    span_words_list: Sequence[Tuple[List[AlignedWord], Tuple[float, float]]],
) -> List[AlignedWord]:
    """Shift aligned words from one or more ``(words, (t0, t1))`` spans onto 0-based clip timeline."""
    out: List[AlignedWord] = []
    offset = 0.0
    for words, (t0, t1) in span_words_list:
        dur = max(0.05, t1 - t0)
        for w in words:
            ws = max(0.0, w.start - t0) + offset
            we = min(dur, max(ws - offset + 0.04, w.end - t0)) + offset
            out.append(AlignedWord(text=w.text, start=round(ws, 3), end=round(we, 3)))
        offset += dur
    return out


def _snap_words_on_energy(
    words: Sequence[AlignedWord],
    energy: WavEnergyIndex,
    *,
    prev_word_end: Optional[float],
    next_word_start: Optional[float],
) -> Tuple[float, float]:
    t0 = energy.snap_start(words[0].start, prev_word_end=prev_word_end)
    t1 = energy.snap_end(words[-1].end, next_word_start=next_word_start)
    if t1 <= t0 + 0.25:
        t0 = max(energy.offset_sec, words[0].start - 0.05)
        t1 = min(energy.end_time, max(t0 + 0.3, words[-1].end + 0.08))
    return t0, t1


def _resolve_selected_ranges(
    *,
    video_path: Path,
    cues: Sequence[AlignedCue],
    plan: NarrativePlan,
    is_result_timed: bool,
    alignment_mode: str,
    source_duration: float,
    total_duration: float,
    target_lang: str,
    gt_segments: Sequence[Dict[str, Any]],
    cache_dir: Path,
    work_dir: Path,
    on_progress: Optional[Callable[[float, str], None]] = None,
    check_cancelled: Optional[Callable[[], bool]] = None,
) -> Tuple[
    Dict[Tuple[int, int], Tuple[Tuple[float, float], List[AlignedWord]]],
    str,
]:
    """Resolve exact ``((t0, t1), words)`` ONLY for the cue ranges chosen by the LLM.

    - For result-timed artifacts (``timing_map`` / ``result_srt`` / ``cache``):
      skips full-video audio extraction and skips Whisper completely on narrative clips
      (extracts only tiny local audio slices for 10ms RMS silence snapping!). For hook
      beats (typically 20–40s total), optionally runs targeted local Whisper on just
      those beats when word timings aren't already cached, giving crisp kinetic captions.
    - For legacy source-timed artifacts:
      merges local search windows around ONLY the selected clips & hook beats and runs
      Whisper only on those small windows (e.g. ~3–4 min instead of 47 min!), falling
      back to cached full-video alignment only if a local window match ratio is < 0.45.
    """
    clip_ranges: List[Tuple[int, int]] = []
    for cp in plan.clips:
        clip_ranges.extend(cp.ranges)

    hook_ranges: List[Tuple[int, int]] = []
    if plan.hook:
        for b in plan.hook.beats:
            hook_ranges.append((b.start_cue, b.end_cue))

    all_ranges_unique: List[Tuple[int, int]] = list(dict.fromkeys(clip_ranges + hook_ranges))
    resolved: Dict[Tuple[int, int], Tuple[Tuple[float, float], List[AlignedWord]]] = {}

    if not all_ranges_unique:
        return resolved, alignment_mode

    slice_dir = work_dir / "slices"
    slice_dir.mkdir(parents=True, exist_ok=True)

    # ---------- Fast Path A: Result-timed artifacts (timing_map / result_srt / cache) ----------
    if is_result_timed:
        # 1. Narrative clips: ZERO Whisper! Only extract tiny local audio slice for silence snap.
        hook_range_set = set(hook_ranges)
        non_hook_ranges = [r for r in all_ranges_unique if r not in hook_range_set or alignment_mode == "cache"]

        for idx, (s_id, e_id) in enumerate(non_hook_ranges):
            if check_cancelled and check_cancelled():
                raise RenderCancelledError("Cancelled")
            if on_progress:
                on_progress(
                    0.1 + 0.45 * (idx / max(1, len(non_hook_ranges))),
                    f"Уточняю паузы для фрагмента {idx + 1} из {len(non_hook_ranges)}…",
                )
            words: List[AlignedWord] = []
            for cid in range(s_id, e_id + 1):
                words.extend(cues[cid].words)
            win_s = max(0.0, words[0].start - 2.0)
            win_e = min(total_duration, words[-1].end + 2.0)
            wav_p, off = extract_wav_slice_16k(video_path, win_s, win_e, slice_dir / f"snap_{s_id}_{e_id}.wav")
            energy = WavEnergyIndex(wav_p, offset_sec=off)
            prev_e = cues[s_id - 1].end if s_id > 0 else None
            next_s = cues[e_id + 1].start if e_id + 1 < len(cues) else None
            t0, t1 = _snap_words_on_energy(words, energy, prev_word_end=prev_e, next_word_start=next_s)
            resolved[(s_id, e_id)] = ((t0, t1), words)

        # 2. Hook beats (when not already word-cached): tiny targeted Whisper on ~20-40s of hook beats
        pending_hook_ranges = [r for r in dict.fromkeys(hook_ranges) if r not in resolved]
        if pending_hook_ranges:
            raw_wins = [
                (
                    max(0.0, cues[s_id].start - 5.0),
                    min(total_duration, cues[e_id].end + 5.0),
                )
                for s_id, e_id in pending_hook_ranges
            ]
            merged_wins = merge_search_windows(raw_wins, gap_threshold=10.0)
            win_data: List[Tuple[float, float, WavEnergyIndex, List[Dict[str, Any]]]] = []
            for wi, (ws, we) in enumerate(merged_wins):
                if check_cancelled and check_cancelled():
                    raise RenderCancelledError("Cancelled")
                if on_progress:
                    on_progress(
                        0.60 + 0.35 * (wi / max(1, len(merged_wins))),
                        f"Выравниваю слова хук-ролика ({wi + 1}/{len(merged_wins)})…",
                    )
                wav_p, off = extract_wav_slice_16k(video_path, ws, we, slice_dir / f"hook_win_{wi}.wav")
                energy = WavEnergyIndex(wav_p, offset_sec=off)
                asr_words: List[Dict[str, Any]] = []
                try:
                    asr_words, _ = run_faster_whisper_words(
                        wav_p, language=target_lang, model_size="base", time_offset=off
                    )
                except Exception as exc:
                    logger.info("Local hook Whisper skipped (using artifact word timing): %s", exc)
                win_data.append((off, energy.end_time, energy, asr_words))

            for s_id, e_id in pending_hook_ranges:
                c_mid = 0.5 * (cues[s_id].start + cues[e_id].end)
                # Pick covering window
                chosen = min(win_data, key=lambda item: abs(0.5 * (item[0] + item[1]) - c_mid))
                _, _, energy, asr_words = chosen
                target_cues = [cues[cid] for cid in range(s_id, e_id + 1)]
                prefix = [cues[s_id - 1]] if s_id > 0 else []
                suffix = [cues[e_id + 1]] if e_id + 1 < len(cues) else []
                aligned_w, ratio, prev_e, next_s = align_cues_in_local_window(
                    target_cues, asr_words, prefix_cues=prefix, suffix_cues=suffix
                )
                if aligned_w and ratio >= 0.45:
                    t0, t1 = _snap_words_on_energy(aligned_w, energy, prev_word_end=prev_e, next_word_start=next_s)
                    resolved[(s_id, e_id)] = ((t0, t1), aligned_w)
                else:
                    # Graceful fallback to proportional artifact words + silence snap
                    fallback_w: List[AlignedWord] = []
                    for cid in range(s_id, e_id + 1):
                        fallback_w.extend(cues[cid].words)
                    prev_fb = cues[s_id - 1].end if s_id > 0 else None
                    next_fb = cues[e_id + 1].start if e_id + 1 < len(cues) else None
                    t0, t1 = _snap_words_on_energy(fallback_w, energy, prev_word_end=prev_fb, next_word_start=next_fb)
                    resolved[(s_id, e_id)] = ((t0, t1), fallback_w)

        if on_progress:
            on_progress(1.0, "Тайминги фрагментов готовы (без полной транскрибации)")
        return resolved, alignment_mode

    # ---------- Fast Path B: Legacy source-timed project -> local search windows ONLY ----------
    drift_est = abs(total_duration - source_duration) if source_duration > 0 else 45.0
    pad = max(45.0, min(140.0, drift_est + 30.0))

    raw_windows = [
        (
            max(0.0, cues[s_id].start - pad),
            min(total_duration, cues[e_id].end + pad),
        )
        for s_id, e_id in all_ranges_unique
    ]
    merged_windows = merge_search_windows(raw_windows, gap_threshold=20.0)
    total_win_sec = sum(we - ws for ws, we in merged_windows)

    # If merged local windows already cover >75% of the whole video, run cached full alignment once
    if total_duration > 0 and total_win_sec >= total_duration * 0.75:
        return _resolve_via_full_cached_alignment(
            video_path=video_path,
            cues=cues,
            all_ranges_unique=all_ranges_unique,
            gt_segments=gt_segments,
            cache_dir=cache_dir,
            target_lang=target_lang,
            on_progress=on_progress,
            check_cancelled=check_cancelled,
        )

    win_results: List[Tuple[float, float, WavEnergyIndex, List[Dict[str, Any]]]] = []
    for wi, (ws, we) in enumerate(merged_windows):
        if check_cancelled and check_cancelled():
            raise RenderCancelledError("Cancelled")
        if on_progress:
            on_progress(
                0.05 + 0.85 * (wi / max(1, len(merged_windows))),
                f"Локальное выравнивание выбранной зоны {wi + 1}/{len(merged_windows)} ({_fmt_mmss(ws)}–{_fmt_mmss(we)})…",
            )
        wav_p, off = extract_wav_slice_16k(video_path, ws, we, slice_dir / f"local_win_{wi}.wav")
        energy = WavEnergyIndex(wav_p, offset_sec=off)
        asr_words, _ = run_faster_whisper_words(
            wav_p, language=target_lang, model_size="base", time_offset=off
        )
        win_results.append((off, energy.end_time, energy, asr_words))

    need_full_fallback = False
    for s_id, e_id in all_ranges_unique:
        c_mid = 0.5 * (cues[s_id].start + cues[e_id].end)
        chosen = min(win_results, key=lambda item: abs(0.5 * (item[0] + item[1]) - c_mid))
        _, _, energy, asr_words = chosen
        target_cues = [cues[cid] for cid in range(s_id, e_id + 1)]
        prefix = [cues[s_id - 1]] if s_id > 0 else []
        suffix = [cues[e_id + 1]] if e_id + 1 < len(cues) else []
        aligned_w, ratio, prev_e, next_s = align_cues_in_local_window(
            target_cues, asr_words, prefix_cues=prefix, suffix_cues=suffix
        )
        if not aligned_w or ratio < 0.45:
            logger.warning(
                "Local window alignment low confidence (ratio=%.2f) for cues %d..%d; triggering full fallback",
                ratio,
                s_id,
                e_id,
            )
            need_full_fallback = True
            break
        t0, t1 = _snap_words_on_energy(aligned_w, energy, prev_word_end=prev_e, next_word_start=next_s)
        resolved[(s_id, e_id)] = ((t0, t1), aligned_w)

    if need_full_fallback:
        return _resolve_via_full_cached_alignment(
            video_path=video_path,
            cues=cues,
            all_ranges_unique=all_ranges_unique,
            gt_segments=gt_segments,
            cache_dir=cache_dir,
            target_lang=target_lang,
            on_progress=on_progress,
            check_cancelled=check_cancelled,
        )

    if on_progress:
        on_progress(1.0, "Локальное выравнивание выбранных фрагментов завершено")
    return resolved, "local_window_asr"


def _resolve_via_full_cached_alignment(
    *,
    video_path: Path,
    cues: Sequence[AlignedCue],
    all_ranges_unique: Sequence[Tuple[int, int]],
    gt_segments: Sequence[Dict[str, Any]],
    cache_dir: Path,
    target_lang: str,
    on_progress: Optional[Callable[[float, str], None]] = None,
    check_cancelled: Optional[Callable[[], bool]] = None,
) -> Tuple[Dict[Tuple[int, int], Tuple[Tuple[float, float], List[AlignedWord]]], str]:
    if check_cancelled and check_cancelled():
        raise RenderCancelledError("Cancelled")

    full_cues, wav_path, _ = load_or_build_aligned_cues(
        video_path,
        gt_segments,
        cache_dir,
        language=target_lang,
        progress_callback=on_progress,
    )
    energy = WavEnergyIndex(wav_path)
    # Build flat full_asr-like word list from full_cues so we can map cue IDs even if sentence split differed slightly
    full_asr_like = [
        {"w": w.text, "s": w.start, "e": w.end, "n": "".join(ch for ch in w.text.lower().replace("ё", "е") if ch.isalnum())}
        for fc in full_cues
        for w in fc.words
    ]
    resolved: Dict[Tuple[int, int], Tuple[Tuple[float, float], List[AlignedWord]]] = {}
    for s_id, e_id in all_ranges_unique:
        if len(full_cues) == len(cues):
            words = [w for cid in range(s_id, e_id + 1) for w in full_cues[cid].words]
            prev_e = full_cues[s_id - 1].end if s_id > 0 else None
            next_s = full_cues[e_id + 1].start if e_id + 1 < len(full_cues) else None
        else:
            target_cues = [cues[cid] for cid in range(s_id, e_id + 1)]
            prefix = [cues[s_id - 1]] if s_id > 0 else []
            suffix = [cues[e_id + 1]] if e_id + 1 < len(cues) else []
            words, _, prev_e, next_s = align_cues_in_local_window(
                target_cues, full_asr_like, prefix_cues=prefix, suffix_cues=suffix
            )
            if not words:
                words = [w for cid in range(s_id, e_id + 1) for w in cues[cid].words]
        t0, t1 = _snap_words_on_energy(words, energy, prev_word_end=prev_e, next_word_start=next_s)
        resolved[(s_id, e_id)] = ((t0, t1), words)
    return resolved, "full_asr_fallback"


def _build_readme_markdown(
    *,
    project_name: str,
    brand_url: str,
    format_label: str,
    resolution: str,
    clips_meta: Sequence[Dict[str, Any]],
    hook_meta: Optional[Dict[str, Any]],
) -> str:
    lines: List[str] = [
        f"# {project_name} — AI-нарезки и хук-ролик",
        "",
        f"- **Формат:** {format_label} ({resolution})",
        f"- **Ссылка:** {brand_url}",
        "",
    ]
    if clips_meta:
        lines.append("## Нарративные срезки")
        lines.append("")
        for idx, c in enumerate(clips_meta, 1):
            lines.append(f"### {idx:02d}. {c['title']} — `{c['filename']}`")
            lines.append(f"- **Таймкод:** `{c['timecodeLabel']}` ({_fmt_mmss(c['duration'])})")
            lines.append(f"- **Субтитры:** `{c['srtFilename']}`")
            if c.get("summary"):
                lines.append(f"- **О чём:** {c['summary']}")
            if c.get("postCaption"):
                lines.append("- **Текст для поста:**")
                lines.append(f"  > {c['postCaption']}")
            lines.append("")
    if hook_meta:
        lines.append("## Хук-ролик")
        lines.append("")
        lines.append(f"### {hook_meta['title']} — `{hook_meta['filename']}`")
        lines.append(f"- **Длительность:** {_fmt_mmss(hook_meta['duration'])}")
        lines.append(f"- **Субтитры:** `{hook_meta['srtFilename']}`")
        if hook_meta.get("postCaption"):
            lines.append("- **Текст для поста:**")
            lines.append(f"  > {hook_meta['postCaption']}")
        lines.append("")
    return "\n".join(lines)


def _create_zip_bundle(out_dir: Path, filenames: Sequence[str], zip_name: str = "clips_bundle.zip") -> Path:
    zip_path = out_dir / zip_name
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for fn in filenames:
            fp = out_dir / fn
            if fp.exists() and fp.is_file():
                zf.write(fp, arcname=fn)
    return zip_path


class NarrativeClipsService:
    """Executes persisted ``NarrativeClipJob`` records end-to-end."""

    @staticmethod
    def _update_job(
        job_id: str,
        *,
        status: Optional[str] = None,
        phase: Optional[str] = None,
        progress: Optional[float] = None,
        message: Optional[str] = None,
        result: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
        started: bool = False,
        completed: bool = False,
    ) -> None:
        db = get_db_session(fresh=True)
        try:
            job = db.query(NarrativeClipJob).filter(NarrativeClipJob.id == job_id).first()
            if not job:
                return
            if job.status == "cancelled" and status != "cancelled":
                return
            now = datetime.now(timezone.utc)
            if status is not None:
                job.status = status
            if phase is not None:
                job.phase = phase
            if progress is not None:
                job.progress = max(0.0, min(100.0, float(progress)))
            if message is not None:
                job.message = message[:250]
            if result is not None:
                job.result = result
            if error is not None:
                job.error = error
            if started and job.started_at is None:
                job.started_at = now
            if completed:
                job.completed_at = now
            job.updated_at = now
            db.commit()
        finally:
            db.close()

    @staticmethod
    def _is_cancelled(job_id: str) -> bool:
        db = get_db_session(fresh=True)
        try:
            job = db.query(NarrativeClipJob).filter(NarrativeClipJob.id == job_id).first()
            return bool(job is None or job.status == "cancelled")
        finally:
            db.close()

    @classmethod
    def run_job(cls, job_id: str) -> Dict[str, Any]:
        """Main worker entrypoint for a ``NarrativeClipJob``."""
        apply_api_keys_to_env()

        db = get_db_session(fresh=True)
        try:
            job = db.query(NarrativeClipJob).filter(NarrativeClipJob.id == job_id).first()
            if not job:
                raise ValueError(f"NarrativeClipJob {job_id} not found")
            if job.status == "cancelled":
                return {"status": "cancelled"}
            project = db.query(Project).filter(Project.id == job.project_id).first()
            if not project:
                raise ValueError(f"Project {job.project_id} not found")
            if project.status != ProjectStatus.DUBBED:
                raise ValueError("Проект должен быть полностью озвучен (status=dubbed).")

            project_id = project.id
            project_name = project.name or project.source_filename or project.id
            target_lang = (project.config or {}).get("targetLang", "ru")
            source_duration = float(project.source_duration or 0.0)
            options = GenerateClipsOptions.from_dict(job.options)
            options.brand_url = resolve_brand_url(project, options.brand_url)

            cls._update_job(
                job_id,
                status="running",
                phase="preparing",
                progress=3.0,
                message="Загружаю видео и транскрипт из артефактов…",
                started=True,
            )

            video_path = _resolve_result_video(project_id, project)
            src_info = probe_video_stream(video_path)
            total_duration = float(src_info["duration"] or project.result_duration or 0.0)

            cues, alignment_mode, is_result_timed, gt_segments = load_artifact_cues(
                project_id,
                project,
                db,
                video_path=video_path,
                result_duration=total_duration,
            )
            if not cues:
                raise RuntimeError("Транскрипт проекта пуст.")
            if total_duration <= 0:
                total_duration = cues[-1].end
        finally:
            db.close()

        pm = ProjectManager(project_id)
        job_out_dir = pm.clips_dir / job_id
        job_out_dir.mkdir(parents=True, exist_ok=True)
        cache_dir = pm.clips_dir / "_cache"
        tmp_work = Path(tempfile.mkdtemp(prefix=f"nclip_{job_id}_"))

        def check_cancelled() -> bool:
            return cls._is_cancelled(job_id)

        try:
            target_w, target_h, is_vertical = resolve_target_canvas(
                src_info["width"], src_info["height"], options.format
            )

            # Phase 1: Editorial planning with LLM directly on existing artifact transcript (10% -> 30%)
            if check_cancelled():
                raise RenderCancelledError("Cancelled")
            cls._update_job(
                job_id,
                phase="planning",
                progress=12.0,
                message=f"Ищу нарративные истории ({options.model})…",
            )

            plan: NarrativePlan = plan_narrative_clips(
                project_name=project_name,
                target_lang=target_lang,
                total_duration=total_duration,
                cues=cues,
                options=options,
            )
            cls._update_job(
                job_id,
                phase="planning",
                progress=28.0,
                message=f"Отобрано историй: {len(plan.clips)}" + (" + сценарий хук-ролика" if plan.hook else ""),
            )

            # Phase 2: Targeted local timing refinement & silence snapping ONLY on chosen fragments (30% -> 48%)
            if check_cancelled():
                raise RenderCancelledError("Cancelled")
            cls._update_job(
                job_id,
                phase="aligning",
                progress=30.0,
                message="Уточняю тайминги и паузы выбранных фрагментов…",
            )

            def on_refine_progress(frac: float, msg: str) -> None:
                if check_cancelled():
                    raise RenderCancelledError("Cancelled")
                cls._update_job(
                    job_id,
                    phase="aligning",
                    progress=30.0 + 18.0 * max(0.0, min(1.0, frac)),
                    message=msg,
                )

            resolved_ranges, final_align_mode = _resolve_selected_ranges(
                video_path=video_path,
                cues=cues,
                plan=plan,
                is_result_timed=is_result_timed,
                alignment_mode=alignment_mode,
                source_duration=source_duration,
                total_duration=total_duration,
                target_lang=target_lang,
                gt_segments=gt_segments,
                cache_dir=cache_dir,
                work_dir=tmp_work,
                on_progress=on_refine_progress,
                check_cancelled=check_cancelled,
            )

            # Phase 3: Render narrative clips (48% -> 78% if hook else 94%)
            n_clips = len(plan.clips)
            clips_end_pct = 78.0 if (options.include_hook and plan.hook) else 94.0
            clips_meta: List[Dict[str, Any]] = []
            bundle_files: List[str] = []

            for idx, cplan in enumerate(plan.clips):
                if check_cancelled():
                    raise RenderCancelledError("Cancelled")
                base_pct = 48.0 + (clips_end_pct - 48.0) * (idx / max(1, n_clips))
                cls._update_job(
                    job_id,
                    phase="rendering_clips",
                    progress=base_pct,
                    message=f"Рендерю срезку {idx + 1} из {n_clips}: «{cplan.title}»…",
                )

                snapped_times: List[Tuple[float, float]] = []
                span_words_list: List[Tuple[List[AlignedWord], Tuple[float, float]]] = []
                for rng in cplan.ranges:
                    (t0, t1), r_words = resolved_ranges[rng]
                    snapped_times.append((t0, t1))
                    span_words_list.append((r_words, (t0, t1)))
                clip_words = _shift_words_to_local_timeline(span_words_list)

                prefix = f"{idx + 1:02d}_{cplan.slug}"
                mp4_name = f"{prefix}.mp4"
                srt_name = f"{prefix}.srt"
                rmeta = render_narrative_clip(
                    src_video=video_path,
                    src_info=src_info,
                    time_ranges=snapped_times,
                    clip_words=clip_words,
                    out_mp4=job_out_dir / mp4_name,
                    out_srt=job_out_dir / srt_name,
                    work_dir=tmp_work / f"clip_{idx + 1}",
                    options=options,
                    speaker_name=cplan.speaker_name or plan.speaker_name,
                    speaker_role=cplan.speaker_role or plan.speaker_role,
                    check_cancelled=check_cancelled,
                )

                tc_label = " + ".join(f"{_fmt_mmss(a)}–{_fmt_mmss(b)}" for a, b in snapped_times)
                clips_meta.append(
                    {
                        "id": f"clip_{idx + 1}",
                        "index": idx + 1,
                        "title": cplan.title,
                        "slug": cplan.slug,
                        "filename": mp4_name,
                        "srtFilename": srt_name,
                        "thumbnailFilename": rmeta["thumbnail"],
                        "duration": rmeta["duration"],
                        "size": rmeta["size"],
                        "width": rmeta["width"],
                        "height": rmeta["height"],
                        "isVertical": rmeta["isVertical"],
                        "timecodes": [[round(a, 2), round(b, 2)] for a, b in snapped_times],
                        "timecodeLabel": tc_label,
                        "hook": cplan.hook,
                        "summary": cplan.summary,
                        "postCaption": cplan.post_caption,
                        "speakerName": cplan.speaker_name or plan.speaker_name,
                        "speakerRole": cplan.speaker_role or plan.speaker_role,
                    }
                )
                bundle_files.extend([mp4_name, srt_name])

            # Phase 4: Render hook trailer (78% -> 95%)
            hook_meta: Optional[Dict[str, Any]] = None
            if options.include_hook and plan.hook:
                if check_cancelled():
                    raise RenderCancelledError("Cancelled")
                cls._update_job(
                    job_id,
                    phase="rendering_hook",
                    progress=80.0,
                    message=f"Собираю хук-ролик: «{plan.hook.title}»…",
                )

                first_t0 = resolved_ranges[(plan.hook.beats[0].start_cue, plan.hook.beats[0].end_cue)][0][0]
                last_t1 = resolved_ranges[(plan.hook.beats[-1].start_cue, plan.hook.beats[-1].end_cue)][0][1]

                timeline: List[Dict[str, Any]] = [
                    {
                        "type": "card",
                        "id": "intro",
                        "card_kind": "intro",
                        "dur": 2.20,
                        "bg_t": first_t0,
                        "badge": plan.hook.intro_badge,
                        "lines": plan.hook.intro_lines,
                        "subtitle": plan.hook.intro_subtitle,
                        "context_line": plan.event_context,
                        "fade_in": 0.25,
                        "fade_out": 0.25,
                    }
                ]

                beats_summary: List[Dict[str, Any]] = []
                for bi, beat in enumerate(plan.hook.beats):
                    (t0, t1), b_words = resolved_ranges[(beat.start_cue, beat.end_cue)]
                    if beat.intertitle_before:
                        timeline.append(
                            {
                                "type": "card",
                                "id": f"inter_{bi}",
                                "card_kind": "intertitle",
                                "dur": 1.30,
                                "bg_t": t0,
                                "title": beat.intertitle_before,
                                "subtitle": beat.intertitle_sub or plan.event_context,
                                "fade_in": 0.15,
                                "fade_out": 0.15,
                            }
                        )
                    timeline.append(
                        {
                            "type": "beat",
                            "id": f"b{bi}",
                            "start": t0,
                            "end": t1,
                            "chapter_tag": beat.chapter_tag,
                            "words": b_words,
                        }
                    )
                    beats_summary.append(
                        {
                            "chapterTag": beat.chapter_tag,
                            "timecodeLabel": f"{_fmt_mmss(t0)}–{_fmt_mmss(t1)}",
                            "text": " ".join(w.text for w in b_words),
                        }
                    )

                timeline.append(
                    {
                        "type": "card",
                        "id": "outro",
                        "card_kind": "outro",
                        "dur": 3.50,
                        "bg_t": last_t1,
                        "kicker": plan.hook.outro_kicker,
                        "title": plan.hook.outro_title,
                        "subtitle": plan.hook.outro_subtitle,
                        "fade_in": 0.25,
                        "fade_out": 0.45,
                    }
                )

                aspect_tag = "9x16" if is_vertical else "16x9"
                hook_mp4_name = f"hook_{aspect_tag}.mp4"
                hook_srt_name = f"hook_{aspect_tag}.srt"
                speaker_sub = (
                    f"{plan.speaker_name} • {plan.speaker_role}"
                    if plan.speaker_name and plan.speaker_role
                    else plan.speaker_name
                )
                hmeta = render_hook_video(
                    src_video=video_path,
                    src_info=src_info,
                    timeline_items=timeline,
                    out_mp4=job_out_dir / hook_mp4_name,
                    out_srt=job_out_dir / hook_srt_name,
                    work_dir=tmp_work / "hook",
                    options=options,
                    speaker_subtitle=speaker_sub,
                    check_cancelled=check_cancelled,
                )
                hook_meta = {
                    "title": plan.hook.title,
                    "filename": hook_mp4_name,
                    "srtFilename": hook_srt_name,
                    "thumbnailFilename": hmeta["thumbnail"],
                    "duration": hmeta["duration"],
                    "size": hmeta["size"],
                    "width": hmeta["width"],
                    "height": hmeta["height"],
                    "isVertical": hmeta["isVertical"],
                    "postCaption": plan.hook.post_caption,
                    "beats": beats_summary,
                }
                bundle_files.extend([hook_mp4_name, hook_srt_name])

            # Phase 5: README + ZIP bundle (95% -> 100%)
            if check_cancelled():
                raise RenderCancelledError("Cancelled")
            cls._update_job(
                job_id,
                phase="packaging",
                progress=96.0,
                message="Собираю архив и описание для постов…",
            )
            format_label = {
                "original": "Оригинальный",
                "horizontal": "Горизонтальный 16:9",
                "vertical": "Вертикальный 9:16",
            }.get(options.format, options.format)
            readme_md = _build_readme_markdown(
                project_name=project_name,
                brand_url=options.brand_url,
                format_label=format_label,
                resolution=f"{target_w}×{target_h}",
                clips_meta=clips_meta,
                hook_meta=hook_meta,
            )
            readme_name = "README.md"
            (job_out_dir / readme_name).write_text(readme_md, encoding="utf-8")
            bundle_files.append(readme_name)

            zip_path = _create_zip_bundle(job_out_dir, bundle_files)

            result_payload: Dict[str, Any] = {
                "format": options.format,
                "resolvedWidth": target_w,
                "resolvedHeight": target_h,
                "isVertical": is_vertical,
                "model": options.model,
                "alignmentMode": final_align_mode,
                "brandUrl": options.brand_url,
                "speakerName": plan.speaker_name,
                "speakerRole": plan.speaker_role,
                "clips": clips_meta,
                "hook": hook_meta,
                "readmeFilename": readme_name,
                "zipFilename": zip_path.name,
                "zipSize": zip_path.stat().st_size,
                "usage": plan.usage,
            }

            cls._update_job(
                job_id,
                status="completed",
                phase="done",
                progress=100.0,
                message="Готово!",
                result=result_payload,
                completed=True,
            )
            return result_payload

        except RenderCancelledError:
            logger.info("NarrativeClipJob %s cancelled", job_id)
            cls._update_job(
                job_id,
                status="cancelled",
                phase="cancelled",
                message="Генерация отменена",
                completed=True,
            )
            shutil.rmtree(job_out_dir, ignore_errors=True)
            return {"status": "cancelled"}

        except Exception as exc:
            logger.exception("NarrativeClipJob %s failed: %s", job_id, exc)
            cls._update_job(
                job_id,
                status="failed",
                phase="failed",
                error=str(exc),
                message=f"Ошибка: {str(exc)[:180]}",
                completed=True,
            )
            raise

        finally:
            shutil.rmtree(tmp_work, ignore_errors=True)
