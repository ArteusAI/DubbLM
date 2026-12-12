"""LLM editorial planner that discovers narrative clip arcs and a hook trailer."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.utils.openrouter_client import chat_completion, extract_message_text

from .models import (
    AlignedCue,
    ClipPlanItem,
    DEFAULT_CLIPS_MODEL,
    GenerateClipsOptions,
    HookBeatPlan,
    HookPlan,
    NarrativePlan,
)

logger = logging.getLogger(__name__)

_CYRILLIC_TRANSLIT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "h", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "sch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}

_MAX_TRANSCRIPT_CHARS = 180_000


def slugify_title(text: str, fallback: str = "clip") -> str:
    """Create a clean ASCII filesystem slug from Russian/English title text."""
    out_chars: List[str] = []
    for ch in (text or "").lower():
        if ch in _CYRILLIC_TRANSLIT:
            out_chars.append(_CYRILLIC_TRANSLIT[ch])
        elif ch.isascii() and (ch.isalnum() or ch in (" ", "-", "_")):
            out_chars.append(ch)
        else:
            out_chars.append(" ")
    slug = re.sub(r"[\s\-_]+", "_", "".join(out_chars)).strip("_")
    slug = slug[:44].strip("_")
    return slug or fallback


def _fmt_mmss(sec: float) -> str:
    s = max(0, int(round(sec)))
    m, r = divmod(s, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}:{m:02d}:{r:02d}"
    return f"{m:02d}:{r:02d}"


def build_numbered_transcript(cues: Sequence[AlignedCue], max_chars: int = _MAX_TRANSCRIPT_CHARS) -> str:
    """Serialize aligned cues into a compact numbered transcript for the LLM."""
    lines: List[str] = []
    used = 0
    for c in cues:
        line = f"[{c.cue_id:04d} {_fmt_mmss(c.start)}-{_fmt_mmss(c.end)} {c.speaker}] {c.text}"
        if used + len(line) + 1 > max_chars:
            lines.append("... [transcript truncated due to length] ...")
            break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines)


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Parse JSON from model output, tolerating fenced markdown blocks."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("LLM returned an empty response")
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise ValueError("LLM response did not contain a valid JSON object")
        parsed = json.loads(m.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("LLM JSON root must be an object")
    return parsed


def _build_system_prompt(target_lang: str) -> str:
    lang_note = (
        "All titles, hooks, summaries, card texts, and chapter tags MUST be written in natural, vivid Russian."
        if target_lang.lower().startswith("ru")
        else f"All titles, hooks, summaries, card texts, and chapter tags MUST be written in language '{target_lang}'."
    )
    return (
        "You are an elite documentary and social-media video editor.\n"
        "You read a numbered transcript of a dubbed video (each line is `[CUE_ID MM:SS-MM:SS SPEAKER] sentence`) "
        "and design:\n"
        "1) Standalone NARRATIVE CLIPS — self-contained mini-stories with a clear setup, tension/development, "
        "and satisfying ending/punchline that work with ZERO prior context.\n"
        "2) An optional NARRATIVE HOOK TRAILER — a tight 25–48 second montage of the single most gripping story arc "
        "or thesis from the video, structured as short connected quote beats (NOT disconnected random soundbites!).\n\n"
        f"{lang_note}\n\n"
        "Strict editorial rules:\n"
        "- Reference ONLY valid integer cue IDs from the provided transcript.\n"
        "- NEVER pick boring greetings, housekeeping, thank-yous, or half-finished thoughts.\n"
        "- Prefer uninterrupted monologues by the main speaker. If a short broken/interviewer cue interrupts an otherwise "
        "great story, you may pass 2 contiguous ranges in `ranges: [[s1, e1], [s2, e2]]` to splice cleanly around it.\n"
        "- Narrative clip durations MUST be between 35 and 140 seconds (or proportionally shorter if the entire video is short).\n"
        "- Narrative clips MUST NOT overlap each other.\n"
        "- For the hook trailer: choose 4–6 tight quote beats (each 1–3 cues, 1.5–9s each) whose spoken lines flow "
        "logically from one beat to the next to build curiosity and end on a strong cliffhanger/thesis. Total spoken "
        "duration of hook beats MUST be between 18 and 42 seconds.\n"
        "- Keep visual card text ultra-concise: `intro_badge` <= 24 chars; `intro_lines` = 2 or 3 SHORT uppercase lines "
        "(<= 20 chars each); `chapter_tag` <= 26 chars; `intertitle_before` <= 16 chars (use on at most 1 turning-point beat, empty string otherwise).\n"
        "- Respond ONLY with a valid JSON object matching the requested schema."
    )


def _build_user_prompt(
    *,
    project_name: str,
    total_duration: float,
    cues: Sequence[AlignedCue],
    options: GenerateClipsOptions,
) -> str:
    transcript = build_numbered_transcript(cues)
    focus_line = f"User editorial focus / topic preference: {options.focus}\n" if options.focus else ""
    hook_schema = (
        """  "hook": {
    "title": "Short catchy title for the hook video",
    "intro_badge": "SHORT UPPERCASE TAG (e.g. 2010 • ЛОНДОН)",
    "intro_lines": ["LINE 1 (<=20 chars)", "LINE 2 (<=20 chars)", "LINE 3 (<=20 chars)"],
    "intro_subtitle": "Speaker Name • short role",
    "beats": [
      {
        "start_cue": 12,
        "end_cue": 13,
        "chapter_tag": "SHORT UPPERCASE CHAPTER",
        "intertitle_before": "",
        "intertitle_sub": ""
      }
    ],
    "outro_kicker": "ПОЛНЫЙ РАЗГОВОР",
    "outro_title": "Speaker / Topic short title (<=36 chars)",
    "outro_subtitle": "Short compelling subtitle (<=46 chars)",
    "post_caption": "2-3 sentence social media caption with hook"
  }"""
        if options.include_hook
        else '  "hook": null'
    )
    min_clip_s = 25 if total_duration < 240 else 35
    max_clip_s = min(145, max(45, int(total_duration * 0.6)))

    return (
        f"Project title: {project_name}\n"
        f"Total video duration: {_fmt_mmss(total_duration)} ({total_duration:.1f}s)\n"
        f"Total cues: {len(cues)} (valid cue IDs: 0..{len(cues) - 1})\n"
        f"Requested narrative clips: {options.clip_count} (each {min_clip_s}–{max_clip_s}s, non-overlapping)\n"
        f"Generate hook trailer: {'YES' if options.include_hook else 'NO'}\n"
        f"{focus_line}\n"
        "Return JSON with this exact schema:\n"
        "{\n"
        '  "speaker_name": "Main guest / speaker name (e.g. Демис Хассабис)",\n'
        '  "speaker_role": "Concise 3-6 word role for lower-third (e.g. Основатель DeepMind • MIT)",\n'
        '  "event_context": "Short event/venue label (e.g. MIT • Декабрь 2026)",\n'
        '  "clips": [\n'
        "    {\n"
        '      "title": "Short vivid story title (<= 48 chars)",\n'
        '      "ranges": [[start_cue_id, end_cue_id]],\n'
        '      "hook": "1-2 punchy sentences for a social media teaser",\n'
        '      "summary": "2-sentence summary of the narrative arc",\n'
        '      "post_caption": "Ready-to-publish Telegram/YouTube post description",\n'
        '      "speaker_name": "Optional override if different speaker",\n'
        '      "speaker_role": "Optional override role"\n'
        "    }\n"
        "  ],\n"
        f"{hook_schema}\n"
        "}\n\n"
        "TRANSCRIPT:\n"
        f"{transcript}\n"
    )


def _cues_duration(cues: Sequence[AlignedCue], ranges: Sequence[Tuple[int, int]]) -> float:
    total = 0.0
    for s, e in ranges:
        total += max(0.0, cues[e].end - cues[s].start)
    return total


def validate_plan_payload(
    payload: Dict[str, Any],
    cues: Sequence[AlignedCue],
    options: GenerateClipsOptions,
    total_duration: float,
) -> Tuple[Optional[NarrativePlan], List[str]]:
    """Validate raw LLM JSON payload against transcript cues.

    Returns ``(NarrativePlan | None, list_of_validation_errors)``.
    """
    errors: List[str] = []
    n_cues = len(cues)
    if n_cues == 0:
        return None, ["Transcript has no aligned cues"]

    speaker_name = str(payload.get("speaker_name") or "").strip()[:80]
    speaker_role = str(payload.get("speaker_role") or "").strip()[:120]
    event_context = str(payload.get("event_context") or "").strip()[:80]

    raw_clips = payload.get("clips")
    if not isinstance(raw_clips, list) or not raw_clips:
        errors.append("`clips` must be a non-empty list")
        raw_clips = []

    min_clip_dur = 15.0 if total_duration < 180 else 25.0
    max_clip_dur = 180.0
    parsed_clips: List[ClipPlanItem] = []
    occupied_spans: List[Tuple[float, float]] = []
    used_slugs: set[str] = set()

    for idx, rc in enumerate(raw_clips):
        if not isinstance(rc, dict):
            errors.append(f"clips[{idx}] is not an object")
            continue
        title = str(rc.get("title") or "").strip()[:80]
        if not title:
            errors.append(f"clips[{idx}] missing `title`")
            continue

        # Accept either `ranges: [[s, e], ...]` or legacy `start_cue` + `end_cue`
        raw_ranges = rc.get("ranges")
        if not raw_ranges and rc.get("start_cue") is not None and rc.get("end_cue") is not None:
            raw_ranges = [[rc.get("start_cue"), rc.get("end_cue")]]

        if not isinstance(raw_ranges, list) or not raw_ranges:
            errors.append(f"clips[{idx}] ('{title}') missing `ranges`")
            continue

        norm_ranges: List[Tuple[int, int]] = []
        range_ok = True
        for ri, pair in enumerate(raw_ranges[:3]):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                errors.append(f"clips[{idx}].ranges[{ri}] must be [start_cue, end_cue]")
                range_ok = False
                break
            try:
                s_id = int(pair[0])
                e_id = int(pair[1])
            except (TypeError, ValueError):
                errors.append(f"clips[{idx}].ranges[{ri}] has non-integer cue IDs")
                range_ok = False
                break
            if s_id < 0 or e_id >= n_cues or e_id < s_id:
                errors.append(
                    f"clips[{idx}].ranges[{ri}]=[{s_id},{e_id}] out of bounds (0..{n_cues - 1})"
                )
                range_ok = False
                break
            if norm_ranges and s_id <= norm_ranges[-1][1]:
                errors.append(f"clips[{idx}].ranges must be strictly increasing")
                range_ok = False
                break
            norm_ranges.append((s_id, e_id))

        if not range_ok or not norm_ranges:
            continue

        dur = _cues_duration(cues, norm_ranges)
        if dur < min_clip_dur:
            errors.append(
                f"clips[{idx}] ('{title}') too short ({dur:.1f}s < {min_clip_dur:.0f}s)"
            )
            continue
        if dur > max_clip_dur:
            errors.append(
                f"clips[{idx}] ('{title}') too long ({dur:.1f}s > {max_clip_dur:.0f}s)"
            )
            continue

        clip_t0 = cues[norm_ranges[0][0]].start
        clip_t1 = cues[norm_ranges[-1][1]].end
        overlaps = any(not (clip_t1 <= os0 + 2.0 or clip_t0 >= os1 - 2.0) for os0, os1 in occupied_spans)
        if overlaps:
            errors.append(f"clips[{idx}] ('{title}') overlaps an earlier clip")
            continue
        occupied_spans.append((clip_t0, clip_t1))

        base_slug = slugify_title(title, fallback=f"clip_{idx + 1}")
        slug = base_slug
        n_suffix = 2
        while slug in used_slugs:
            slug = f"{base_slug}_{n_suffix}"
            n_suffix += 1
        used_slugs.add(slug)

        parsed_clips.append(
            ClipPlanItem(
                title=title,
                slug=slug,
                ranges=norm_ranges,
                hook=str(rc.get("hook") or "").strip()[:320],
                summary=str(rc.get("summary") or "").strip()[:500],
                post_caption=str(rc.get("post_caption") or rc.get("hook") or "").strip()[:1200],
                speaker_name=str(rc.get("speaker_name") or speaker_name).strip()[:80],
                speaker_role=str(rc.get("speaker_role") or speaker_role).strip()[:120],
            )
        )

    if len(parsed_clips) < min(options.clip_count, 1):
        errors.append(f"Expected at least 1 valid clip (requested {options.clip_count}), got {len(parsed_clips)}")

    parsed_hook: Optional[HookPlan] = None
    if options.include_hook:
        rh = payload.get("hook")
        if not isinstance(rh, dict):
            errors.append("`hook` must be an object when includeHook=true")
        else:
            raw_beats = rh.get("beats")
            if not isinstance(raw_beats, list) or len(raw_beats) < 2:
                errors.append("`hook.beats` must contain at least 2 quote beats")
                raw_beats = []

            beats: List[HookBeatPlan] = []
            speech_dur = 0.0
            for bi, rb in enumerate(raw_beats[:8]):
                if not isinstance(rb, dict):
                    errors.append(f"hook.beats[{bi}] must be an object")
                    continue
                try:
                    bs = int(rb.get("start_cue"))
                    be = int(rb.get("end_cue"))
                except (TypeError, ValueError):
                    errors.append(f"hook.beats[{bi}] has invalid cue IDs")
                    continue
                if bs < 0 or be >= n_cues or be < bs:
                    errors.append(
                        f"hook.beats[{bi}]=[{bs},{be}] out of bounds (0..{n_cues - 1})"
                    )
                    continue
                bdur = cues[be].end - cues[bs].start
                if bdur < 0.6 or bdur > 18.0:
                    errors.append(
                        f"hook.beats[{bi}] duration {bdur:.1f}s outside allowed 0.6..18s"
                    )
                    continue
                speech_dur += bdur
                beats.append(
                    HookBeatPlan(
                        start_cue=bs,
                        end_cue=be,
                        chapter_tag=str(rb.get("chapter_tag") or "").strip().upper()[:36],
                        intertitle_before=str(rb.get("intertitle_before") or "").strip().upper()[:24],
                        intertitle_sub=str(rb.get("intertitle_sub") or event_context).strip().upper()[:36],
                    )
                )

            if len(beats) < 2:
                errors.append("Hook has fewer than 2 valid beats")
            elif speech_dur < 10.0 or speech_dur > 55.0:
                errors.append(f"Hook speech duration {speech_dur:.1f}s outside 10..55s target")
            else:
                intro_lines_raw = rh.get("intro_lines")
                if isinstance(intro_lines_raw, list):
                    intro_lines = [str(x).strip().upper()[:28] for x in intro_lines_raw if str(x).strip()][:3]
                else:
                    intro_lines = []
                if not intro_lines:
                    intro_lines = [str(rh.get("title") or "ГЛАВНАЯ ИСТОРИЯ").strip().upper()[:24]]

                parsed_hook = HookPlan(
                    title=str(rh.get("title") or "Хук-ролик").strip()[:80],
                    intro_badge=str(rh.get("intro_badge") or event_context or "ГЛАВНОЕ").strip().upper()[:32],
                    intro_lines=intro_lines,
                    intro_subtitle=str(
                        rh.get("intro_subtitle")
                        or (f"{speaker_name} • {speaker_role}" if speaker_name and speaker_role else speaker_name)
                    ).strip()[:90],
                    beats=beats,
                    outro_kicker=str(rh.get("outro_kicker") or "ПОЛНЫЙ РАЗГОВОР").strip().upper()[:32],
                    outro_title=str(rh.get("outro_title") or speaker_name or "Полный выпуск").strip()[:60],
                    outro_subtitle=str(rh.get("outro_subtitle") or event_context).strip()[:90],
                    post_caption=str(rh.get("post_caption") or "").strip()[:1200],
                )

    if parsed_clips and (not options.include_hook or parsed_hook is not None):
        return (
            NarrativePlan(
                speaker_name=speaker_name,
                speaker_role=speaker_role,
                event_context=event_context,
                clips=parsed_clips[: options.clip_count],
                hook=parsed_hook,
            ),
            errors,
        )
    return None, errors


def _salvage_plan(
    payload: Dict[str, Any],
    cues: Sequence[AlignedCue],
    options: GenerateClipsOptions,
    total_duration: float,
) -> NarrativePlan:
    """Deterministic fallback clamping if a repair round still left minor range errors."""
    n_cues = len(cues)
    speaker_name = str(payload.get("speaker_name") or "").strip()[:80]
    speaker_role = str(payload.get("speaker_role") or "").strip()[:120]
    event_context = str(payload.get("event_context") or "").strip()[:80]

    clips: List[ClipPlanItem] = []
    occupied: List[Tuple[float, float]] = []
    used_slugs: set[str] = set()

    for idx, rc in enumerate(payload.get("clips") or []):
        if not isinstance(rc, dict):
            continue
        raw_ranges = rc.get("ranges")
        if not raw_ranges and rc.get("start_cue") is not None and rc.get("end_cue") is not None:
            raw_ranges = [[rc.get("start_cue"), rc.get("end_cue")]]
        if not isinstance(raw_ranges, list) or not raw_ranges:
            continue
        norm_ranges: List[Tuple[int, int]] = []
        for pair in raw_ranges[:3]:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                continue
            try:
                s = max(0, min(n_cues - 1, int(pair[0])))
                e = max(s, min(n_cues - 1, int(pair[1])))
            except (TypeError, ValueError):
                continue
            if norm_ranges and s <= norm_ranges[-1][1]:
                continue
            # Trim tail if single range exceeds 170s
            while e > s and (cues[e].end - cues[s].start) > 170.0:
                e -= 1
            norm_ranges.append((s, e))
        if not norm_ranges:
            continue
        dur = _cues_duration(cues, norm_ranges)
        if dur < 10.0:
            continue
        t0, t1 = cues[norm_ranges[0][0]].start, cues[norm_ranges[-1][1]].end
        if any(not (t1 <= a + 2.0 or t0 >= b - 2.0) for a, b in occupied):
            continue
        occupied.append((t0, t1))
        title = str(rc.get("title") or f"История {len(clips) + 1}").strip()[:80]
        slug = slugify_title(title, fallback=f"clip_{len(clips) + 1}")
        while slug in used_slugs:
            slug = f"{slug}_{len(clips) + 1}"
        used_slugs.add(slug)
        clips.append(
            ClipPlanItem(
                title=title,
                slug=slug,
                ranges=norm_ranges,
                hook=str(rc.get("hook") or "").strip()[:320],
                summary=str(rc.get("summary") or "").strip()[:500],
                post_caption=str(rc.get("post_caption") or rc.get("hook") or "").strip()[:1200],
                speaker_name=str(rc.get("speaker_name") or speaker_name).strip()[:80],
                speaker_role=str(rc.get("speaker_role") or speaker_role).strip()[:120],
            )
        )
        if len(clips) >= options.clip_count:
            break

    if not clips:
        # Last-resort single contiguous slice from the middle of the video
        mid = n_cues // 4
        end = mid
        while end + 1 < n_cues and (cues[end + 1].end - cues[mid].start) < min(75.0, total_duration * 0.5):
            end += 1
        clips.append(
            ClipPlanItem(
                title="Ключевой фрагмент",
                slug="clip_1",
                ranges=[(mid, end)],
                hook="",
                summary="",
                post_caption="",
                speaker_name=speaker_name,
                speaker_role=speaker_role,
            )
        )

    hook_plan: Optional[HookPlan] = None
    if options.include_hook:
        rh = payload.get("hook") if isinstance(payload.get("hook"), dict) else {}
        beats: List[HookBeatPlan] = []
        acc_dur = 0.0
        for rb in (rh.get("beats") or []):
            if not isinstance(rb, dict):
                continue
            try:
                bs = max(0, min(n_cues - 1, int(rb.get("start_cue"))))
                be = max(bs, min(n_cues - 1, int(rb.get("end_cue"))))
            except (TypeError, ValueError):
                continue
            while be > bs and (cues[be].end - cues[bs].start) > 14.0:
                be -= 1
            bdur = cues[be].end - cues[bs].start
            if bdur < 0.6 or acc_dur + bdur > 48.0:
                continue
            acc_dur += bdur
            beats.append(
                HookBeatPlan(
                    start_cue=bs,
                    end_cue=be,
                    chapter_tag=str(rb.get("chapter_tag") or "").strip().upper()[:36],
                    intertitle_before=str(rb.get("intertitle_before") or "").strip().upper()[:24],
                    intertitle_sub=str(rb.get("intertitle_sub") or event_context).strip().upper()[:36],
                )
            )
        if not beats and clips:
            # Synthesize 2 beats from first clip
            s0, e0 = clips[0].ranges[0]
            be = s0
            while be < e0 and (cues[be].end - cues[s0].start) < 12.0:
                be += 1
            beats.append(HookBeatPlan(start_cue=s0, end_cue=be, chapter_tag="ГЛАВНОЕ"))
        if beats:
            intro_lines = [
                str(x).strip().upper()[:28]
                for x in (rh.get("intro_lines") or [])
                if str(x).strip()
            ][:3] or [clips[0].title.upper()[:24]]
            hook_plan = HookPlan(
                title=str(rh.get("title") or clips[0].title).strip()[:80],
                intro_badge=str(rh.get("intro_badge") or event_context or "ГЛАВНОЕ").strip().upper()[:32],
                intro_lines=intro_lines,
                intro_subtitle=str(rh.get("intro_subtitle") or speaker_name).strip()[:90],
                beats=beats,
                outro_kicker=str(rh.get("outro_kicker") or "ПОЛНЫЙ РАЗГОВОР").strip().upper()[:32],
                outro_title=str(rh.get("outro_title") or speaker_name or "Полный выпуск").strip()[:60],
                outro_subtitle=str(rh.get("outro_subtitle") or event_context).strip()[:90],
                post_caption=str(rh.get("post_caption") or clips[0].post_caption).strip()[:1200],
            )

    return NarrativePlan(
        speaker_name=speaker_name,
        speaker_role=speaker_role,
        event_context=event_context,
        clips=clips,
        hook=hook_plan,
    )


def plan_narrative_clips(
    *,
    project_name: str,
    target_lang: str,
    total_duration: float,
    cues: Sequence[AlignedCue],
    options: GenerateClipsOptions,
    api_key: Optional[str] = None,
) -> NarrativePlan:
    """Call OpenRouter LLM (default ~google/gemini-flash-latest) to plan clips + hook."""
    model = (options.model or DEFAULT_CLIPS_MODEL).strip() or DEFAULT_CLIPS_MODEL
    system_prompt = _build_system_prompt(target_lang or "ru")
    user_prompt = _build_user_prompt(
        project_name=project_name,
        total_duration=total_duration,
        cues=cues,
        options=options,
    )

    messages: List[Dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    total_usage: Dict[str, Any] = {"model": model, "prompt_tokens": 0, "completion_tokens": 0, "attempts": 0}
    last_payload: Dict[str, Any] = {}
    last_errors: List[str] = []

    for attempt in range(2):
        total_usage["attempts"] = attempt + 1
        resp = chat_completion(
            messages,
            model=model,
            temperature=0.4 if attempt == 0 else 0.2,
            response_format={"type": "json_object"},
            api_key=api_key,
            timeout=180,
        )
        usage = resp.get("usage") if isinstance(resp, dict) else None
        if isinstance(usage, dict):
            total_usage["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
            total_usage["completion_tokens"] += int(usage.get("completion_tokens") or 0)

        raw_text = extract_message_text(resp)
        try:
            payload = _extract_json_object(raw_text)
        except ValueError as exc:
            last_errors = [str(exc)]
            logger.warning("Narrative planner attempt %d invalid JSON: %s", attempt + 1, exc)
            if attempt == 0:
                messages.append({"role": "assistant", "content": raw_text[:4000]})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your previous response could not be parsed as valid JSON ({exc}). "
                            "Return ONLY a valid JSON object matching the schema."
                        ),
                    }
                )
                continue
            raise

        last_payload = payload
        plan, errors = validate_plan_payload(payload, cues, options, total_duration)
        # Accept immediately if fully valid and has requested clip count (or video is short)
        if plan is not None and not errors and len(plan.clips) >= options.clip_count:
            plan.usage = total_usage
            return plan

        last_errors = errors
        if plan is not None and attempt == 1:
            plan.usage = total_usage
            return plan

        if attempt == 0:
            err_bullet = "\n".join(f"- {e}" for e in (errors or ["Too few clips returned"]))
            logger.info("Narrative planner repair round triggered: %s", err_bullet)
            messages.append({"role": "assistant", "content": json.dumps(payload, ensure_ascii=False)[:12000]})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Please fix these validation issues in your JSON plan and return the corrected "
                        "complete JSON object:\n"
                        f"{err_bullet}\n"
                        f"Remember: valid cue IDs are 0..{len(cues) - 1}, clips must not overlap, "
                        f"and return {options.clip_count} clips."
                    ),
                }
            )

    logger.warning("Narrative planner falling back to deterministic salvage after errors: %s", last_errors)
    salvaged = _salvage_plan(last_payload, cues, options, total_duration)
    salvaged.usage = total_usage
    return salvaged
