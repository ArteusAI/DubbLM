"""Data models and option schemas for the AI narrative clips skill."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple

ClipFormat = Literal["original", "horizontal", "vertical"]

DEFAULT_CLIPS_MODEL = "~google/gemini-flash-latest"
VALID_CLIP_FORMATS: Tuple[str, ...] = ("original", "horizontal", "vertical")
DEFAULT_BRAND_NAME = "ИИ Борщ"
DEFAULT_BRAND_URL = "ai-borsch.ru"


@dataclass
class GenerateClipsOptions:
    """User-facing options for generating narrative clips and a hook video."""

    clip_count: int = 3
    include_hook: bool = True
    format: ClipFormat = "original"
    model: str = DEFAULT_CLIPS_MODEL
    focus: str = ""
    branding: bool = True
    brand_name: str = DEFAULT_BRAND_NAME
    brand_url: str = DEFAULT_BRAND_URL

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "GenerateClipsOptions":
        raw = data or {}
        try:
            clip_count = int(raw.get("clipCount", raw.get("clip_count", 3)))
        except (TypeError, ValueError):
            clip_count = 3
        clip_count = max(1, min(5, clip_count))

        fmt = str(raw.get("format", "original") or "original").strip().lower()
        if fmt not in VALID_CLIP_FORMATS:
            fmt = "original"

        model = str(raw.get("model") or DEFAULT_CLIPS_MODEL).strip() or DEFAULT_CLIPS_MODEL
        focus = str(raw.get("focus") or "").strip()[:500]
        include_hook = bool(raw.get("includeHook", raw.get("include_hook", True)))
        branding = bool(raw.get("branding", True))
        brand_name = str(raw.get("brandName", raw.get("brand_name", DEFAULT_BRAND_NAME)) or DEFAULT_BRAND_NAME).strip()[:60]
        brand_url = str(raw.get("brandUrl", raw.get("brand_url", "")) or "").strip()[:200]

        return cls(
            clip_count=clip_count,
            include_hook=include_hook,
            format=fmt,  # type: ignore[arg-type]
            model=model,
            focus=focus,
            branding=branding,
            brand_name=brand_name,
            brand_url=brand_url,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "clipCount": self.clip_count,
            "includeHook": self.include_hook,
            "format": self.format,
            "model": self.model,
            "focus": self.focus,
            "branding": self.branding,
            "brandName": self.brand_name,
            "brandUrl": self.brand_url,
        }


@dataclass
class AlignedWord:
    """Single display word aligned to the final rendered video timeline."""

    text: str
    start: float
    end: float

    def to_dict(self) -> Dict[str, Any]:
        return {"text": self.text, "start": round(self.start, 3), "end": round(self.end, 3)}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AlignedWord":
        return cls(text=str(d["text"]), start=float(d["start"]), end=float(d["end"]))


@dataclass
class AlignedCue:
    """Sentence-level cue aligned to the final rendered video timeline."""

    cue_id: int
    start: float
    end: float
    speaker: str
    text: str
    words: List[AlignedWord] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cueId": self.cue_id,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "speaker": self.speaker,
            "text": self.text,
            "words": [w.to_dict() for w in self.words],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AlignedCue":
        return cls(
            cue_id=int(d["cueId"]),
            start=float(d["start"]),
            end=float(d["end"]),
            speaker=str(d.get("speaker") or "SPEAKER"),
            text=str(d.get("text") or ""),
            words=[AlignedWord.from_dict(w) for w in (d.get("words") or [])],
        )


@dataclass
class ClipPlanItem:
    """Editorial plan for one standalone narrative clip."""

    title: str
    slug: str
    ranges: List[Tuple[int, int]]  # inclusive (start_cue_id, end_cue_id)
    hook: str
    summary: str
    post_caption: str
    speaker_name: str = ""
    speaker_role: str = ""


@dataclass
class HookBeatPlan:
    """One spoken quote beat inside a narrative hook trailer."""

    start_cue: int
    end_cue: int
    chapter_tag: str
    intertitle_before: str = ""
    intertitle_sub: str = ""


@dataclass
class HookPlan:
    """Editorial plan for a hook trailer video."""

    title: str
    intro_badge: str
    intro_lines: List[str]
    intro_subtitle: str
    beats: List[HookBeatPlan]
    outro_kicker: str
    outro_title: str
    outro_subtitle: str
    post_caption: str = ""


@dataclass
class NarrativePlan:
    """Complete LLM editorial plan for clips + optional hook."""

    speaker_name: str
    speaker_role: str
    event_context: str
    clips: List[ClipPlanItem]
    hook: Optional[HookPlan] = None
    usage: Dict[str, Any] = field(default_factory=dict)
