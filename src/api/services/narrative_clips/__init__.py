"""AI Narrative Clips & Hook Video generation skill for DubbLM."""

from .models import (
    AlignedCue,
    AlignedWord,
    ClipFormat,
    ClipPlanItem,
    DEFAULT_BRAND_NAME,
    DEFAULT_BRAND_URL,
    DEFAULT_CLIPS_MODEL,
    GenerateClipsOptions,
    HookBeatPlan,
    HookPlan,
    NarrativePlan,
    VALID_CLIP_FORMATS,
)
from .service import NarrativeClipsService, resolve_brand_url

__all__ = [
    "AlignedCue",
    "AlignedWord",
    "ClipFormat",
    "ClipPlanItem",
    "DEFAULT_BRAND_NAME",
    "DEFAULT_BRAND_URL",
    "DEFAULT_CLIPS_MODEL",
    "GenerateClipsOptions",
    "HookBeatPlan",
    "HookPlan",
    "NarrativeClipsService",
    "NarrativePlan",
    "VALID_CLIP_FORMATS",
    "resolve_brand_url",
]
