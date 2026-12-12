from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import types
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.api.database.models import Base, NarrativeClipJob, Project, ProjectStatus
from src.api.database.session import get_db


def _load_clips_routes_module():
    """Import ``src.api.routes.clips`` without triggering unrelated heavy route imports."""
    try:
        from src.api.routes import clips as mod
        return mod
    except ModuleNotFoundError:
        # Host test venv may lack librosa (only needed by process.py -> tasks.py).
        routes_pkg = types.ModuleType("src.api.routes")
        routes_pkg.__path__ = [str(Path("src/api/routes").resolve())]
        sys.modules.setdefault("src.api.routes", routes_pkg)
        spec = importlib.util.spec_from_file_location(
            "src.api.routes.clips",
            Path("src/api/routes/clips.py").resolve(),
        )
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules["src.api.routes.clips"] = mod
        spec.loader.exec_module(mod)
        return mod


clips_routes = _load_clips_routes_module()
from src.api.services.narrative_clips.alignment import (
    WavEnergyIndex,
    align_cues_in_local_window,
    align_segments_to_asr_words,
    build_cues_from_timed_segments,
    chunk_words_kinetic,
    chunk_words_standard,
    is_bad_end,
    merge_search_windows,
    strip_tts_markup,
    write_ass_kinetic,
    write_ass_standard,
    write_srt,
)
from src.api.services.narrative_clips.service import (
    _resolve_selected_ranges,
    load_artifact_cues,
)
from src.api.services.narrative_clips.assets import (
    render_bottom_scrim,
    render_chapter_badge,
    render_intertitle_card,
    render_intro_card,
    render_lower_third,
    render_outro_card,
    render_vertical_window_frame,
    render_watermark,
)
from src.api.services.narrative_clips.models import (
    AlignedCue,
    AlignedWord,
    DEFAULT_CLIPS_MODEL,
    GenerateClipsOptions,
)
from src.api.services.narrative_clips.planner import (
    plan_narrative_clips,
    slugify_title,
    validate_plan_payload,
)
from src.api.services.narrative_clips.renderer import (
    probe_video_stream,
    render_hook_video,
    render_narrative_clip,
    resolve_target_canvas,
)


# -------------------- Alignment & Subtitles --------------------


def test_strip_tts_markup_removes_all_tag_styles() -> None:
    raw = "Привет, <short pause> [chuckle] это |важно| для AlphaFold. <long pause>"
    assert strip_tts_markup(raw) == "Привет, это важно для AlphaFold."


def test_align_segments_preserves_gt_orthography_and_tracks_asr_shift() -> None:
    gt = [
        {
            "speaker": "SPEAKER_C",
            "text": "Мы очень гордимся успехом AlphaFold. <short pause> Это только начало пути.",
        }
    ]
    # Simulate ASR shifted by +12s with misspellings ("альфафолд")
    asr_words = [
        {"w": "Мы", "s": 12.0, "e": 12.2, "n": "мы"},
        {"w": "очень", "s": 12.2, "e": 12.5, "n": "очень"},
        {"w": "гордимся", "s": 12.5, "e": 13.0, "n": "гордимся"},
        {"w": "успехом", "s": 13.0, "e": 13.5, "n": "успехом"},
        {"w": "альфафолд", "s": 13.5, "e": 14.3, "n": "альфафолд"},
        {"w": "Это", "s": 15.0, "e": 15.3, "n": "это"},
        {"w": "только", "s": 15.3, "e": 15.7, "n": "только"},
        {"w": "начало", "s": 15.7, "e": 16.2, "n": "начало"},
        {"w": "пути", "s": 16.2, "e": 16.6, "n": "пути"},
    ]

    cues = align_segments_to_asr_words(gt, asr_words, total_duration=20.0)
    assert len(cues) == 2
    assert cues[0].text == "Мы очень гордимся успехом AlphaFold."
    assert cues[0].start == pytest.approx(12.0, abs=0.05)
    assert cues[0].end == pytest.approx(14.3, abs=0.05)
    assert cues[1].text == "Это только начало пути."
    assert cues[1].start == pytest.approx(15.0, abs=0.05)
    assert cues[1].end == pytest.approx(16.6, abs=0.05)


def test_chunk_words_avoids_dangling_prepositions_and_writes_srt_ass(tmp_path: Path) -> None:
    tokens = (
        "Тогда нас было всего несколько человек на чердаке в районе Рассел-сквер "
        "в центре Лондона и привлечь инвестиции под такой проект было невероятно сложно."
    ).split()
    words = [AlignedWord(text=tok, start=i * 0.4, end=(i + 1) * 0.4 - 0.02) for i, tok in enumerate(tokens)]

    cues = chunk_words_standard(words, max_line_chars=36, max_lines=2)
    assert len(cues) >= 2
    for cue in cues[:-1]:
        last_tok = cue["text"].replace("\n", " ").split()[-1]
        assert not is_bad_end(last_tok), f"Cue ended on bad word: {cue['text']!r}"

    srt_path = tmp_path / "test.srt"
    ass_h = tmp_path / "test_h.ass"
    ass_v = tmp_path / "test_v.ass"
    write_srt(cues, srt_path)
    write_ass_standard(cues, ass_h, width=1920, height=1080, is_vertical=False)
    write_ass_standard(cues, ass_v, width=1080, height=1920, is_vertical=True)
    assert "-->" in srt_path.read_text(encoding="utf-8")
    assert "PlayResX: 1920" in ass_h.read_text(encoding="utf-8")
    assert "PlayResX: 1080" in ass_v.read_text(encoding="utf-8")

    k_chunks = chunk_words_kinetic(words, max_line_chars=22, max_words=4)
    ass_k = tmp_path / "test_k.ass"
    write_ass_kinetic(k_chunks, ass_k, width=1080, height=1920, is_vertical=True)
    assert "{\\c&H0066D1FF&}" in ass_k.read_text(encoding="utf-8")


def test_wav_energy_index_snaps_to_silence_trough(tmp_path: Path) -> None:
    sr = 16000
    t = np.linspace(0, 3.0, sr * 3, endpoint=False)
    sig = np.zeros_like(t)
    # Speech burst 1: 0.2s..0.9s; silence: 0.9s..1.25s; speech burst 2: 1.25s..2.2s
    sig[(t >= 0.2) & (t < 0.9)] = 0.4 * np.sin(2 * np.pi * 440 * t[(t >= 0.2) & (t < 0.9)])
    sig[(t >= 1.25) & (t < 2.2)] = 0.4 * np.sin(2 * np.pi * 440 * t[(t >= 1.25) & (t < 2.2)])

    wav_path = tmp_path / "synth.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((sig * 32767).astype(np.int16).tobytes())

    idx = WavEnergyIndex(wav_path)
    snapped_s = idx.snap_start(1.25, prev_word_end=0.90)
    snapped_e = idx.snap_end(2.20, next_word_start=2.80)
    assert 0.92 <= snapped_s <= 1.25
    assert 2.20 <= snapped_e <= 2.60


# -------------------- Planner Validation & Repair --------------------


def _make_sample_cues(count: int = 30, step: float = 10.0) -> list[AlignedCue]:
    cues: list[AlignedCue] = []
    for i in range(count):
        s = i * step
        e = s + step - 0.5
        cues.append(
            AlignedCue(
                cue_id=i,
                start=s,
                end=e,
                speaker="SPEAKER_C",
                text=f"Предложение номер {i} о науке и будущем ИИ.",
                words=[AlignedWord(text=f"Слово{i}", start=s, end=e)],
            )
        )
    return cues


def test_validate_plan_payload_accepts_valid_and_rejects_overlap() -> None:
    cues = _make_sample_cues(30, step=10.0)
    opts = GenerateClipsOptions(clip_count=2, include_hook=True)
    valid_payload = {
        "speaker_name": "Демис Хассабис",
        "speaker_role": "Основатель DeepMind",
        "event_context": "MIT • 2026",
        "clips": [
            {"title": "Чердак в Лондоне", "ranges": [[1, 5]], "hook": "Хук 1", "summary": "Сум 1", "post_caption": "Пост 1"},
            {"title": "Четыре миллиона учёных", "ranges": [[12, 16]], "hook": "Хук 2", "summary": "Сум 2", "post_caption": "Пост 2"},
        ],
        "hook": {
            "title": "20 лет на ИИ",
            "intro_badge": "2010 • ЛОНДОН",
            "intro_lines": ["В 2010 ГОДУ", "ОН ЗАЛОЖИЛ 20 ЛЕТ"],
            "intro_subtitle": "Демис Хассабис",
            "beats": [
                {"start_cue": 1, "end_cue": 1, "chapter_tag": "НАЧАЛО"},
                {"start_cue": 4, "end_cue": 4, "chapter_tag": "ФИНАЛ", "intertitle_before": "СЕГОДНЯ"},
            ],
            "outro_kicker": "ПОЛНЫЙ РАЗГОВОР",
            "outro_title": "Демис Хассабис в MIT",
            "outro_subtitle": "47 минут на русском",
            "post_caption": "Хук пост",
        },
    }
    plan, errs = validate_plan_payload(valid_payload, cues, opts, total_duration=300.0)
    assert plan is not None
    assert not errs
    assert len(plan.clips) == 2
    assert plan.hook is not None
    assert slugify_title("Чердак в Лондоне") == "cherdak_v_londone"

    # Overlapping second clip triggers validation error
    bad_payload = json.loads(json.dumps(valid_payload))
    bad_payload["clips"][1]["ranges"] = [[3, 8]]
    _, bad_errs = validate_plan_payload(bad_payload, cues, opts, total_duration=300.0)
    assert any("overlaps" in e for e in bad_errs)


def test_plan_narrative_clips_defaults_to_gemini_flash_latest_and_repairs() -> None:
    cues = _make_sample_cues(20, step=10.0)
    opts = GenerateClipsOptions(clip_count=2, include_hook=False)
    assert opts.model == DEFAULT_CLIPS_MODEL == "~google/gemini-flash-latest"

    calls: list[dict] = []
    responses = [
        # Attempt 1: out-of-bounds cue -> triggers repair round
        {
            "choices": [{"message": {"content": json.dumps({"clips": [{"title": "Плохой", "ranges": [[0, 999]]}]})}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        },
        # Attempt 2: repaired valid plan
        {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "speaker_name": "Спикер",
                                "speaker_role": "Исследователь",
                                "clips": [
                                    {"title": "Первая история", "ranges": [[0, 4]], "hook": "H1", "summary": "S1"},
                                    {"title": "Вторая история", "ranges": [[10, 14]], "hook": "H2", "summary": "S2"},
                                ],
                            }
                        )
                    }
                }
            ],
            "usage": {"prompt_tokens": 150, "completion_tokens": 60},
        },
    ]

    def fake_chat(messages, *, model, **kwargs):
        calls.append({"model": model, "n_messages": len(messages)})
        return responses[len(calls) - 1]

    with patch("src.api.services.narrative_clips.planner.chat_completion", side_effect=fake_chat):
        plan = plan_narrative_clips(
            project_name="Test Talk",
            target_lang="ru",
            total_duration=200.0,
            cues=cues,
            options=opts,
        )

    assert len(calls) == 2
    assert calls[0]["model"] == "~google/gemini-flash-latest"
    assert len(plan.clips) == 2
    assert plan.usage["attempts"] == 2
    assert plan.usage["prompt_tokens"] == 250


# -------------------- Format Resolution & Adaptive Graphics --------------------


def test_resolve_target_canvas_handles_original_horizontal_vertical() -> None:
    assert resolve_target_canvas(1920, 1080, "original") == (1920, 1080, False)
    assert resolve_target_canvas(1080, 1920, "original") == (1080, 1920, True)
    assert resolve_target_canvas(3840, 2160, "original") == (1920, 1080, False)
    assert resolve_target_canvas(1080, 1920, "horizontal") == (1920, 1080, False)
    assert resolve_target_canvas(1920, 1080, "vertical") == (1080, 1920, True)


def test_adaptive_assets_render_both_orientations(tmp_path: Path) -> None:
    for w, h, is_v in [(1920, 1080, False), (1080, 1920, True)]:
        tag = "v" if is_v else "h"
        paths = [
            render_bottom_scrim(tmp_path / f"scrim_{tag}.png", w, h),
            render_watermark(tmp_path / f"wm_{tag}.png", w, h, brand_name="ИИ Борщ", is_vertical=is_v),
            render_lower_third(
                tmp_path / f"lt_{tag}.png", w, h,
                speaker_name="Демис Хассабис",
                speaker_role="Основатель DeepMind • MIT",
                is_vertical=is_v,
            ),
            render_chapter_badge(
                tmp_path / f"ch_{tag}.png", w, h,
                chapter_tag="2010 • ЧЕРДАК В ЛОНДОНЕ",
                subtitle="Демис Хассабис",
                is_vertical=is_v,
            ),
            render_intro_card(
                tmp_path / f"intro_{tag}.png", w, h,
                badge="2010 • ЛОНДОН",
                lines=["В 2010 ГОДУ", "ОН ЗАЛОЖИЛ 20 ЛЕТ", "НА СОЗДАНИЕ ИИ"],
                subtitle="Демис Хассабис • DeepMind",
                context_line="MIT • Декабрь 2026",
                is_vertical=is_v,
            ),
            render_intertitle_card(
                tmp_path / f"inter_{tag}.png", w, h,
                title="СЕГОДНЯ", subtitle="MIT • 2026", is_vertical=is_v,
            ),
            render_outro_card(
                tmp_path / f"outro_{tag}.png", w, h,
                kicker="ПОЛНЫЙ РАЗГОВОР",
                title="Демис Хассабис в MIT",
                subtitle="47 минут на русском",
                branding=True, brand_name="ИИ Борщ",
                is_vertical=is_v,
            ),
        ]
        if is_v:
            paths.append(
                render_vertical_window_frame(
                    tmp_path / "frame_v.png", w, h,
                    win_top=330, win_bottom=1410, branding=True, brand_name="ИИ Борщ",
                )
            )
        for p in paths:
            assert p.exists()
            im = Image.open(p)
            assert im.size == (w, h)
            assert im.mode == "RGBA"


# -------------------- End-to-End FFmpeg Smoke Render (Horizontal & Vertical Hook) --------------------


def test_ffmpeg_renders_clip_and_hook_in_horizontal_and_vertical(tmp_path: Path) -> None:
    src_mp4 = tmp_path / "source.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=4",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=4",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ac", "2", "-shortest", str(src_mp4),
        ],
        check=True,
    )
    src_info = probe_video_stream(src_mp4)
    words = [
        AlignedWord(text="Привет,", start=0.2, end=0.8),
        AlignedWord(text="мир", start=0.8, end=1.4),
        AlignedWord(text="искусственного", start=1.4, end=2.2),
        AlignedWord(text="интеллекта.", start=2.2, end=2.9),
    ]

    for fmt, expect_w, expect_h, expect_v in [
        ("horizontal", 1920, 1080, False),
        ("vertical", 1080, 1920, True),
    ]:
        opts = GenerateClipsOptions(format=fmt, branding=True, brand_url="ai-borsch.ru")
        clip_mp4 = tmp_path / f"clip_{fmt}.mp4"
        clip_srt = tmp_path / f"clip_{fmt}.srt"
        cmeta = render_narrative_clip(
            src_video=src_mp4,
            src_info=src_info,
            time_ranges=[(0.0, 3.0)],
            clip_words=words,
            out_mp4=clip_mp4,
            out_srt=clip_srt,
            work_dir=tmp_path / f"work_clip_{fmt}",
            options=opts,
            speaker_name="Тест Спикер",
            speaker_role="MIT",
        )
        assert clip_mp4.exists() and clip_srt.exists()
        assert cmeta["width"] == expect_w and cmeta["height"] == expect_h
        assert cmeta["isVertical"] is expect_v
        probed_clip = probe_video_stream(clip_mp4)
        assert (probed_clip["width"], probed_clip["height"]) == (expect_w, expect_h)

        # Hook MUST follow the chosen format (16:9 when horizontal, 9:16 when vertical)
        hook_mp4 = tmp_path / f"hook_{fmt}.mp4"
        hook_srt = tmp_path / f"hook_{fmt}.srt"
        timeline = [
            {
                "type": "card", "id": "intro", "card_kind": "intro", "dur": 1.0, "bg_t": 0.5,
                "badge": "2026 • MIT", "lines": ["ТЕСТОВЫЙ", "ХУК РОЛИК"],
                "subtitle": "Тест Спикер", "context_line": "MIT", "fade_in": 0.15, "fade_out": 0.15,
            },
            {
                "type": "beat", "id": "b0", "start": 0.2, "end": 2.4,
                "chapter_tag": "ГЛАВА 1", "words": words[:3],
            },
            {
                "type": "card", "id": "outro", "card_kind": "outro", "dur": 1.0, "bg_t": 1.0,
                "kicker": "ПОЛНЫЙ РАЗГОВОР", "title": "Тест Спикер", "subtitle": "Смотреть на ИИ Борщ",
                "fade_in": 0.15, "fade_out": 0.2,
            },
        ]
        hmeta = render_hook_video(
            src_video=src_mp4,
            src_info=src_info,
            timeline_items=timeline,
            out_mp4=hook_mp4,
            out_srt=hook_srt,
            work_dir=tmp_path / f"work_hook_{fmt}",
            options=opts,
            speaker_subtitle="Тест Спикер",
        )
        assert hook_mp4.exists() and hook_srt.exists()
        assert hmeta["width"] == expect_w and hmeta["height"] == expect_h
        assert hmeta["isVertical"] is expect_v
        probed_hook = probe_video_stream(hook_mp4)
        assert (probed_hook["width"], probed_hook["height"]) == (expect_w, expect_h)


# -------------------- API Routes Tests --------------------


def _build_test_client(tmp_path: Path):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    app = FastAPI()
    app.include_router(clips_routes.router, prefix="/api/v1")

    def override_get_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    return TestClient(app), SessionLocal


def test_clips_api_lifecycle_defaults_files_and_cancel(tmp_path: Path, monkeypatch) -> None:
    client, SessionLocal = _build_test_client(tmp_path)

    # Point ProjectManager at tmp_path
    class _FakeSettings:
        projects_dir = tmp_path / "projects"

    monkeypatch.setattr("src.api.services.project_manager.get_settings", lambda: _FakeSettings())

    db = SessionLocal()
    proj = Project(
        id="proj_testclips1",
        name="Demis Talk",
        status=ProjectStatus.DUBBED,
        config={"targetLang": "ru", "borsch": {"url": "https://watch.ai-borsch.ru/watch/abc123"}},
    )
    draft = Project(id="proj_draft1", name="Draft", status=ProjectStatus.DRAFT, config={})
    db.add_all([proj, draft])
    db.commit()
    db.close()

    # Reject non-dubbed project
    r_bad = client.post("/api/v1/projects/proj_draft1/clips/generate", json={})
    assert r_bad.status_code == 400

    # Latest before any job -> null + resolved default model & Borsch URL
    r_latest0 = client.get("/api/v1/projects/proj_testclips1/clips/jobs/latest")
    assert r_latest0.status_code == 200
    d0 = r_latest0.json()
    assert d0["job"] is None
    assert d0["defaultModel"] == "~google/gemini-flash-latest"
    assert d0["defaultBrandUrl"] == "https://watch.ai-borsch.ru/watch/abc123"

    # Start job with default payload -> format="original", model="~google/gemini-flash-latest"
    dispatched: list[str] = []
    monkeypatch.setattr(clips_routes, "_dispatch_clip_task", lambda jid: (dispatched.append(jid), "celery_tid_1")[1])

    r_start = client.post("/api/v1/projects/proj_testclips1/clips/generate", json={})
    assert r_start.status_code == 200
    job_data = r_start.json()
    job_id = job_data["jobId"]
    assert job_data["status"] == "queued"
    assert job_data["options"]["format"] == "original"
    assert job_data["options"]["model"] == "~google/gemini-flash-latest"
    assert job_data["options"]["clipCount"] == 3
    assert job_data["options"]["includeHook"] is True
    assert job_data["options"]["brandUrl"] == "https://watch.ai-borsch.ru/watch/abc123"
    assert dispatched == [job_id]

    # Second concurrent start returns existing active job without double-dispatching
    r_dup = client.post("/api/v1/projects/proj_testclips1/clips/generate", json={"format": "vertical"})
    assert r_dup.status_code == 200
    assert r_dup.json()["jobId"] == job_id
    assert len(dispatched) == 1

    # Poll status
    r_poll = client.get(f"/api/v1/projects/proj_testclips1/clips/jobs/{job_id}")
    assert r_poll.status_code == 200
    assert r_poll.json()["jobId"] == job_id

    # Serve generated file (including Range 206) and block path traversal
    job_dir = tmp_path / "projects" / "proj_testclips1" / "clips" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    sample_mp4 = job_dir / "01_test.mp4"
    sample_mp4.write_bytes(b"0123456789abcdef")

    r_range = client.get(
        f"/api/v1/projects/proj_testclips1/clips/jobs/{job_id}/files/01_test.mp4",
        headers={"Range": "bytes=0-3"},
    )
    assert r_range.status_code == 206
    assert r_range.content == b"0123"

    r_dl = client.get(
        f"/api/v1/projects/proj_testclips1/clips/jobs/{job_id}/files/01_test.mp4?download=1"
    )
    assert r_dl.status_code == 200
    assert "attachment" in r_dl.headers.get("content-disposition", "")

    r_trav = client.get(
        f"/api/v1/projects/proj_testclips1/clips/jobs/{job_id}/files/secret.py"
    )
    assert r_trav.status_code == 400

    # Cancel active job
    revoked: list[str] = []
    monkeypatch.setattr(clips_routes, "_revoke_clip_task", lambda tid: revoked.append(tid))
    r_cancel = client.delete(f"/api/v1/projects/proj_testclips1/clips/jobs/{job_id}")
    assert r_cancel.status_code == 200
    assert revoked == ["celery_tid_1"]
    assert not job_dir.exists()

    # Now a new job with explicit vertical format can start
    r_vert = client.post(
        "/api/v1/projects/proj_testclips1/clips/generate",
        json={"format": "vertical", "clipCount": 2, "includeHook": True},
    )
    assert r_vert.status_code == 200
    assert r_vert.json()["options"]["format"] == "vertical"
    assert r_vert.json()["options"]["clipCount"] == 2


# -------------------- Artifact-First & Local-Window Alignment Tests --------------------


def test_build_cues_from_timed_segments_and_merge_windows() -> None:
    segs = [
        {
            "speaker": "SPEAKER_C",
            "start": 10.0,
            "end": 22.0,
            "text": "В 2010 году мы основали DeepMind. <short pause> Нас было несколько человек на чердаке.",
        }
    ]
    cues = build_cues_from_timed_segments(segs)
    assert len(cues) == 2
    assert cues[0].start == pytest.approx(10.0, abs=0.05)
    assert cues[-1].end == pytest.approx(22.0, abs=0.05)
    assert cues[0].words[0].text == "В"
    assert cues[1].words[-1].text == "чердаке."

    merged = merge_search_windows([(100.0, 140.0), (130.0, 175.0), (185.0, 210.0), (500.0, 560.0)], gap_threshold=15.0)
    assert merged == [(100.0, 210.0), (500.0, 560.0)]


def test_wav_energy_index_with_offset_snaps_local_slice(tmp_path: Path) -> None:
    sr = 16000
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    sig = np.zeros_like(t)
    # Local slice starts at video offset 100.0s: speech at 100.4..101.6s
    sig[(t >= 0.4) & (t < 1.6)] = 0.35 * np.sin(2 * np.pi * 330 * t[(t >= 0.4) & (t < 1.6)])
    wav_path = tmp_path / "slice.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((sig * 32767).astype(np.int16).tobytes())

    energy = WavEnergyIndex(wav_path, offset_sec=100.0)
    t0 = energy.snap_start(100.40)
    t1 = energy.snap_end(101.60)
    assert 100.10 <= t0 <= 100.40
    assert 101.60 <= t1 <= 101.95


def test_align_cues_in_local_window_locks_target_and_detects_mismatch() -> None:
    cues = build_cues_from_timed_segments(
        [
            {"speaker": "C", "start": 0.0, "end": 3.0, "text": "Контекст до цитаты."},
            {"speaker": "C", "start": 3.0, "end": 6.0, "text": "Мы стоим у самого подножия сингулярности."},
            {"speaker": "C", "start": 6.0, "end": 9.0, "text": "Контекст после цитаты."},
        ]
    )
    # Padded local ASR window at 1470..1485s with extra surrounding speech
    window_asr = [
        {"w": "летом", "s": 1470.0, "e": 1470.5, "n": "летом"},
        {"w": "контекст", "s": 1473.0, "e": 1473.6, "n": "контекст"},
        {"w": "до", "s": 1473.6, "e": 1473.9, "n": "до"},
        {"w": "цитаты", "s": 1473.9, "e": 1474.5, "n": "цитаты"},
        {"w": "что", "s": 1475.6, "e": 1475.85, "n": "что"},
        {"w": "мы", "s": 1475.95, "e": 1476.15, "n": "мы"},
        {"w": "стоим", "s": 1476.15, "e": 1476.50, "n": "стоим"},
        {"w": "у", "s": 1476.50, "e": 1476.62, "n": "у"},
        {"w": "самого", "s": 1476.62, "e": 1476.88, "n": "самого"},
        {"w": "подножия", "s": 1476.88, "e": 1477.50, "n": "подножия"},
        {"w": "сингулярности", "s": 1477.50, "e": 1478.35, "n": "сингулярности"},
        {"w": "контекст", "s": 1479.0, "e": 1479.5, "n": "контекст"},
        {"w": "после", "s": 1479.5, "e": 1479.9, "n": "после"},
        {"w": "цитаты", "s": 1479.9, "e": 1480.4, "n": "цитаты"},
    ]

    words, ratio, prev_e, next_s = align_cues_in_local_window(
        [cues[1]],
        window_asr,
        prefix_cues=[cues[0]],
        suffix_cues=[cues[2]],
    )
    assert ratio == pytest.approx(1.0)
    assert words[0].text == "Мы" and words[0].start == pytest.approx(1475.95)
    assert words[-1].text == "сингулярности." and words[-1].end == pytest.approx(1478.35)
    assert prev_e == pytest.approx(1475.85)
    assert next_s == pytest.approx(1479.0)

    # Completely unrelated ASR words -> low match ratio triggers fallback
    unrelated = [{"w": "яблоко", "s": 10.0, "e": 10.4, "n": "яблоко"}, {"w": "груша", "s": 10.5, "e": 11.0, "n": "груша"}]
    _, bad_ratio, _, _ = align_cues_in_local_window([cues[1]], unrelated)
    assert bad_ratio < 0.2


def test_timing_map_fast_path_skips_whisper_completely_for_clips(tmp_path: Path, monkeypatch) -> None:
    _, SessionLocal = _build_test_client(tmp_path)

    class _FakeSettings:
        projects_dir = tmp_path / "projects"

    monkeypatch.setattr("src.api.services.project_manager.get_settings", lambda: _FakeSettings())

    proj_id = "proj_tmap1"
    proj_dir = tmp_path / "projects" / proj_id
    (proj_dir / "artifacts").mkdir(parents=True)
    (proj_dir / "results").mkdir(parents=True)
    (proj_dir / "clips").mkdir(parents=True)

    # Create tiny 4s video
    vid = proj_dir / "results" / "talk_ru.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=4",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=4",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ac", "2", "-shortest", str(vid),
        ],
        check=True,
    )

    # Write persisted timing_map.json artifact
    timing_map = {
        "version": 1,
        "target_language": "ru",
        "timing_adjustments": [],
        "segments": [
            {"sequence": 0, "speaker": "SPEAKER_A", "start": 0.3, "end": 3.5, "text": "Первая фраза про ИИ. Вторая фраза про науку."}
        ],
    }
    (proj_dir / "artifacts" / "timing_map.json").write_text(json.dumps(timing_map, ensure_ascii=False), encoding="utf-8")

    db = SessionLocal()
    proj = Project(id=proj_id, name="Talk", status=ProjectStatus.DUBBED, config={"targetLang": "ru"})
    db.add(proj)
    db.commit()

    cues, mode, is_result_timed, gt = load_artifact_cues(
        proj_id, proj, db, video_path=vid, result_duration=4.0
    )
    db.close()

    assert mode == "timing_map"
    assert is_result_timed is True
    assert len(cues) == 2

    from src.api.services.narrative_clips.models import ClipPlanItem, NarrativePlan

    plan = NarrativePlan(
        speaker_name="Спикер",
        speaker_role="MIT",
        event_context="MIT",
        clips=[ClipPlanItem(title="Тест", slug="test", ranges=[(0, 1)], hook="", summary="", post_caption="")],
        hook=None,
    )

    def _boom(*args, **kwargs):
        raise AssertionError("Whisper must NOT be called for timing_map narrative clips!")

    monkeypatch.setattr("src.api.services.narrative_clips.service.run_faster_whisper_words", _boom)
    monkeypatch.setattr("src.api.services.narrative_clips.service.load_or_build_aligned_cues", _boom)

    resolved, final_mode = _resolve_selected_ranges(
        video_path=vid,
        cues=cues,
        plan=plan,
        is_result_timed=is_result_timed,
        alignment_mode=mode,
        source_duration=4.0,
        total_duration=4.0,
        target_lang="ru",
        gt_segments=gt,
        cache_dir=proj_dir / "clips" / "_cache",
        work_dir=tmp_path / "work",
    )
    assert final_mode == "timing_map"
    assert (0, 1) in resolved
    (t0, t1), words = resolved[(0, 1)]
    assert 0.0 <= t0 < t1 <= 4.0
    assert len(words) == 8


def test_object_storage_discover_separates_timing_map_from_report_json() -> None:
    from src.api.services.object_storage import ObjectStorage

    class _FakeS3Settings:
        s3_enabled = True
        s3_bucket = "test-bucket"
        s3_prefix = "dubblm"
        s3_endpoint_url = "https://s3.example.com"
        s3_access_key = "k"
        s3_secret_key = "s"
        s3_region = "us-east-1"
        s3_addressing_style = "auto"
        keep_debug_artifacts = False

    store = ObjectStorage(settings=_FakeS3Settings())  # type: ignore[arg-type]

    fake_keys = [
        "dubblm/proj_x/source/in.webm",
        "dubblm/proj_x/results/in_ru.mp4",
        "dubblm/proj_x/results/in_ru.srt",
        "dubblm/proj_x/results/in_ru.result.srt",
        "dubblm/proj_x/report/report.md",
        "dubblm/proj_x/report/report.json",
        "dubblm/proj_x/report/timing_map.json",
    ]
    with (
        patch.object(ObjectStorage, "is_enabled", return_value=True),
        patch.object(ObjectStorage, "list_keys", return_value=fake_keys),
    ):
        meta = store.discover_storage_meta("proj_x")

    assert meta is not None
    assert meta["reportJsonKey"] == "dubblm/proj_x/report/report.json"
    assert meta["timingMapKey"] == "dubblm/proj_x/report/timing_map.json"
    assert "dubblm/proj_x/results/in_ru.result.srt" in meta["resultSrtKeys"]
