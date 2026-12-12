"""Adaptive FFmpeg renderer for narrative clips and hook trailers (original / 16:9 / 9:16)."""

from __future__ import annotations

import json
import logging
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .alignment import (
    chunk_words_kinetic,
    chunk_words_standard,
    write_ass_kinetic,
    write_ass_standard,
    write_srt,
)
from .assets import (
    render_bottom_scrim,
    render_chapter_badge,
    render_intertitle_card,
    render_intro_card,
    render_lower_third,
    render_outro_card,
    render_vertical_window_frame,
    render_watermark,
    resolve_ass_font_names,
    resolve_fonts_dir,
)
from .models import AlignedWord, ClipFormat, GenerateClipsOptions

logger = logging.getLogger(__name__)


class RenderCancelledError(RuntimeError):
    """Raised when a narrative clip job is cancelled mid-render."""


def _even(val: int) -> int:
    v = max(2, int(round(val)))
    return v - (v % 2)


def probe_video_stream(video_path: Path) -> Dict[str, Any]:
    """Probe width, height, fps, and duration of ``video_path`` via ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate:format=duration",
        "-of", "json",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout or "{}")
    stream = (data.get("streams") or [{}])[0]
    fmt = data.get("format") or {}
    w = int(stream.get("width") or 1920)
    h = int(stream.get("height") or 1080)
    dur = float(fmt.get("duration") or 0.0)
    fps_raw = str(stream.get("r_frame_rate") or "30/1")
    try:
        if "/" in fps_raw:
            num, den = fps_raw.split("/", 1)
            fps = float(num) / max(1.0, float(den))
        else:
            fps = float(fps_raw)
    except Exception:
        fps = 30.0
    # Cap target fps cleanly to 30 or 60 (preserve 60fps when source >= 50fps)
    out_fps = 60 if fps >= 50.0 else (30 if fps <= 32.0 else int(round(fps)))
    return {"width": w, "height": h, "duration": dur, "fps": out_fps}


def resolve_target_canvas(src_w: int, src_h: int, fmt: ClipFormat) -> Tuple[int, int, bool]:
    """Resolve ``(target_width, target_height, is_vertical)`` for the requested format."""
    if fmt == "horizontal":
        return 1920, 1080, False
    if fmt == "vertical":
        return 1080, 1920, True

    # Original orientation, capped cleanly at 1080p short side (preserving source aspect)
    if src_h > src_w:
        tw = min(src_w, 1080)
        th = _even(tw * (src_h / max(1, src_w)))
        return _even(tw), th, True
    th = min(src_h, 1080)
    tw = _even(th * (src_w / max(1, src_h)))
    return tw, _even(th), False


def _run_ffmpeg(cmd: Sequence[str], *, check_cancelled: Optional[Callable[[], bool]] = None) -> subprocess.CompletedProcess:
    if check_cancelled and check_cancelled():
        raise RenderCancelledError("Job cancelled")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        while proc.poll() is None:
            if check_cancelled and check_cancelled():
                proc.kill()
                proc.wait(timeout=5)
                raise RenderCancelledError("Job cancelled")
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                continue
        out, err = proc.communicate()
    except RenderCancelledError:
        raise
    except Exception:
        if proc.poll() is None:
            proc.kill()
        raise
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed (rc={proc.returncode}): {(err or '')[-1200:]}")
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


def _escape_filter_path(path: str) -> str:
    return path.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def _ass_filter_expr(ass_path: Path) -> str:
    fonts_dir = resolve_fonts_dir()
    esc_ass = _escape_filter_path(str(ass_path))
    if fonts_dir:
        esc_fonts = _escape_filter_path(fonts_dir)
        return f"ass=filename='{esc_ass}':fontsdir='{esc_fonts}'"
    return f"ass='{esc_ass}'"


# -------------------- Two-Pass EBU R128 Loudnorm --------------------


def measure_loudnorm(wav_path: Path, *, check_cancelled: Optional[Callable[[], bool]] = None) -> Dict[str, Any]:
    res = _run_ffmpeg(
        [
            "ffmpeg", "-hide_banner", "-i", str(wav_path),
            "-af", "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json",
            "-f", "null", "-",
        ],
        check_cancelled=check_cancelled,
    )
    m = re.search(r'\{[^{}]*"input_i"[^{}]*\}', res.stderr or "", re.S)
    if not m:
        return {}
    try:
        stats = json.loads(m.group(0))
        # Guard against -inf on pure silence
        if not np.isfinite(float(stats.get("input_i", "-inf"))):
            return {}
        return stats
    except Exception:
        return {}


def build_loudnorm_filter(stats: Dict[str, Any]) -> str:
    if not stats or "input_i" not in stats:
        return "loudnorm=I=-14:TP=-1.5:LRA=11"
    return (
        "loudnorm=I=-14:TP=-1.5:LRA=11:"
        f"measured_I={stats['input_i']}:measured_LRA={stats['input_lra']}:"
        f"measured_TP={stats['input_tp']}:measured_thresh={stats['input_thresh']}:"
        f"offset={stats['target_offset']}:linear=true"
    )


# -------------------- Pure-NumPy Scene Cuts & Smart Speaker Framing --------------------


def detect_scene_cuts(
    video_path: Path,
    start: float,
    end: float,
    *,
    fps: float = 4.0,
    min_gap: float = 0.8,
) -> List[float]:
    """Detect hard camera cuts within ``[start, end]`` using pure numpy on 160x90 RGB frames."""
    dur = end - start
    if dur < 1.5:
        return []
    w, h = 160, 90
    cmd = [
        "ffmpeg", "-v", "error",
        "-ss", f"{start:.3f}", "-t", f"{dur:.3f}",
        "-i", str(video_path),
        "-vf", f"fps={fps},scale={w}:{h}",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0 or not res.stdout:
        return []
    raw = np.frombuffer(res.stdout, dtype=np.uint8)
    n = len(raw) // (w * h * 3)
    if n < 3:
        return []
    frames = raw[: n * w * h * 3].reshape(n, h, w, 3).astype(np.float32)

    cuts: List[float] = []
    prev_hist = None
    for i in range(n):
        # Coarse 8x8x8 RGB histogram
        q = (frames[i] / 32.0).astype(np.int32).clip(0, 7)
        bins = q[:, :, 0] * 64 + q[:, :, 1] * 8 + q[:, :, 2]
        hist = np.bincount(bins.ravel(), minlength=512).astype(np.float32)
        hist /= hist.sum() + 1e-8
        if prev_hist is not None:
            bc = float(np.sum(np.sqrt(prev_hist * hist)))
            bhatt = float(np.sqrt(max(0.0, 1.0 - bc)))
            mad = float(np.mean(np.abs(frames[i] - frames[i - 1])))
            if bhatt > 0.24 or mad > 24.0:
                t_cut = round(start + i / fps, 3)
                if (t_cut - start) >= min_gap and (end - t_cut) >= min_gap:
                    if not cuts or (t_cut - cuts[-1]) >= min_gap:
                        cuts.append(t_cut)
        prev_hist = hist
    return cuts


def estimate_subject_square_crop(
    video_path: Path,
    t_start: float,
    t_end: float,
    src_w: int,
    src_h: int,
) -> str:
    """Estimate an optimal square crop (``crop=W:H:X:Y``) centered on the active speaker.

    Uses OpenCV Haar frontal face detection when ``cv2`` is installed, and falls
    back cleanly to a pure-numpy YCbCr skin-tone + temporal upper-frame motion
    saliency estimator (no OpenCV dependency required inside Docker).
    """
    side = min(src_w, src_h)
    default_cx = max(0, (src_w - side) // 2)
    default_cy = max(0, (src_h - side) // 2)
    if src_w <= src_h + 40:
        return f"{side}:{side}:{default_cx}:{default_cy}"

    dur = max(0.2, t_end - t_start)
    sw, sh = 320, _even(int(320 * src_h / max(1, src_w)))
    sample_fps = min(2.0, max(0.5, 4.0 / dur))
    cmd = [
        "ffmpeg", "-v", "error",
        "-ss", f"{t_start:.3f}", "-t", f"{min(dur, 6.0):.3f}",
        "-i", str(video_path),
        "-vf", f"fps={sample_fps:.3f},scale={sw}:{sh}",
        "-frames:v", "6",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0 or not res.stdout:
        return f"{side}:{side}:{default_cx}:{default_cy}"

    raw = np.frombuffer(res.stdout, dtype=np.uint8)
    n = len(raw) // (sw * sh * 3)
    if n == 0:
        return f"{side}:{side}:{default_cx}:{default_cy}"
    frames = raw[: n * sw * sh * 3].reshape(n, sh, sw, 3)

    # Compute temporal motion map (highlights the active speaking person in two-shots!)
    if n >= 2:
        motion = np.mean(np.abs(frames[1:].astype(np.float32) - frames[:-1].astype(np.float32)), axis=(0, 3))
    else:
        motion = np.ones((sh, sw), dtype=np.float32)

    center_x_norm: Optional[float] = None
    crop_scale = 1.0

    # Fast path 1: OpenCV face detection if available
    try:
        import cv2  # type: ignore

        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        candidates: List[Tuple[float, float, float]] = []  # (score, x_norm, face_w_norm)
        for f in frames[:4]:
            gray = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
            faces = cascade.detectMultiScale(gray, 1.12, 4, minSize=(16, 16))
            for (fx, fy, fw, fh) in faces:
                if fy > sh * 0.65:
                    continue
                roi_m = float(np.mean(motion[fy : fy + fh, fx : fx + fw])) + 0.5
                area = float(fw * fh)
                score = area * (0.6 + roi_m)
                candidates.append((score, (fx + fw * 0.5) / sw, fw / sw))
        if candidates:
            candidates.sort(reverse=True)
            best_score, best_x, best_fw = candidates[0]
            center_x_norm = best_x
            # Tighter zoom on wide two-shots (smaller face)
            if best_fw < 0.09:
                crop_scale = 0.85
    except Exception:
        pass

    # Path 2: Pure-numpy YCbCr skin-tone + upper-frame motion saliency
    if center_x_norm is None:
        upper_h = max(1, int(sh * 0.70))
        rgb = frames[:, :upper_h, :, :].astype(np.float32)
        r, g, b = rgb[:, :, :, 0], rgb[:, :, :, 1], rgb[:, :, :, 2]
        cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
        cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
        y_luma = 0.299 * r + 0.587 * g + 0.114 * b
        skin = ((y_luma > 45.0) & (cb >= 77.0) & (cb <= 127.0) & (cr >= 133.0) & (cr <= 173.0)).astype(np.float32)
        skin_map = np.mean(skin, axis=0)
        mot_upper = motion[:upper_h, :]
        mot_norm = mot_upper / (float(np.max(mot_upper)) + 1e-5)
        # Weight skin strongly + motion boost so speaking face stands out cleanly
        saliency = skin_map * (0.45 + 1.5 * mot_norm) + 0.08 * mot_norm
        col_profile = np.sum(saliency, axis=0)
        # Smooth horizontally with a 15% width box filter
        k = max(5, int(sw * 0.14))
        kernel = np.ones(k, dtype=np.float32) / k
        smooth = np.convolve(col_profile, kernel, mode="same")
        if float(np.max(smooth)) > 0.25:
            center_x_norm = float(np.argmax(smooth)) / sw

    if center_x_norm is None:
        return f"{side}:{side}:{default_cx}:{default_cy}"

    cw = _even(int(side * crop_scale))
    ch = cw
    cx_target = int(round(center_x_norm * src_w)) - cw // 2
    cx = max(0, min(src_w - cw, cx_target))
    cy = max(0, min(src_h - ch, int((src_h - ch) * 0.35)))
    return f"{cw}:{ch}:{cx}:{cy}"


def _build_framed_video_expr(
    in_label: str,
    out_label: str,
    *,
    src_w: int,
    src_h: int,
    target_w: int,
    target_h: int,
    is_vertical: bool,
    crop_expr: Optional[str] = None,
    win_top: int = 330,
) -> str:
    """Build FFmpeg filtergraph segment converting ``[in_label]`` into target canvas ``[out_label]``."""
    # Landscape -> Vertical 9:16: blurred stage backdrop + crisp square subject window
    if src_w > src_h and is_vertical:
        ce = crop_expr or f"{src_h}:{src_h}:{(src_w - src_h) // 2}:0"
        bg_crop_w = min(src_w, src_h)
        bg_crop_x = max(0, (src_w - bg_crop_w) // 2)
        return (
            f"[{in_label}]split=2[{out_label}_bg][{out_label}_fg];"
            f"[{out_label}_bg]crop={bg_crop_w}:{src_h}:{bg_crop_x}:0,"
            f"scale={target_w}:{target_h}:flags=bicubic,setsar=1,gblur=sigma=38[{out_label}_bgs];"
            f"[{out_label}_fg]crop={ce},scale={target_w}:{target_w}:flags=lanczos,setsar=1[{out_label}_fgs];"
            f"[{out_label}_bgs][{out_label}_fgs]overlay=0:{win_top},setsar=1[{out_label}]"
        )

    # Portrait -> Horizontal 16:9: blurred stage backdrop + crisp full-height centered source
    if src_h > src_w and not is_vertical:
        fg_w = _even(int(target_h * (src_w / max(1, src_h))))
        fg_x = max(0, (target_w - fg_w) // 2)
        return (
            f"[{in_label}]split=2[{out_label}_bg][{out_label}_fg];"
            f"[{out_label}_bg]scale={target_w}:{target_h}:force_original_aspect_ratio=increase:flags=bicubic,"
            f"crop={target_w}:{target_h},setsar=1,gblur=sigma=42,eq=brightness=-0.12[{out_label}_bgs];"
            f"[{out_label}_fg]scale={fg_w}:{target_h}:flags=lanczos,setsar=1[{out_label}_fgs];"
            f"[{out_label}_bgs][{out_label}_fgs]overlay={fg_x}:0,setsar=1[{out_label}]"
        )

    # Matching orientation: full-bleed native sharpness
    if src_w == target_w and src_h == target_h:
        return f"[{in_label}]setsar=1[{out_label}]"
    return (
        f"[{in_label}]scale={target_w}:{target_h}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={target_w}:{target_h},setsar=1[{out_label}]"
    )


def extract_thumbnail(video_path: Path, out_jpg: Path, *, at_sec: Optional[float] = None) -> Optional[Path]:
    """Extract a clean preview JPEG thumbnail for the UI card."""
    try:
        info = probe_video_stream(video_path)
        t = at_sec if at_sec is not None else min(max(1.5, info["duration"] * 0.25), max(0.2, info["duration"] - 0.5))
        scale_vf = "scale=360:-2" if info["height"] > info["width"] else "scale=640:-2"
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-ss", f"{t:.2f}", "-i", str(video_path),
                "-frames:v", "1", "-vf", scale_vf, "-q:v", "4",
                str(out_jpg),
            ],
            capture_output=True,
            check=True,
        )
        return out_jpg if out_jpg.exists() else None
    except Exception as exc:
        logger.warning("Thumbnail extraction failed for %s: %s", video_path, exc)
        return None


# -------------------- Narrative Clip Renderer --------------------


def render_narrative_clip(
    *,
    src_video: Path,
    src_info: Dict[str, Any],
    time_ranges: Sequence[Tuple[float, float]],
    clip_words: Sequence[AlignedWord],
    out_mp4: Path,
    out_srt: Path,
    work_dir: Path,
    options: GenerateClipsOptions,
    speaker_name: str,
    speaker_role: str,
    check_cancelled: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Render one standalone narrative clip in the requested format (original / 16:9 / 9:16)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    src_w, src_h, out_fps = src_info["width"], src_info["height"], src_info["fps"]
    target_w, target_h, is_vertical = resolve_target_canvas(src_w, src_h, options.format)
    win_top = int(round(target_h * 0.172)) if is_vertical else 0
    win_bottom = win_top + target_w if is_vertical else target_h

    # Subtitles (SRT + ASS)
    max_line_chars = 26 if is_vertical else 44
    sub_cues = chunk_words_standard(clip_words, max_line_chars=max_line_chars, max_lines=2, max_dur=5.2)
    write_srt(sub_cues, out_srt)
    ass_path = work_dir / f"{out_mp4.stem}.ass"
    std_font, _ = resolve_ass_font_names()
    write_ass_standard(
        sub_cues,
        ass_path,
        width=target_w,
        height=target_h,
        is_vertical=is_vertical,
        font_family=std_font,
    )

    total_dur = sum(max(0.05, b - a) for a, b in time_ranges)
    raw_wav = work_dir / f"{out_mp4.stem}_raw.wav"
    norm_wav = work_dir / f"{out_mp4.stem}_norm.wav"

    # 1. Extract & 2-pass loudnorm audio (-14 LUFS)
    if len(time_ranges) == 1:
        a, b = time_ranges[0]
        _run_ffmpeg(
            [
                "ffmpeg", "-y", "-v", "error",
                "-ss", f"{a:.3f}", "-i", str(src_video), "-t", f"{b - a:.3f}",
                "-vn", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(raw_wav),
            ],
            check_cancelled=check_cancelled,
        )
    else:
        a_inputs: List[str] = []
        a_parts: List[str] = []
        for idx, (a, b) in enumerate(time_ranges):
            dur = b - a
            a_inputs += ["-ss", f"{a:.3f}", "-i", str(src_video)]
            af = f"[{idx}:a]atrim=0:{dur:.3f},asetpts=PTS-STARTPTS,aresample=48000"
            if idx < len(time_ranges) - 1 and dur > 0.1:
                af += f",afade=t=out:st={dur - 0.04:.3f}:d=0.04"
            if idx > 0 and dur > 0.1:
                af += ",afade=t=in:st=0:d=0.04"
            af += f"[a{idx}]"
            a_parts.append(af)
        aconcat = "".join(f"[a{i}]" for i in range(len(time_ranges))) + f"concat=n={len(time_ranges)}:v=0:a=1[aout]"
        _run_ffmpeg(
            [
                "ffmpeg", "-y", "-v", "error", *a_inputs,
                "-filter_complex", ";".join(a_parts + [aconcat]),
                "-map", "[aout]", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(raw_wav),
            ],
            check_cancelled=check_cancelled,
        )

    stats = measure_loudnorm(raw_wav, check_cancelled=check_cancelled)
    fade_out_st = max(0.0, total_dur - 0.35)
    _run_ffmpeg(
        [
            "ffmpeg", "-y", "-v", "error", "-i", str(raw_wav),
            "-af", f"{build_loudnorm_filter(stats)},afade=t=in:st=0:d=0.06,afade=t=out:st={fade_out_st:.3f}:d=0.35",
            "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(norm_wav),
        ],
        check_cancelled=check_cancelled,
    )

    # 2. Expand time ranges into sub-shots if landscape -> vertical smart framing is active
    need_smart_crop = (src_w > src_h) and is_vertical
    sub_slices: List[Tuple[float, float, Optional[str]]] = []
    for a, b in time_ranges:
        if need_smart_crop:
            cuts = detect_scene_cuts(src_video, a, b)
            pts = [a] + cuts + [b]
            for p0, p1 in zip(pts[:-1], pts[1:]):
                if p1 - p0 < 0.08:
                    continue
                crop_expr = estimate_subject_square_crop(src_video, p0, p1, src_w, src_h)
                sub_slices.append((p0, p1, crop_expr))
        else:
            sub_slices.append((a, b, None))

    # 3. Render PNG overlays for this clip
    lt_png = render_lower_third(
        work_dir / f"{out_mp4.stem}_lt.png",
        target_w,
        target_h,
        speaker_name=speaker_name,
        speaker_role=speaker_role,
        is_vertical=is_vertical,
    )
    if is_vertical and src_w > src_h:
        frame_png = render_vertical_window_frame(
            work_dir / f"{out_mp4.stem}_frame.png",
            target_w,
            target_h,
            win_top=win_top,
            win_bottom=win_bottom,
            branding=options.branding,
            brand_name=options.brand_name,
        )
        scrim_png = None
        wm_png = None
    else:
        frame_png = None
        scrim_png = render_bottom_scrim(work_dir / f"{out_mp4.stem}_scrim.png", target_w, target_h)
        wm_png = (
            render_watermark(
                work_dir / f"{out_mp4.stem}_wm.png",
                target_w,
                target_h,
                brand_name=options.brand_name,
                is_vertical=is_vertical,
            )
            if options.branding
            else None
        )

    # 4. Build FFmpeg video filtergraph
    v_inputs: List[str] = []
    v_parts: List[str] = []
    for idx, (sa, sb, crop_expr) in enumerate(sub_slices):
        sdur = sb - sa
        v_inputs += ["-ss", f"{sa:.3f}", "-i", str(src_video)]
        v_parts.append(f"[{idx}:v]trim=0:{sdur:.3f},setpts=PTS-STARTPTS,fps={out_fps}[vr{idx}]")
        v_parts.append(
            _build_framed_video_expr(
                f"vr{idx}",
                f"vf{idx}",
                src_w=src_w,
                src_h=src_h,
                target_w=target_w,
                target_h=target_h,
                is_vertical=is_vertical,
                crop_expr=crop_expr,
                win_top=win_top,
            )
        )

    n_sub = len(sub_slices)
    if n_sub == 1:
        v_parts.append("[vf0]null[vbase]")
    else:
        v_parts.append("".join(f"[vf{i}]" for i in range(n_sub)) + f"concat=n={n_sub}:v=1:a=0[vbase]")

    cur_label = "vbase"
    next_idx = n_sub

    def _add_overlay(png_path: Path, fade_lt: bool = False) -> None:
        nonlocal cur_label, next_idx
        v_inputs.extend(["-loop", "1", "-i", str(png_path)])
        ov_in = f"{next_idx}:v"
        out_lbl = f"vov{next_idx}"
        if fade_lt:
            lt_end = min(5.4, max(2.0, total_dur - 1.2))
            v_parts.append(
                f"[{ov_in}]format=rgba,fade=t=in:st=0.7:d=0.4:alpha=1,fade=t=out:st={lt_end:.2f}:d=0.5:alpha=1[lt{next_idx}]"
            )
            v_parts.append(f"[{cur_label}][lt{next_idx}]overlay=0:0:shortest=1[{out_lbl}]")
        else:
            v_parts.append(f"[{cur_label}][{ov_in}]overlay=0:0:shortest=1[{out_lbl}]")
        cur_label = out_lbl
        next_idx += 1

    if frame_png:
        _add_overlay(frame_png)
    if scrim_png:
        _add_overlay(scrim_png)
    if wm_png:
        _add_overlay(wm_png)
    if speaker_name.strip():
        _add_overlay(lt_png, fade_lt=True)

    aud_idx = next_idx
    v_inputs.extend(["-i", str(norm_wav)])

    v_fade_out = max(0.0, total_dur - 0.50)
    v_parts.append(
        f"[{cur_label}]{_ass_filter_expr(ass_path)},"
        f"fade=t=in:st=0:d=0.35,fade=t=out:st={v_fade_out:.3f}:d=0.50,format=yuv420p[vout]"
    )

    _run_ffmpeg(
        [
            "ffmpeg", "-y", "-v", "error", *v_inputs,
            "-filter_complex", ";".join(v_parts),
            "-map", "[vout]", "-map", f"{aud_idx}:a",
            "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p", "-r", str(out_fps),
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart", "-shortest", str(out_mp4),
        ],
        check_cancelled=check_cancelled,
    )

    thumb = extract_thumbnail(out_mp4, out_mp4.with_suffix(".jpg"))
    return {
        "width": target_w,
        "height": target_h,
        "isVertical": is_vertical,
        "duration": round(total_dur, 2),
        "size": out_mp4.stat().st_size,
        "thumbnail": thumb.name if thumb else None,
    }


# -------------------- Narrative Hook Trailer Renderer --------------------


def render_hook_video(
    *,
    src_video: Path,
    src_info: Dict[str, Any],
    timeline_items: Sequence[Dict[str, Any]],
    out_mp4: Path,
    out_srt: Path,
    work_dir: Path,
    options: GenerateClipsOptions,
    speaker_subtitle: str,
    check_cancelled: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Render an adaptive hook trailer matching the chosen format (original / 16:9 / 9:16).

    ``timeline_items`` is a list of ``{"type": "card", ...}`` and ``{"type": "beat", ...}``
    dicts with resolved ``start``/``end`` timestamps and aligned ``words``.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    src_w, src_h, out_fps = src_info["width"], src_info["height"], src_info["fps"]
    target_w, target_h, is_vertical = resolve_target_canvas(src_w, src_h, options.format)
    win_top = int(round(target_h * 0.172)) if is_vertical else 0
    win_bottom = win_top + target_w if is_vertical else target_h
    need_smart_crop = (src_w > src_h) and is_vertical

    # 1. Build kinetic captions across the full hook timeline
    kinetic_chunks: List[Dict[str, Any]] = []
    max_line_chars = 23 if is_vertical else 38
    max_words = 4 if is_vertical else 5
    cur_t = 0.0
    beat_enables: List[str] = []

    for item in timeline_items:
        if item["type"] == "card":
            cur_t += float(item["dur"])
            continue
        dur = float(item["end"]) - float(item["start"])
        beat_enables.append(f"between(t,{cur_t:.3f},{cur_t + dur:.3f})")
        shifted = [
            AlignedWord(
                text=w.text,
                start=round(max(cur_t, w.start - float(item["start"]) + cur_t), 3),
                end=round(min(cur_t + dur, max(cur_t + 0.05, w.end - float(item["start"]) + cur_t)), 3),
            )
            for w in item.get("words") or []
        ]
        kinetic_chunks.extend(
            chunk_words_kinetic(shifted, max_line_chars=max_line_chars, max_words=max_words)
        )
        cur_t += dur

    total_dur = cur_t
    write_srt(kinetic_chunks, out_srt)
    ass_path = work_dir / f"{out_mp4.stem}.ass"
    _, kinetic_font = resolve_ass_font_names()
    write_ass_kinetic(
        kinetic_chunks,
        ass_path,
        width=target_w,
        height=target_h,
        is_vertical=is_vertical,
        font_family=kinetic_font,
    )

    # 2. Extract speech-only audio across beats -> unified 2-pass loudnorm (-14 LUFS)
    beat_wavs: List[Tuple[str, Path, float]] = []
    for item in timeline_items:
        if item["type"] != "beat":
            continue
        bid = item["id"]
        dur = float(item["end"]) - float(item["start"])
        bw = work_dir / f"hook_{bid}_raw.wav"
        _run_ffmpeg(
            [
                "ffmpeg", "-y", "-v", "error",
                "-ss", f"{float(item['start']):.3f}", "-i", str(src_video), "-t", f"{dur:.3f}",
                "-vn", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(bw),
            ],
            check_cancelled=check_cancelled,
        )
        beat_wavs.append((bid, bw, dur))

    speech_list = work_dir / "hook_speech_list.txt"
    speech_list.write_text("\n".join(f"file '{p}'" for _, p, _ in beat_wavs) + "\n", encoding="utf-8")
    speech_all = work_dir / "hook_speech_all.wav"
    _run_ffmpeg(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "concat", "-safe", "0", "-i", str(speech_list),
            "-c:a", "pcm_s16le", str(speech_all),
        ],
        check_cancelled=check_cancelled,
    )
    stats = measure_loudnorm(speech_all, check_cancelled=check_cancelled)
    ln_filt = build_loudnorm_filter(stats)

    norm_beats: Dict[str, Path] = {}
    for bid, bw, dur in beat_wavs:
        nw = work_dir / f"hook_{bid}_norm.wav"
        fo_st = max(0.0, dur - 0.03)
        _run_ffmpeg(
            [
                "ffmpeg", "-y", "-v", "error", "-i", str(bw),
                "-af", f"{ln_filt},afade=t=in:st=0:d=0.025,afade=t=out:st={fo_st:.3f}:d=0.03",
                "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(nw),
            ],
            check_cancelled=check_cancelled,
        )
        norm_beats[bid] = nw

    # 3. Pre-render shared base overlay for beats (vertical window frame OR horizontal scrim + watermark)
    if is_vertical and src_w > src_h:
        base_frame_png = render_vertical_window_frame(
            work_dir / "hook_frame.png",
            target_w,
            target_h,
            win_top=win_top,
            win_bottom=win_bottom,
            branding=options.branding,
            brand_name=options.brand_name,
        )
        horiz_scrim_png = None
        horiz_wm_png = None
    else:
        base_frame_png = None
        horiz_scrim_png = render_bottom_scrim(work_dir / "hook_scrim.png", target_w, target_h)
        horiz_wm_png = (
            render_watermark(
                work_dir / "hook_wm.png",
                target_w,
                target_h,
                brand_name=options.brand_name,
                is_vertical=is_vertical,
            )
            if options.branding
            else None
        )

    # 4. Render each timeline segment to lossless-grade intermediate MP4
    seg_files: List[Path] = []
    for item in timeline_items:
        seg_id = item["id"]
        seg_mp4 = work_dir / f"hook_seg_{seg_id}.mp4"

        if item["type"] == "card":
            dur = float(item["dur"])
            bg_t = float(item.get("bg_t") or 1.0)
            bg_png = work_dir / f"hook_bg_{seg_id}.png"
            _run_ffmpeg(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-ss", f"{bg_t:.3f}", "-i", str(src_video), "-frames:v", "1",
                    "-vf",
                    f"scale={target_w}:{target_h}:force_original_aspect_ratio=increase:flags=bicubic,"
                    f"crop={target_w}:{target_h},setsar=1,gblur=sigma=42",
                    str(bg_png),
                ],
                check_cancelled=check_cancelled,
            )
            card_png = work_dir / f"hook_card_{seg_id}.png"
            kind = item["card_kind"]
            if kind == "intro":
                render_intro_card(
                    card_png, target_w, target_h,
                    badge=item.get("badge", ""),
                    lines=item.get("lines") or [],
                    subtitle=item.get("subtitle", ""),
                    context_line=item.get("context_line", ""),
                    is_vertical=is_vertical,
                )
            elif kind == "intertitle":
                render_intertitle_card(
                    card_png, target_w, target_h,
                    title=item.get("title", ""),
                    subtitle=item.get("subtitle", ""),
                    is_vertical=is_vertical,
                )
            else:
                render_outro_card(
                    card_png, target_w, target_h,
                    kicker=item.get("kicker", ""),
                    title=item.get("title", ""),
                    subtitle=item.get("subtitle", ""),
                    branding=options.branding,
                    brand_name=options.brand_name,
                    is_vertical=is_vertical,
                )

            fi = float(item.get("fade_in", 0.2))
            fo = float(item.get("fade_out", 0.2))
            _run_ffmpeg(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-loop", "1", "-t", f"{dur:.3f}", "-i", str(bg_png),
                    "-loop", "1", "-t", f"{dur:.3f}", "-i", str(card_png),
                    "-f", "lavfi", "-t", f"{dur:.3f}", "-i", "anullsrc=r=48000:cl=stereo",
                    "-filter_complex",
                    f"[0:v][1:v]overlay=0:0:shortest=1,setsar=1,fps={out_fps},"
                    f"fade=t=in:st=0:d={fi:.3f},fade=t=out:st={max(0.0, dur - fo):.3f}:d={fo:.3f},"
                    f"format=yuv420p[vout]",
                    "-map", "[vout]", "-map", "2:a",
                    "-c:v", "libx264", "-crf", "14", "-preset", "fast", "-pix_fmt", "yuv420p", "-r", str(out_fps),
                    "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2",
                    "-t", f"{dur:.3f}", str(seg_mp4),
                ],
                check_cancelled=check_cancelled,
            )
        else:
            sa, sb = float(item["start"]), float(item["end"])
            dur = sb - sa
            nw = norm_beats[seg_id]
            chapter_png = render_chapter_badge(
                work_dir / f"hook_ch_{seg_id}.png",
                target_w,
                target_h,
                chapter_tag=item.get("chapter_tag", ""),
                subtitle=speaker_subtitle,
                is_vertical=is_vertical,
            )

            sub_slices: List[Tuple[float, float, Optional[str]]] = []
            if need_smart_crop:
                cuts = detect_scene_cuts(src_video, sa, sb)
                pts = [sa] + cuts + [sb]
                for p0, p1 in zip(pts[:-1], pts[1:]):
                    if p1 - p0 < 0.08:
                        continue
                    ce = estimate_subject_square_crop(src_video, p0, p1, src_w, src_h)
                    sub_slices.append((p0, p1, ce))
            else:
                sub_slices.append((sa, sb, None))

            b_inputs: List[str] = []
            b_parts: List[str] = []
            for si, (p0, p1, ce) in enumerate(sub_slices):
                sdur = p1 - p0
                b_inputs += ["-ss", f"{p0:.3f}", "-i", str(src_video)]
                b_parts.append(f"[{si}:v]trim=0:{sdur:.3f},setpts=PTS-STARTPTS,fps={out_fps}[br{si}]")
                b_parts.append(
                    _build_framed_video_expr(
                        f"br{si}", f"bf{si}",
                        src_w=src_w, src_h=src_h,
                        target_w=target_w, target_h=target_h,
                        is_vertical=is_vertical,
                        crop_expr=ce,
                        win_top=win_top,
                    )
                )

            n_sub = len(sub_slices)
            if n_sub == 1:
                b_parts.append("[bf0]null[bcomp]")
            else:
                b_parts.append("".join(f"[bf{i}]" for i in range(n_sub)) + f"concat=n={n_sub}:v=1:a=0[bcomp]")

            cur_lbl = "bcomp"
            idx_next = n_sub

            for ov_png in [base_frame_png, horiz_scrim_png, horiz_wm_png, chapter_png]:
                if ov_png is None:
                    continue
                b_inputs += ["-loop", "1", "-i", str(ov_png)]
                nxt = f"bov{idx_next}"
                b_parts.append(f"[{cur_lbl}][{idx_next}:v]overlay=0:0:shortest=1[{nxt}]")
                cur_lbl = nxt
                idx_next += 1

            aud_i = idx_next
            b_inputs += ["-i", str(nw)]
            b_parts.append(f"[{cur_lbl}]setsar=1,format=yuv420p[vout]")

            _run_ffmpeg(
                [
                    "ffmpeg", "-y", "-v", "error", *b_inputs,
                    "-filter_complex", ";".join(b_parts),
                    "-map", "[vout]", "-map", f"{aud_i}:a",
                    "-c:v", "libx264", "-crf", "14", "-preset", "fast", "-pix_fmt", "yuv420p", "-r", str(out_fps),
                    "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2",
                    "-t", f"{dur:.3f}", str(seg_mp4),
                ],
                check_cancelled=check_cancelled,
            )

        seg_files.append(seg_mp4)

    # 5. Final concat + animated progress bar + kinetic ASS burn-in
    c_inputs: List[str] = []
    for sf in seg_files:
        c_inputs += ["-i", str(sf)]
    n_s = len(seg_files)
    cat_in = "".join(f"[{i}:v][{i}:a]" for i in range(n_s))
    bar_h = 6 if is_vertical else 5
    bar_y = (win_bottom - 2) if (is_vertical and src_w > src_h) else (target_h - bar_h)
    enable_expr = "+".join(beat_enables) if beat_enables else "1"

    fc = (
        f"{cat_in}concat=n={n_s}:v=1:a=1[vcat][acat];"
        f"color=c=0xDC2E34:s={target_w}x{bar_h}:r={out_fps}:d={total_dur + 1.0:.3f}[bar];"
        f"[vcat][bar]overlay=x='-{target_w}+{target_w}*t/{max(0.1, total_dur):.3f}':y={bar_y}:"
        f"enable='{enable_expr}':shortest=1[vbar];"
        f"[vbar]{_ass_filter_expr(ass_path)},format=yuv420p[vout]"
    )

    _run_ffmpeg(
        [
            "ffmpeg", "-y", "-v", "error", *c_inputs,
            "-filter_complex", fc,
            "-map", "[vout]", "-map", "[acat]",
            "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p", "-r", str(out_fps),
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart", str(out_mp4),
        ],
        check_cancelled=check_cancelled,
    )

    # Grab thumbnail from first spoken beat (skip intro card!)
    thumb_t = min(max(3.5, total_dur * 0.25), max(0.5, total_dur - 1.0))
    thumb = extract_thumbnail(out_mp4, out_mp4.with_suffix(".jpg"), at_sec=thumb_t)
    return {
        "width": target_w,
        "height": target_h,
        "isVertical": is_vertical,
        "duration": round(total_dur, 2),
        "size": out_mp4.stat().st_size,
        "thumbnail": thumb.name if thumb else None,
    }
