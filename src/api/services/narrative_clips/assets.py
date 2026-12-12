"""Adaptive Pillow RGBA graphic assets for both horizontal (16:9) and vertical (9:16) clips."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

_ASSETS_ROOT = Path(__file__).resolve().parents[2] / "assets" / "clips"
BUNDLED_FONTS_DIR = _ASSETS_ROOT / "fonts"
BUNDLED_LOGO_PATH = _ASSETS_ROOT / "borsch_logo.png"

ACCENT_RED = (220, 46, 52, 255)
ACCENT_GOLD = (255, 209, 102, 255)
WHITE = (255, 255, 255, 255)
MUTED = (210, 222, 242, 255)
DIM_MUTED = (168, 188, 220, 255)


def resolve_font_path(weight: str = "Bold") -> str:
    """Resolve bundled Lato TTF font with system Lato / DejaVu Sans fallback."""
    candidates = [
        BUNDLED_FONTS_DIR / f"Lato-{weight}.ttf",
        BUNDLED_FONTS_DIR / "Lato-Bold.ttf",
        Path(f"/usr/share/fonts/truetype/lato/Lato-{weight}.ttf"),
        Path("/usr/share/fonts/truetype/lato/Lato-Bold.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    raise FileNotFoundError("No TrueType font found for clip overlay rendering")


def resolve_fonts_dir() -> Optional[str]:
    """Return directory containing bundled Lato fonts for FFmpeg libass ``fontsdir``."""
    if BUNDLED_FONTS_DIR.exists() and any(BUNDLED_FONTS_DIR.glob("*.ttf")):
        return str(BUNDLED_FONTS_DIR)
    sys_lato = Path("/usr/share/fonts/truetype/lato")
    if sys_lato.exists():
        return str(sys_lato)
    return None


def resolve_ass_font_names() -> Tuple[str, str]:
    """Return (standard_font_name, kinetic_font_name) matching available fonts."""
    if (BUNDLED_FONTS_DIR / "Lato-Bold.ttf").exists() or Path("/usr/share/fonts/truetype/lato/Lato-Bold.ttf").exists():
        return "Lato", "Lato Black"
    return "DejaVu Sans", "DejaVu Sans"


def _load_logo(size: int) -> Optional[Image.Image]:
    if not BUNDLED_LOGO_PATH.exists():
        return None
    try:
        im = Image.open(BUNDLED_LOGO_PATH).convert("RGBA")
        return im.resize((size, size), Image.Resampling.LANCZOS)
    except Exception as exc:
        logger.warning("Failed to load bundled logo %s: %s", BUNDLED_LOGO_PATH, exc)
        return None


def _fit_font(
    draw: ImageDraw.ImageDraw,
    text: str,
    weight: str,
    max_size: int,
    max_width: int,
    min_size: int = 16,
) -> ImageFont.FreeTypeFont:
    font_path = resolve_font_path(weight)
    size = max_size
    while size > min_size:
        font = ImageFont.truetype(font_path, size)
        bbox = draw.textbbox((0, 0), text, font=font)
        if (bbox[2] - bbox[0]) <= max_width:
            return font
        size -= 2
    return ImageFont.truetype(font_path, min_size)


def _draw_centered(
    draw: ImageDraw.ImageDraw,
    cy: int,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: Tuple[int, int, int, int],
    width: int,
    shadow: bool = True,
) -> None:
    cx = width // 2
    if shadow:
        draw.text((cx, cy + 3), text, font=font, fill=(0, 0, 0, 150), anchor="mm")
    draw.text((cx, cy), text, font=font, fill=fill, anchor="mm")


def _clean_display_url(url: str) -> str:
    s = (url or "").strip()
    s = s.replace("https://", "").replace("http://", "").rstrip("/")
    if len(s) > 34:
        # Keep host + short path readable on CTA button
        host = s.split("/", 1)[0]
        return host
    return s or "ai-borsch.ru"


# -------------------- Common / Clip Overlays --------------------


def render_bottom_scrim(out_path: Path, width: int, height: int) -> Path:
    """Smooth dark bottom gradient for legible subtitles on full-bleed landscape video."""
    im = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    y0 = int(height * 0.76)
    span = max(1, height - y0)
    for y in range(y0, height):
        t = (y - y0) / span
        a = int(175 * (t ** 1.55))
        d.line([(0, y), (width, y)], fill=(6, 10, 24, a))
    im.save(out_path)
    return out_path


def render_watermark(
    out_path: Path,
    width: int,
    height: int,
    *,
    brand_name: str,
    is_vertical: bool,
) -> Path:
    """Subtle brand badge (top-right on horizontal, bottom-center safe area on vertical)."""
    im = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    scale = (width / 1080.0) if is_vertical else (height / 1080.0)
    f_size = max(16, int(round(24 * scale)))
    font = _fit_font(d, brand_name, "Bold", f_size, int(width * 0.35), min_size=14)
    bbox = d.textbbox((0, 0), brand_name, font=font)
    tw = bbox[2] - bbox[0]

    logo_sz = max(22, int(round((30 if is_vertical else 36) * scale)))
    logo = _load_logo(logo_sz)
    pad_l = int(round(12 * scale))
    pad_r = int(round(18 * scale))
    gap = int(round(10 * scale)) if logo else 0
    pill_h = max(logo_sz + int(round(16 * scale)), int(round(48 * scale)))
    pill_w = pad_l + (logo_sz if logo else 0) + gap + tw + pad_r

    if is_vertical:
        px1 = (width - pill_w) // 2
        py1 = int(round(height * 0.88))  # y=1690 on 1920, above Shorts bottom bar
    else:
        px1 = width - int(round(42 * scale)) - pill_w
        py1 = int(round(32 * scale))

    d.rounded_rectangle(
        (px1, py1, px1 + pill_w, py1 + pill_h),
        radius=pill_h // 2,
        fill=(8, 13, 28, 172),
        outline=(255, 255, 255, 42),
        width=1,
    )
    tx = px1 + pad_l
    if logo:
        im.alpha_composite(logo, (tx, py1 + (pill_h - logo_sz) // 2))
        tx += logo_sz + gap
    d.text((tx, py1 + pill_h // 2), brand_name, font=font, fill=(255, 255, 255, 228), anchor="lm")
    im.save(out_path)
    return out_path


def render_lower_third(
    out_path: Path,
    width: int,
    height: int,
    *,
    speaker_name: str,
    speaker_role: str,
    is_vertical: bool,
) -> Path:
    """Editorial glass lower-third card safely positioned above subtitles."""
    im = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    if not speaker_name.strip():
        im.save(out_path)
        return out_path

    d = ImageDraw.Draw(im)
    scale = (width / 1080.0) if is_vertical else (height / 1080.0)
    max_card_w = int(width * (0.86 if is_vertical else 0.36))
    inner_max_w = max_card_w - int(round(60 * scale))

    f1 = _fit_font(d, speaker_name, "Black", int(round((32 if is_vertical else 34) * scale)), inner_max_w, min_size=18)
    b1 = d.textbbox((0, 0), speaker_name, font=f1)
    w1 = b1[2] - b1[0]

    role_clean = speaker_role.strip()
    if role_clean:
        f2 = _fit_font(d, role_clean, "Medium", int(round((20 if is_vertical else 21) * scale)), inner_max_w, min_size=14)
        b2 = d.textbbox((0, 0), role_clean, font=f2)
        w2 = b2[2] - b2[0]
    else:
        f2 = None
        w2 = 0

    card_w = min(max_card_w, max(w1, w2) + int(round(68 * scale)))
    card_h = int(round((98 if role_clean else 68) * scale))

    if is_vertical:
        lx1 = (width - card_w) // 2
        ly1 = int(round(height * 0.655))  # cleanly inside lower subject window, above caption band
    else:
        lx1 = int(round(56 * scale))
        ly1 = int(round(height * 0.695))  # safely left and above 2-line subs

    d.rounded_rectangle(
        (lx1, ly1, lx1 + card_w, ly1 + card_h),
        radius=int(round(14 * scale)),
        fill=(8, 14, 32, 218),
        outline=(255, 255, 255, 46),
        width=1,
    )
    bar_x1 = lx1 + int(round(16 * scale))
    bar_w = max(5, int(round(7 * scale)))
    pad_y = int(round(15 * scale))
    d.rounded_rectangle(
        (bar_x1, ly1 + pad_y, bar_x1 + bar_w, ly1 + card_h - pad_y),
        radius=3,
        fill=ACCENT_RED,
    )
    tx = bar_x1 + bar_w + int(round(16 * scale))
    if role_clean and f2 is not None:
        d.text((tx, ly1 + int(round(card_h * 0.34))), speaker_name, font=f1, fill=WHITE, anchor="lm")
        d.text((tx, ly1 + int(round(card_h * 0.71))), role_clean, font=f2, fill=MUTED, anchor="lm")
    else:
        d.text((tx, ly1 + card_h // 2), speaker_name, font=f1, fill=WHITE, anchor="lm")

    im.save(out_path)
    return out_path


def render_vertical_window_frame(
    out_path: Path,
    width: int,
    height: int,
    *,
    win_top: int,
    win_bottom: int,
    branding: bool,
    brand_name: str,
) -> Path:
    """Feathered dark top/bottom vignette framing the central subject window on vertical 9:16."""
    im = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    feather = max(36, int(round(height * 0.032)))

    for y in range(0, min(height, win_top + feather)):
        a = 138 if y < win_top else int(138 * ((1.0 - (y - win_top) / feather) ** 1.6))
        d.line([(0, y), (width, y)], fill=(6, 10, 26, a))
    for y in range(max(0, win_bottom - feather), height):
        a = 158 if y >= win_bottom else int(158 * (((y - (win_bottom - feather)) / feather) ** 1.6))
        d.line([(0, y), (width, y)], fill=(6, 10, 26, a))

    d.line([(0, win_top), (width, win_top)], fill=(255, 255, 255, 48), width=2)
    d.line([(0, win_bottom), (width, win_bottom)], fill=(255, 255, 255, 48), width=2)

    if branding and brand_name:
        wm_tmp = out_path.parent / f"_wm_tmp_{out_path.stem}.png"
        render_watermark(wm_tmp, width, height, brand_name=brand_name, is_vertical=True)
        im.alpha_composite(Image.open(wm_tmp))
        wm_tmp.unlink(missing_ok=True)

    im.save(out_path)
    return out_path


# -------------------- Hook Overlays (Adaptive 9:16 & 16:9) --------------------


def render_chapter_badge(
    out_path: Path,
    width: int,
    height: int,
    *,
    chapter_tag: str,
    subtitle: str,
    is_vertical: bool,
) -> Path:
    """Chapter header badge for hook beats (top-center on 9:16, top-left on 16:9)."""
    im = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    tag = chapter_tag.strip().upper()
    if not tag:
        im.save(out_path)
        return out_path

    d = ImageDraw.Draw(im)
    scale = (width / 1080.0) if is_vertical else (height / 1080.0)
    max_tag_w = int(width * (0.76 if is_vertical else 0.42))
    f_tag = _fit_font(d, tag, "Black", int(round((30 if is_vertical else 26) * scale)), max_tag_w, min_size=16)
    tb = d.textbbox((0, 0), tag, font=f_tag)
    tw = tb[2] - tb[0]

    dot_r = max(5, int(round(7 * scale)))
    ph = int(round((58 if is_vertical else 50) * scale))
    pw = tw + int(round(72 * scale))

    if is_vertical:
        px1 = (width - pw) // 2
        py1 = int(round(height * 0.093))  # y=178 on 1920
    else:
        px1 = int(round(48 * scale))
        py1 = int(round(32 * scale))

    d.rounded_rectangle(
        (px1, py1, px1 + pw, py1 + ph),
        radius=ph // 2,
        fill=(14, 22, 48, 226),
        outline=(255, 209, 102, 175),
        width=2,
    )
    dot_cx = px1 + int(round(28 * scale))
    dot_cy = py1 + ph // 2
    d.ellipse((dot_cx - dot_r, dot_cy - dot_r, dot_cx + dot_r, dot_cy + dot_r), fill=ACCENT_RED)
    d.text((dot_cx + dot_r + int(round(14 * scale)), dot_cy), tag, font=f_tag, fill=ACCENT_GOLD, anchor="lm")

    if is_vertical and subtitle.strip():
        f_sub = _fit_font(d, subtitle.strip(), "Medium", int(round(26 * scale)), int(width * 0.84), min_size=16)
        _draw_centered(d, py1 + ph + int(round(32 * scale)), subtitle.strip(), f_sub, MUTED, width, shadow=True)

    im.save(out_path)
    return out_path


def render_intro_card(
    out_path: Path,
    width: int,
    height: int,
    *,
    badge: str,
    lines: Sequence[str],
    subtitle: str,
    context_line: str,
    is_vertical: bool,
) -> Path:
    """Opening hook title card (adapts cleanly to vertical 9:16 or horizontal 16:9)."""
    im = Image.new("RGBA", (width, height), (6, 11, 28, 198))
    d = ImageDraw.Draw(im)
    scale = (width / 1080.0) if is_vertical else (height / 1080.0)
    max_text_w = int(width * (0.86 if is_vertical else 0.78))

    clean_lines = [ln.strip().upper() for ln in lines if ln.strip()][:3] or ["ГЛАВНАЯ ИСТОРИЯ"]

    # Vertical positions adapt cleanly to aspect ratio
    if is_vertical:
        y_badge = int(height * 0.338)
        y_line0 = int(height * 0.412)
        line_step = int(round(98 * scale))
        h1_max = int(round(74 * scale))
    else:
        y_badge = int(height * 0.25)
        y_line0 = int(height * 0.40) if len(clean_lines) == 3 else int(height * 0.43)
        line_step = int(round(96 * scale))
        h1_max = int(round(80 * scale))

    # Top crimson badge
    if badge.strip():
        b_txt = badge.strip().upper()
        f_tag = _fit_font(d, b_txt, "Black", int(round(32 * scale)), int(width * 0.7), min_size=18)
        bb = d.textbbox((0, 0), b_txt, font=f_tag)
        bw = (bb[2] - bb[0]) + int(round(72 * scale))
        bh = int(round(64 * scale))
        d.rounded_rectangle(
            ((width - bw) // 2, y_badge - bh // 2, (width + bw) // 2, y_badge + bh // 2),
            radius=bh // 2,
            fill=(220, 46, 52, 238),
        )
        _draw_centered(d, y_badge, b_txt, f_tag, WHITE, width, shadow=False)

    # Stacked bold headline (middle line highlighted in warm gold for punch!)
    for i, ln in enumerate(clean_lines):
        col = ACCENT_GOLD if (len(clean_lines) >= 2 and i == 1) else WHITE
        f_h1 = _fit_font(d, ln, "Black", h1_max, max_text_w, min_size=34)
        _draw_centered(d, y_line0 + i * line_step, ln, f_h1, col, width, shadow=True)

    y_after = y_line0 + (len(clean_lines) - 1) * line_step + int(round(74 * scale))
    bar_w = int(round(200 * scale))
    bar_h = max(6, int(round(9 * scale)))
    d.rounded_rectangle(
        ((width - bar_w) // 2, y_after, (width + bar_w) // 2, y_after + bar_h),
        radius=bar_h // 2,
        fill=ACCENT_RED,
    )

    if subtitle.strip():
        f_sub = _fit_font(d, subtitle.strip(), "Semibold", int(round(32 * scale)), max_text_w, min_size=18)
        _draw_centered(d, y_after + int(round(62 * scale)), subtitle.strip(), f_sub, MUTED, width, shadow=True)
    if context_line.strip():
        f_ctx = _fit_font(d, context_line.strip(), "Medium", int(round(26 * scale)), max_text_w, min_size=16)
        _draw_centered(d, y_after + int(round(112 * scale)), context_line.strip(), f_ctx, DIM_MUTED, width, shadow=True)

    im.save(out_path)
    return out_path


def render_intertitle_card(
    out_path: Path,
    width: int,
    height: int,
    *,
    title: str,
    subtitle: str,
    is_vertical: bool,
) -> Path:
    """Short punchy intertitle card (e.g. 'СЕГОДНЯ') for vertical or horizontal hook."""
    im = Image.new("RGBA", (width, height), (6, 11, 28, 212))
    d = ImageDraw.Draw(im)
    scale = (width / 1080.0) if is_vertical else (height / 1080.0)
    cy = int(height * 0.46)

    f_big = _fit_font(d, title.strip().upper(), "Black", int(round(114 * scale)), int(width * 0.84), min_size=44)
    _draw_centered(d, cy, title.strip().upper(), f_big, WHITE, width, shadow=True)

    bar_w = int(round(220 * scale))
    bar_y = cy + int(round(88 * scale))
    d.rounded_rectangle(((width - bar_w) // 2, bar_y, (width + bar_w) // 2, bar_y + 10), radius=5, fill=ACCENT_RED)

    if subtitle.strip():
        f_sub = _fit_font(d, subtitle.strip().upper(), "Bold", int(round(34 * scale)), int(width * 0.8), min_size=18)
        _draw_centered(d, bar_y + int(round(60 * scale)), subtitle.strip().upper(), f_sub, ACCENT_GOLD, width, shadow=True)

    im.save(out_path)
    return out_path


def render_outro_card(
    out_path: Path,
    width: int,
    height: int,
    *,
    kicker: str,
    title: str,
    subtitle: str,
    branding: bool,
    brand_name: str,
    is_vertical: bool,
) -> Path:
    """Closing endcard with branding (no embedded URL/link)."""
    im = Image.new("RGBA", (width, height), (6, 11, 28, 216))
    d = ImageDraw.Draw(im)
    scale = (width / 1080.0) if is_vertical else (height / 1080.0)
    max_text_w = int(width * (0.86 if is_vertical else 0.78))

    if is_vertical:
        y_kicker = int(height * 0.28)
        y_title = int(height * 0.345)
        y_sub = int(height * 0.42)
        y_div = int(height * 0.48)
        y_logo = int(height * 0.515)
    else:
        y_kicker = int(height * 0.18)
        y_title = int(height * 0.28)
        y_sub = int(height * 0.37)
        y_div = int(height * 0.45)
        y_logo = int(height * 0.50)

    if kicker.strip():
        f_k = _fit_font(d, kicker.strip().upper(), "Bold", int(round(32 * scale)), max_text_w, min_size=18)
        _draw_centered(d, y_kicker, kicker.strip().upper(), f_k, ACCENT_GOLD, width, shadow=True)

    if title.strip():
        f_t = _fit_font(d, title.strip(), "Black", int(round((72 if is_vertical else 76) * scale)), max_text_w, min_size=34)
        _draw_centered(d, y_title, title.strip(), f_t, WHITE, width, shadow=True)

    if subtitle.strip():
        f_s = _fit_font(d, subtitle.strip(), "Medium", int(round(30 * scale)), max_text_w, min_size=18)
        _draw_centered(d, y_sub, subtitle.strip(), f_s, MUTED, width, shadow=True)

    if branding:
        bar_w = int(round(200 * scale))
        d.rounded_rectangle(((width - bar_w) // 2, y_div, (width + bar_w) // 2, y_div + 7), radius=3, fill=(255, 255, 255, 65))

        logo_sz = int(round((148 if is_vertical else 128) * scale))
        logo = _load_logo(logo_sz)
        if logo:
            im.alpha_composite(logo, ((width - logo_sz) // 2, y_logo))
            y_brand = y_logo + logo_sz + int(round(48 * scale))
        else:
            y_brand = y_logo + int(round(44 * scale))

        if brand_name.strip():
            f_b = _fit_font(d, brand_name.strip(), "Black", int(round((56 if is_vertical else 50) * scale)), max_text_w, min_size=26)
            _draw_centered(d, y_brand, brand_name.strip(), f_b, WHITE, width, shadow=True)

        # Non-link CTA line (explicitly no URL embedded in the video)
        f_cta = _fit_font(
            d,
            "СМОТРИТЕ ПОЛНЫЙ ВЫПУСК",
            "Bold",
            int(round((26 if is_vertical else 24) * scale)),
            int(width * 0.74),
            min_size=16,
        )
        _draw_centered(
            d,
            y_brand + int(round((78 if is_vertical else 66) * scale)),
            "СМОТРИТЕ ПОЛНЫЙ ВЫПУСК",
            f_cta,
            ACCENT_GOLD,
            width,
            shadow=True,
        )

    im.save(out_path)
    return out_path
