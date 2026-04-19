"""
Passport Photo Studio — Full Photo Editor
==========================================
Upgraded from the original passport-sheet generator.
New capabilities added (without rewriting existing logic):
  • Brightness / Contrast / Saturation sliders  (Pillow ImageEnhance)
  • Manual crop via edge-trim sliders            (Pillow crop)
  • Auto face-detection crop                     (OpenCV Haar)
  • Border / Frame tool                          (Pillow ImageOps.expand)
  • Background removal                           (rembg / Cutout.Pro)
  • Passport A4 sheet generator                  (original, unchanged)
  • JPG + PDF download                           (original, unchanged)
"""

import streamlit as st
import numpy as np
import cv2
import io
import os
import base64
import requests
import math
import tempfile

from PIL import Image, ImageDraw, ImageEnhance, ImageOps
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas as rl_canvas

# ═══════════════════════════════════════════════════════════════════════════════
# CONSTANTS  (unchanged from original)
# ═══════════════════════════════════════════════════════════════════════════════

DPI        = 300
MM_TO_PX   = DPI / 25.4

PASSPORT_W_MM = 35
PASSPORT_H_MM = 45
A4_W_MM       = 210
A4_H_MM       = 297

PASSPORT_W_PX = int(PASSPORT_W_MM * MM_TO_PX)   # 413 px
PASSPORT_H_PX = int(PASSPORT_H_MM * MM_TO_PX)   # 531 px
A4_W_PX       = int(A4_W_MM * MM_TO_PX)          # 2480 px
A4_H_PX       = int(A4_H_MM * MM_TO_PX)          # 3508 px

BACKGROUND_COLORS = {
    "White":      (255, 255, 255),
    "Light Blue": (173, 216, 230),
    "Cream":      (255, 253, 240),
    "Light Gray": (240, 240, 240),
}

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG & GLOBAL CSS
# ═══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Passport Photo Studio",
    page_icon="📸",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&display=swap');

/* ── Hide Streamlit chrome ───────────────────────────────────────────────── */
[data-testid="stToolbar"],
[data-testid="stDeployButton"],
#MainMenu { visibility: hidden; display: none; }

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #0f0f0f; color: #f0ede8; }

/* ── Sidebar ─────────────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: #161616 !important;
    border-right: 1px solid #2a2a2a;
}

/* ── Tabs ────────────────────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    background: #161616;
    border-radius: 10px;
    gap: 4px;
    padding: 4px;
    border: 1px solid #2a2a2a;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: #666 !important;
    border-radius: 7px !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.04em !important;
    padding: 0.45rem 1.1rem !important;
    border: none !important;
}
.stTabs [aria-selected="true"] {
    background: #2a2a2a !important;
    color: #f0ede8 !important;
}

/* ── Section labels ──────────────────────────────────────────────────────── */
.card-title {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.13em;
    color: #666;
    margin-bottom: 0.75rem;
    font-weight: 600;
}

/* ── Badges ──────────────────────────────────────────────────────────────── */
.spec-badge {
    display: inline-block;
    background: #1e1e1e;
    border: 1px solid #333;
    border-radius: 6px;
    padding: 0.3rem 0.65rem;
    font-size: 0.76rem;
    color: #c9c5bf;
    margin: 0.15rem;
}

/* ── Status boxes ────────────────────────────────────────────────────────── */
.info-box  { background:#1a2a1a; border:1px solid #2d4a2d; border-radius:8px;
             padding:.8rem 1rem; font-size:.83rem; color:#7fbf7f; margin:.6rem 0; }
.warn-box  { background:#2a2010; border:1px solid #4a3a10; border-radius:8px;
             padding:.8rem 1rem; font-size:.83rem; color:#c9a040; margin:.6rem 0; }
.error-box { background:#2a1010; border:1px solid #5a2020; border-radius:8px;
             padding:.8rem 1rem; font-size:.83rem; color:#e07070; margin:.6rem 0; }

/* ── Buttons ─────────────────────────────────────────────────────────────── */
.stButton > button {
    background: #e8e0d4 !important; color: #0f0f0f !important;
    border: none !important; border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important; font-weight: 600 !important;
    font-size: 0.88rem !important; padding: 0.6rem 1.4rem !important;
    transition: all 0.15s !important;
}
.stButton > button:hover { background: #ffffff !important; transform: translateY(-1px); }

.stDownloadButton > button {
    background: transparent !important; color: #e8e0d4 !important;
    border: 1px solid #444 !important; border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important; font-weight: 500 !important;
    width: 100% !important; transition: all 0.15s !important;
}
.stDownloadButton > button:hover { border-color: #e8e0d4 !important; background: #1e1e1e !important; }

/* ── Inputs ──────────────────────────────────────────────────────────────── */
.stSelectbox > div > div,
.stNumberInput > div > div > input,
.stTextInput > div > div > input {
    background: #1e1e1e !important; border: 1px solid #333 !important;
    border-radius: 8px !important; color: #f0ede8 !important;
}
.stSlider > div > div > div { background: #333 !important; }

hr { border: none; border-top: 1px solid #2a2a2a; margin: 1.2rem 0; }
.stSpinner > div { border-top-color: #e8e0d4 !important; }

/* ── Header ──────────────────────────────────────────────────────────────── */
.studio-header {
    text-align: center; padding: 2rem 0 1.5rem;
    border-bottom: 1px solid #2a2a2a; margin-bottom: 1.5rem;
}
.studio-header h1 {
    font-family: 'DM Serif Display', Georgia, serif;
    font-size: 2.8rem; color: #f0ede8; margin: 0; letter-spacing: -0.4px;
}
.studio-header p {
    font-size: 0.88rem; color: #666; margin-top: 0.3rem;
    letter-spacing: 0.06em; text-transform: uppercase;
}
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# ── IMAGE ADJUSTMENT FUNCTIONS  (NEW)
# ═══════════════════════════════════════════════════════════════════════════════

def apply_adjustments(img: Image.Image, brightness: float, contrast: float, saturation: float) -> Image.Image:
    """
    Apply brightness / contrast / saturation via Pillow ImageEnhance.
    Factor 1.0 = original. Range 0.0 → 3.0.
    """
    img = ImageEnhance.Brightness(img).enhance(brightness)
    img = ImageEnhance.Contrast(img).enhance(contrast)
    img = ImageEnhance.Color(img).enhance(saturation)
    return img


# ═══════════════════════════════════════════════════════════════════════════════
# ── MANUAL CROP  (NEW)
# ═══════════════════════════════════════════════════════════════════════════════

def manual_crop(img: Image.Image, left_pct: float, top_pct: float, right_pct: float, bottom_pct: float) -> Image.Image:
    """
    Crop by percentage offsets from each edge (0–100).
    Processed entirely in Python / Pillow.
    """
    w, h   = img.size
    left   = int(w * left_pct   / 100)
    top    = int(h * top_pct    / 100)
    right  = int(w * (1 - right_pct  / 100))
    bottom = int(h * (1 - bottom_pct / 100))
    if right <= left or bottom <= top:
        return img   # invalid crop — return unchanged
    return img.crop((left, top, right, bottom))


# ═══════════════════════════════════════════════════════════════════════════════
# ── BORDER / FRAME  (NEW)
# ═══════════════════════════════════════════════════════════════════════════════

def add_border(img: Image.Image, thickness_px: int, color: tuple) -> Image.Image:
    """Add a solid-colour border using Pillow ImageOps.expand."""
    if thickness_px <= 0:
        return img
    return ImageOps.expand(img, border=thickness_px, fill=color)


# ═══════════════════════════════════════════════════════════════════════════════
# ── FACE DETECTION & CROP  (original, unchanged)
# ═══════════════════════════════════════════════════════════════════════════════

def detect_and_crop_face(pil_img: Image.Image, bg_color: tuple) -> Image.Image:
    """
    Detect largest face via OpenCV Haar cascades.
    Crop with generous headroom, fit onto passport canvas.
    Falls back to centre-crop if no face found.
    """
    cv_img = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    gray   = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    faces        = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    img_w, img_h = pil_img.size
    if len(faces) == 0:
        ratio = PASSPORT_W_MM / PASSPORT_H_MM
        if img_w / img_h > ratio:
            nw = int(img_h * ratio); left = (img_w - nw) // 2
            crop = pil_img.crop((left, 0, left + nw, img_h))
        else:
            nh = int(img_w / ratio); top = (img_h - nh) // 2
            crop = pil_img.crop((0, top, img_w, top + nh))
        return crop.resize((PASSPORT_W_PX, PASSPORT_H_PX), Image.LANCZOS)

    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    x1 = max(0, x - int(w * 0.45));  y1 = max(0, y - int(h * 0.90))
    x2 = min(img_w, x + w + int(w * 0.45)); y2 = min(img_h, y + h + int(h * 0.45))

    face_crop = pil_img.crop((x1, y1, x2, y2))
    cw, ch    = face_crop.size
    canvas    = Image.new("RGB", (PASSPORT_W_PX, PASSPORT_H_PX), bg_color)
    pr        = PASSPORT_W_PX / PASSPORT_H_PX

    if cw / ch > pr:
        scale = PASSPORT_H_PX / ch; nw = int(cw * scale)
        resized = face_crop.resize((nw, PASSPORT_H_PX), Image.LANCZOS)
        off = (nw - PASSPORT_W_PX) // 2
        canvas.paste(resized.crop((off, 0, off + PASSPORT_W_PX, PASSPORT_H_PX)))
    else:
        scale = PASSPORT_W_PX / cw; nh = int(ch * scale)
        resized = face_crop.resize((PASSPORT_W_PX, nh), Image.LANCZOS)
        off = (nh - PASSPORT_H_PX) // 2
        canvas.paste(resized.crop((0, off, PASSPORT_W_PX, off + PASSPORT_H_PX)))
    return canvas


# ═══════════════════════════════════════════════════════════════════════════════
# ── BACKGROUND REMOVAL  (original, unchanged)
# ═══════════════════════════════════════════════════════════════════════════════

def remove_bg_cutout_pro(pil_img: Image.Image, api_key: str):
    buf = io.BytesIO(); pil_img.save(buf, format="PNG"); buf.seek(0)
    try:
        resp = requests.post(
            "https://www.cutout.pro/api/v1/matting",
            headers={"APIKEY": api_key},
            files={"file": ("photo.png", buf, "image/png")},
            data={"mattingType": 6}, timeout=30,
        )
        if resp.status_code == 200:
            return Image.open(io.BytesIO(resp.content)).convert("RGBA")
        st.markdown(f'<div class="warn-box">⚠ Cutout.Pro {resp.status_code} — falling back to rembg.</div>', unsafe_allow_html=True)
        return None
    except Exception as e:
        st.markdown(f'<div class="warn-box">⚠ Cutout.Pro error: {e} — falling back to rembg.</div>', unsafe_allow_html=True)
        return None


def remove_bg_rembg(pil_img: Image.Image) -> Image.Image:
    try:
        from rembg import remove as rembg_remove
        return rembg_remove(pil_img).convert("RGBA")
    except ImportError:
        st.markdown('<div class="warn-box">⚠ rembg not installed — skipping background removal.</div>', unsafe_allow_html=True)
        return pil_img.convert("RGBA")
    except Exception as e:
        st.markdown(f'<div class="warn-box">⚠ rembg error: {e}</div>', unsafe_allow_html=True)
        return pil_img.convert("RGBA")


def apply_background_removal(pil_img, bg_color, use_cutout, api_key) -> Image.Image:
    rgba = remove_bg_cutout_pro(pil_img, api_key.strip()) if (use_cutout and api_key.strip()) else None
    if rgba is None:
        rgba = remove_bg_rembg(pil_img)
    bg = Image.new("RGBA", rgba.size, bg_color + (255,))
    return Image.alpha_composite(bg, rgba).convert("RGB")


# ═══════════════════════════════════════════════════════════════════════════════
# ── PASSPORT PHOTO PIPELINE  (original, unchanged)
# ═══════════════════════════════════════════════════════════════════════════════

def prepare_passport_photo(pil_img, bg_color, remove_background, use_cutout, api_key, use_face_detect) -> Image.Image:
    img = pil_img.convert("RGB")
    if remove_background:
        img = apply_background_removal(img, bg_color, use_cutout, api_key)
    if use_face_detect:
        img = detect_and_crop_face(img, bg_color)
    else:
        tw, th = img.size; ratio = PASSPORT_W_PX / PASSPORT_H_PX
        if tw / th > ratio:
            nw = int(th * ratio); left = (tw - nw) // 2
            img = img.crop((left, 0, left + nw, th))
        else:
            nh = int(tw / ratio); top = (th - nh) // 2
            img = img.crop((0, top, tw, top + nh))
        img = img.resize((PASSPORT_W_PX, PASSPORT_H_PX), Image.LANCZOS)
    return img


# ═══════════════════════════════════════════════════════════════════════════════
# ── GRID + SHEET GENERATOR  (original, unchanged)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_grid(num_photos, margin_mm, spacing_mm):
    margin_px  = int(margin_mm  * MM_TO_PX)
    spacing_px = int(spacing_mm * MM_TO_PX)
    usable_w   = A4_W_PX - 2 * margin_px
    usable_h   = A4_H_PX - 2 * margin_px
    max_cols   = max(1, int((usable_w + spacing_px) / (PASSPORT_W_PX + spacing_px)))
    max_rows   = max(1, int((usable_h + spacing_px) / (PASSPORT_H_PX + spacing_px)))
    best_cols, best_rows = 1, 1
    for cols in range(1, max_cols + 1):
        rows = math.ceil(num_photos / cols)
        if rows <= max_rows:
            best_cols, best_rows = cols, rows; break
    if best_cols * best_rows < num_photos:
        best_cols, best_rows = max_cols, max_rows
    total_w  = best_cols * PASSPORT_W_PX + (best_cols - 1) * spacing_px
    total_h  = best_rows * PASSPORT_H_PX + (best_rows - 1) * spacing_px
    offset_x = (A4_W_PX - total_w) // 2
    offset_y = (A4_H_PX - total_h) // 2
    return dict(cols=best_cols, rows=best_rows, spacing_px=spacing_px,
                margin_px=margin_px, offset_x=offset_x, offset_y=offset_y,
                total_photos=min(num_photos, best_cols * best_rows))


def generate_a4_sheet(passport_photo, num_photos, bg_color, margin_mm, spacing_mm):
    layout = compute_grid(num_photos, margin_mm, spacing_mm)
    sheet  = Image.new("RGB", (A4_W_PX, A4_H_PX), (255, 255, 255))
    placed = 0
    for row in range(layout["rows"]):
        for col in range(layout["cols"]):
            if placed >= layout["total_photos"]: break
            x = layout["offset_x"] + col * (PASSPORT_W_PX + layout["spacing_px"])
            y = layout["offset_y"] + row * (PASSPORT_H_PX + layout["spacing_px"])
            sheet.paste(passport_photo, (x, y)); placed += 1
    return sheet


# ═══════════════════════════════════════════════════════════════════════════════
# ── EXPORT  (original + helper for single-image download)
# ═══════════════════════════════════════════════════════════════════════════════

def sheet_to_jpg_bytes(sheet, quality=95):
    buf = io.BytesIO()
    sheet.save(buf, format="JPEG", quality=quality, dpi=(DPI, DPI))
    return buf.getvalue()


def sheet_to_pdf_bytes(sheet):
    buf = io.BytesIO()
    a4_w_pt, a4_h_pt = A4
    c = rl_canvas.Canvas(buf, pagesize=A4); c.setPageSize(A4)
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        sheet.save(tmp.name, format="JPEG", quality=95, dpi=(DPI, DPI))
        tmp_path = tmp.name
    try:
        c.drawImage(tmp_path, x=0, y=0, width=a4_w_pt, height=a4_h_pt, preserveAspectRatio=False)
        c.showPage(); c.save()
    finally:
        os.unlink(tmp_path)
    return buf.getvalue()


def pil_to_jpg_bytes(img: Image.Image, quality: int = 92) -> bytes:
    """Export any PIL image to JPEG bytes (used for editor tab downloads)."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


# ═══════════════════════════════════════════════════════════════════════════════
# ── SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div style="padding:1rem 0 1.5rem;">
        <div style="font-family:'DM Serif Display',serif;font-size:1.45rem;color:#f0ede8;">⚙ Settings</div>
        <div style="font-size:0.72rem;color:#555;text-transform:uppercase;letter-spacing:0.1em;margin-top:0.2rem;">
            Global configuration
        </div>
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="card-title">🎨 Photo Background</div>', unsafe_allow_html=True)
    bg_name  = st.selectbox("bg", list(BACKGROUND_COLORS.keys()), label_visibility="collapsed")
    bg_color = BACKGROUND_COLORS[bg_name]
    st.markdown("---")

    st.markdown('<div class="card-title">✂ Background Removal</div>', unsafe_allow_html=True)
    remove_bg = st.toggle("Remove background", value=False)
    if remove_bg:
        st.markdown('<div style="font-size:0.78rem;color:#888;margin-bottom:0.4rem;">Cutout.Pro API Key (optional)</div>', unsafe_allow_html=True)
        cutout_key = st.text_input("apikey", type="password", placeholder="Leave blank → rembg (offline)", label_visibility="collapsed")
        use_cutout = bool(cutout_key.strip())
        if use_cutout:
            st.markdown('<div class="info-box">✓ Cutout.Pro API will be used</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="warn-box">⚡ rembg offline (downloads ~170 MB on first run)</div>', unsafe_allow_html=True)
    else:
        cutout_key = ""; use_cutout = False
    st.markdown("---")

    st.markdown('<div class="card-title">📷 Passport Sheet</div>', unsafe_allow_html=True)
    count_choice    = st.selectbox("count", ["6 photos","12 photos","24 photos","Custom"], label_visibility="collapsed")
    num_photos      = int(count_choice.split()[0]) if count_choice != "Custom" else st.number_input("Custom count", min_value=1, max_value=48, value=9)
    use_face_detect = st.toggle("Auto face-centre crop", value=True)
    st.markdown("---")

    st.markdown('<div class="card-title">📐 Layout (mm)</div>', unsafe_allow_html=True)
    margin_mm  = st.slider("Page margin",   min_value=3.0,  max_value=20.0, value=10.0, step=0.5)
    spacing_mm = st.slider("Photo spacing", min_value=1.0,  max_value=10.0, value=3.0,  step=0.5)
    st.markdown("---")

    st.markdown("""
    <div style="font-size:0.72rem;color:#444;line-height:1.7;">
        <b style="color:#666">Print specs</b><br>35 × 45 mm · 300 DPI · A4
    </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# ── HEADER
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<div class="studio-header">
    <h1>Passport Photo Studio</h1>
    <p>Full photo editor · 35×45 mm · 300 DPI · Print-ready A4</p>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# ── UPLOAD  (shared across all tabs via session state)
# ═══════════════════════════════════════════════════════════════════════════════

up_col, _ = st.columns([1, 2])
with up_col:
    st.markdown('<div class="card-title">📂 Upload Image</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "image", type=["jpg","jpeg","png","webp"], label_visibility="collapsed"
    )

# Track uploads; reset working image when a new file arrives
if uploaded:
    file_id = getattr(uploaded, "file_id", uploaded.name)
    if st.session_state.get("_upload_id") != file_id:
        st.session_state["_upload_id"]  = file_id
        st.session_state["working_img"] = Image.open(uploaded).convert("RGB")
        for k in ("sheet","jpg_bytes","pdf_bytes","passport","edited_bytes"):
            st.session_state.pop(k, None)

if not uploaded:
    st.markdown('<div class="warn-box" style="max-width:520px;">⬆ Upload a photo above to begin.</div>', unsafe_allow_html=True)
    st.stop()

orig_img: Image.Image = Image.open(uploaded).convert("RGB")

st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════════
# ── TABS
# ═══════════════════════════════════════════════════════════════════════════════

tab_adjust, tab_crop, tab_border, tab_passport = st.tabs([
    "🎛  Adjustments",
    "✂  Crop",
    "🖼  Border / Frame",
    "🪪  Passport Sheet",
])


# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — ADJUSTMENTS
# ─────────────────────────────────────────────────────────────────────────────

with tab_adjust:
    left, right = st.columns([1, 1.3], gap="large")

    with left:
        st.markdown('<div class="card-title">🌤 Brightness · Contrast · Saturation</div>', unsafe_allow_html=True)

        brightness = st.slider("Brightness",  0.1, 3.0, 1.0, 0.05,
                               help="1.0 = original. Lower = darker, higher = brighter.")
        contrast   = st.slider("Contrast",    0.1, 3.0, 1.0, 0.05,
                               help="1.0 = original. Lower = flat, higher = punchy.")
        saturation = st.slider("Saturation",  0.0, 3.0, 1.0, 0.05,
                               help="0 = greyscale · 1 = original · >1 = vivid colours.")

        apply_adj = st.button("✦ Apply Adjustments", use_container_width=True)
        if apply_adj:
            base     = st.session_state.get("working_img", orig_img)
            adjusted = apply_adjustments(base, brightness, contrast, saturation)
            st.session_state["working_img"]  = adjusted
            st.session_state["edited_bytes"] = pil_to_jpg_bytes(adjusted)
            st.markdown('<div class="info-box">✓ Adjustments applied to working image.</div>', unsafe_allow_html=True)

        if st.button("↺ Reset to Original", use_container_width=True):
            st.session_state["working_img"] = orig_img.copy()
            for k in ("edited_bytes","sheet","jpg_bytes","pdf_bytes","passport"):
                st.session_state.pop(k, None)
            st.markdown('<div class="info-box">✓ Reset to original upload.</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="card-title">👁 Live Preview</div>', unsafe_allow_html=True)
        live_preview = apply_adjustments(orig_img, brightness, contrast, saturation)
        st.image(live_preview, caption="Preview (not yet committed)", use_container_width=True)
        w, h = orig_img.size
        st.markdown(f"""
        <div style="margin-top:0.4rem;">
            <span class="spec-badge">{w} × {h} px</span>
            <span class="spec-badge">B {brightness:.2f}</span>
            <span class="spec-badge">C {contrast:.2f}</span>
            <span class="spec-badge">S {saturation:.2f}</span>
        </div>""", unsafe_allow_html=True)

        if "edited_bytes" in st.session_state:
            st.download_button("⬇ Download Adjusted Image",
                data=st.session_state["edited_bytes"],
                file_name="adjusted.jpg", mime="image/jpeg", use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — CROP
# ─────────────────────────────────────────────────────────────────────────────

with tab_crop:
    left, right = st.columns([1, 1.3], gap="large")

    with left:
        st.markdown('<div class="card-title">✂ Manual Crop — Trim from each edge (%)</div>', unsafe_allow_html=True)
        st.markdown('<div style="font-size:0.8rem;color:#666;margin-bottom:0.8rem;">How many percent to remove from each side. 0 = no trim.</div>', unsafe_allow_html=True)

        cr_left   = st.slider("Trim Left %",   0.0, 49.0, 0.0, 0.5)
        cr_right  = st.slider("Trim Right %",  0.0, 49.0, 0.0, 0.5)
        cr_top    = st.slider("Trim Top %",    0.0, 49.0, 0.0, 0.5)
        cr_bottom = st.slider("Trim Bottom %", 0.0, 49.0, 0.0, 0.5)

        apply_crop_btn = st.button("✦ Apply Manual Crop", use_container_width=True)
        if apply_crop_btn:
            base    = st.session_state.get("working_img", orig_img)
            cropped = manual_crop(base, cr_left, cr_top, cr_right, cr_bottom)
            st.session_state["working_img"]  = cropped
            st.session_state["edited_bytes"] = pil_to_jpg_bytes(cropped)
            st.markdown('<div class="info-box">✓ Crop applied to working image.</div>', unsafe_allow_html=True)

        st.markdown("---")
        st.markdown('<div class="card-title">👤 Auto Face Crop</div>', unsafe_allow_html=True)
        face_ratio = st.selectbox("Output ratio", ["3:4 (Passport)","1:1 (Square)","4:5 (Portrait)"])
        face_crop_btn = st.button("✦ Auto Face Crop", use_container_width=True)
        if face_crop_btn:
            base = st.session_state.get("working_img", orig_img)
            cropped = detect_and_crop_face(base, bg_color)
            ratio_map = {"3:4 (Passport)":(3,4), "1:1 (Square)":(1,1), "4:5 (Portrait)":(4,5)}
            rw, rh = ratio_map[face_ratio]
            target_w = PASSPORT_W_PX * rw // 3
            target_h = PASSPORT_H_PX * rh // 4
            cropped = cropped.resize((target_w, target_h), Image.LANCZOS)
            st.session_state["working_img"]  = cropped
            st.session_state["edited_bytes"] = pil_to_jpg_bytes(cropped)
            st.markdown('<div class="info-box">✓ Face crop applied.</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="card-title">👁 Crop Preview</div>', unsafe_allow_html=True)
        base         = st.session_state.get("working_img", orig_img)
        crop_preview = manual_crop(base.copy(), cr_left, cr_top, cr_right, cr_bottom)
        st.image(crop_preview, caption="Crop preview (not yet committed)", use_container_width=True)
        pw, ph = crop_preview.size
        st.markdown(f'<div style="margin-top:0.4rem;"><span class="spec-badge">Output: {pw} × {ph} px</span></div>', unsafe_allow_html=True)

        if "edited_bytes" in st.session_state:
            st.download_button("⬇ Download Cropped Image",
                data=st.session_state["edited_bytes"],
                file_name="cropped.jpg", mime="image/jpeg", use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — BORDER / FRAME
# ─────────────────────────────────────────────────────────────────────────────

with tab_border:
    left, right = st.columns([1, 1.3], gap="large")

    BORDER_PRESETS = {
        "White":     (255, 255, 255),
        "Black":     (0,   0,   0  ),
        "Navy Blue": (20,  40,  100),
        "Deep Red":  (180, 20,  20 ),
        "Gold":      (212, 175, 55 ),
        "Soft Gray": (180, 180, 180),
    }

    with left:
        st.markdown('<div class="card-title">🖼 Border Settings</div>', unsafe_allow_html=True)

        border_thickness = st.slider("Thickness (px)", 0, 120, 20, 2,
                                     help="Pixels added uniformly to all four edges.")
        border_color_name = st.selectbox("Border colour", list(BORDER_PRESETS.keys()))
        border_color      = BORDER_PRESETS[border_color_name]

        use_custom_color = st.toggle("Use custom hex colour", value=False)
        if use_custom_color:
            hex_val = st.text_input("Hex colour", value="#ffffff", placeholder="#RRGGBB")
            try:
                h = hex_val.strip().lstrip("#")
                border_color = (int(h[0:2],16), int(h[2:4],16), int(h[4:6],16))
                st.markdown(f'<div class="info-box">Colour → rgb{border_color}</div>', unsafe_allow_html=True)
            except Exception:
                st.markdown('<div class="warn-box">⚠ Invalid hex — using preset.</div>', unsafe_allow_html=True)
                border_color = BORDER_PRESETS[border_color_name]

        apply_border_btn = st.button("✦ Apply Border", use_container_width=True)
        if apply_border_btn:
            base   = st.session_state.get("working_img", orig_img)
            framed = add_border(base, border_thickness, border_color)
            st.session_state["working_img"]  = framed
            st.session_state["edited_bytes"] = pil_to_jpg_bytes(framed)
            st.markdown('<div class="info-box">✓ Border applied to working image.</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="card-title">👁 Border Preview</div>', unsafe_allow_html=True)
        base           = st.session_state.get("working_img", orig_img)
        border_preview = add_border(base.copy(), border_thickness, border_color)
        st.image(border_preview, caption="Border preview (not yet committed)", use_container_width=True)
        bw, bh = border_preview.size
        st.markdown(f"""
        <div style="margin-top:0.4rem;">
            <span class="spec-badge">{bw} × {bh} px</span>
            <span class="spec-badge">+{border_thickness}px</span>
            <span class="spec-badge">rgb{border_color}</span>
        </div>""", unsafe_allow_html=True)

        if "edited_bytes" in st.session_state:
            st.download_button("⬇ Download with Border",
                data=st.session_state["edited_bytes"],
                file_name="bordered.jpg", mime="image/jpeg", use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 4 — PASSPORT SHEET  (original logic, now sources from working_img)
# ─────────────────────────────────────────────────────────────────────────────

with tab_passport:
    left, right = st.columns([1, 1.4], gap="large")

    with left:
        st.markdown('<div class="card-title">🪪 Source Image</div>', unsafe_allow_html=True)
        working = st.session_state.get("working_img", orig_img)
        st.image(working, caption="Working image (includes all edits)", use_container_width=True)
        w, h = working.size
        st.markdown(f"""
        <div style="display:flex;gap:0.4rem;flex-wrap:wrap;margin-top:0.5rem;">
            <span class="spec-badge">{w} × {h} px</span>
            <span class="spec-badge">{uploaded.name.split('.')[-1].upper()}</span>
        </div>""", unsafe_allow_html=True)
        st.markdown('<div style="font-size:0.78rem;color:#555;margin:.8rem 0 0.3rem;">Sheet settings are in the sidebar ←</div>', unsafe_allow_html=True)
        generate = st.button("✦ Generate Passport Sheet", use_container_width=True)

    with right:
        st.markdown('<div class="card-title">📄 A4 Sheet Preview & Download</div>', unsafe_allow_html=True)

        if generate:
            with st.spinner("Building sheet…"):
                try:
                    src      = st.session_state.get("working_img", orig_img)
                    passport = prepare_passport_photo(
                        pil_img=src, bg_color=bg_color,
                        remove_background=remove_bg,
                        use_cutout=use_cutout, api_key=cutout_key,
                        use_face_detect=use_face_detect,
                    )
                    sheet = generate_a4_sheet(
                        passport_photo=passport, num_photos=num_photos,
                        bg_color=bg_color, margin_mm=margin_mm, spacing_mm=spacing_mm,
                    )
                    st.session_state.update({
                        "sheet":     sheet,
                        "jpg_bytes": sheet_to_jpg_bytes(sheet),
                        "pdf_bytes": sheet_to_pdf_bytes(sheet),
                        "passport":  passport,
                    })
                except Exception as e:
                    st.markdown(f'<div class="error-box">❌ {e}</div>', unsafe_allow_html=True)
                    st.exception(e)

        if "sheet" in st.session_state:
            sheet = st.session_state["sheet"]
            pv_w  = 700; pv_h = int(pv_w * A4_H_PX / A4_W_PX)
            st.image(sheet.resize((pv_w, pv_h), Image.LANCZOS),
                     caption="A4 Sheet (scaled preview)", use_container_width=True)
            layout = compute_grid(num_photos, margin_mm, spacing_mm)
            st.markdown(f"""
            <div style="display:flex;gap:0.4rem;flex-wrap:wrap;margin:.5rem 0 1rem;">
                <span class="spec-badge">Grid {layout['cols']}×{layout['rows']}</span>
                <span class="spec-badge">{layout['total_photos']} photos</span>
                <span class="spec-badge">300 DPI · A4</span>
            </div>""", unsafe_allow_html=True)

            dl1, dl2 = st.columns(2)
            with dl1:
                st.download_button("⬇ Download JPG", data=st.session_state["jpg_bytes"],
                    file_name="passport_sheet.jpg", mime="image/jpeg", use_container_width=True)
            with dl2:
                st.download_button("⬇ Download PDF", data=st.session_state["pdf_bytes"],
                    file_name="passport_sheet.pdf", mime="application/pdf", use_container_width=True)
            st.markdown('<div class="info-box">✓ Print at 100% scale on A4 for accurate 35×45 mm photos.</div>', unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="border:1px solid #2a2a2a;border-radius:12px;height:380px;
                        display:flex;flex-direction:column;align-items:center;
                        justify-content:center;background:#141414;color:#444;">
                <div style="font-size:2.8rem;margin-bottom:1rem;">🪪</div>
                <div style="font-size:0.82rem;letter-spacing:0.05em;text-transform:uppercase;">
                    Sheet preview will appear here
                </div>
            </div>""", unsafe_allow_html=True)
            