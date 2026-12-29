"""
Procedural 2D Stick-Figure Apocalyptic Survival Short (9:16 Vertical, 24 FPS)
Generates both the cinematic sound-designed audio track and the rendered MP4 video
using Python (Pillow + NumPy + OpenCV) and FFmpeg.

Scenes:
  1. [0.00s - 4.40s | Hook] Character design sheet flash (front & side view on off-white)
     -> whip-cut to dark survival rooftop night with burning skyline rim light.
  2. [4.40s - 10.10s | Konflik] Fast dynamic side-tracking rooftop sprint toward a wooden
     barricade; glances back in panic, ducks down as dozens of green-eyed zombie stick
     figures burst through the stairwell door with camera shake & debris.
  3. [10.10s - 19.20s | Cliffhanger] High-contrast B&W with selective red scarf and green
     zombie eyes in the alley below; violent wind scarf flutter, helicopter spotlight
     sweeping through rain & fog, dramatic zoom-out, slow-motion upward head turn.
"""

import math
import os
import random
import subprocess
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
WIDTH, HEIGHT = 720, 1280  # 9:16 Vertical
FPS = 24
SR = 24000

BASE_DIR = Path(__file__).resolve().parent
INTER_DIR = BASE_DIR.parent / "intermediate"
OUT_VIDEO = BASE_DIR / "stickman_survival_part1.mp4"
RAW_VIDEO = INTER_DIR / "raw_video.mp4"
MIX_AUDIO = INTER_DIR / "mixed_audio.wav"

VO1_PATH = INTER_DIR / "vo1.wav"
VO2_PATH = INTER_DIR / "vo2.wav"
VO3_PATH = INTER_DIR / "vo3.wav"

# Timeline (seconds)
T_SHEET_END = 1.45
T_S1_END = 4.40
T_S2_END = 10.10
T_TOTAL = 19.20
TOTAL_FRAMES = int(round(T_TOTAL * FPS))

# Color palette
OFF_WHITE = (244, 241, 234)
INK_BLACK = (12, 12, 15)
SCARF_RED = (232, 24, 24)
SCARF_RED_DARK = (155, 10, 15)
PACK_GRAY = (58, 62, 70)
PACK_GRAY_LIGHT = (95, 100, 110)
EYE_WHITE = (255, 255, 255)
ZOMBIE_GREEN = (57, 255, 20)
ZOMBIE_GREEN_DIM = (22, 155, 20)
FIRE_ORANGE = (255, 92, 32)
FIRE_RED = (180, 32, 16)
WOOD_DARK = (62, 42, 28)
WOOD_MID = (92, 64, 42)
WOOD_LIGHT = (126, 92, 62)

# Fonts
FONT_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_MONO_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"


def load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


FONT_TITLE = load_font(FONT_BOLD_PATH, 38)
FONT_SUB = load_font(FONT_BOLD_PATH, 32)
FONT_SUB_SM = load_font(FONT_BOLD_PATH, 26)
FONT_LABEL = load_font(FONT_MONO_BOLD_PATH, 20)
FONT_BADGE = load_font(FONT_BOLD_PATH, 46)
FONT_BADGE_SM = load_font(FONT_BOLD_PATH, 28)


# ---------------------------------------------------------------------------
# Audio Synthesis & Mixing
# ---------------------------------------------------------------------------
def read_wav_mono(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    if sr != SR:
        idx = np.linspace(0, len(data) - 1, int(len(data) * SR / sr))
        data = np.interp(idx, np.arange(len(data)), data)
    return data


def build_mixed_audio() -> None:
    n_samples = int(T_TOTAL * SR)
    t = np.arange(n_samples, dtype=np.float32) / SR
    mix = np.zeros(n_samples, dtype=np.float32)

    rng = np.random.default_rng(42)

    # 1. Dark atmospheric sub-drone + wind hiss
    drone = 0.08 * np.sin(2 * np.pi * 46.0 * t) + 0.05 * np.sin(2 * np.pi * 69.2 * t + 0.6)
    drone *= 0.65 + 0.35 * np.sin(2 * np.pi * 0.18 * t)
    mix += drone

    noise = rng.standard_normal(n_samples).astype(np.float32)
    # Simple moving-average lowpass for wind rumble
    wind_kernel = np.ones(45, dtype=np.float32) / 45.0
    wind = np.convolve(noise, wind_kernel, mode="same")
    wind_env = np.clip((t - 1.2) / 1.5, 0.0, 1.0)
    # Stronger wind in cliffhanger
    wind_env += 0.85 * np.clip((t - T_S2_END) / 1.5, 0.0, 1.0)
    mix += 0.14 * wind * wind_env

    # 2. Rain patter during cliffhanger
    rain_mask = np.clip((t - (T_S2_END - 0.3)) / 0.8, 0.0, 1.0)
    rain_hiss = rng.standard_normal(n_samples).astype(np.float32)
    rain_hiss = rain_hiss - np.convolve(rain_hiss, np.ones(8) / 8.0, mode="same")
    mix += 0.055 * rain_hiss * rain_mask

    # 3. Footsteps during sprinting (1.5s to 7.8s)
    step_times = np.arange(1.65, 7.65, 0.24)
    for st in step_times:
        i0 = int(st * SR)
        seg_len = int(0.08 * SR)
        if i0 + seg_len < n_samples:
            lt = np.arange(seg_len, dtype=np.float32) / SR
            thud = 0.22 * np.sin(2 * np.pi * 92 * np.exp(-lt * 22) * lt) * np.exp(-lt * 34)
            grit = 0.09 * rng.standard_normal(seg_len).astype(np.float32) * np.exp(-lt * 55)
            mix[i0:i0 + seg_len] += thud + grit

    # 4. Whip-cut whoosh at transition from design sheet to rooftop (1.42s)
    for wt, amp in [(T_SHEET_END - 0.08, 0.28), (T_S1_END - 0.05, 0.22), (T_S2_END - 0.06, 0.26)]:
        i0 = max(0, int(wt * SR))
        seg_len = int(0.32 * SR)
        if i0 + seg_len < n_samples:
            lt = np.arange(seg_len, dtype=np.float32) / SR
            env = np.sin(np.pi * lt / 0.32) ** 1.5
            whoosh = np.convolve(rng.standard_normal(seg_len).astype(np.float32), np.ones(18) / 18.0, mode="same")
            mix[i0:i0 + seg_len] += amp * whoosh * env

    # 5. Stairwell DOOR BURST slam (at ~7.55s)
    burst_t = 7.55
    i0 = int(burst_t * SR)
    seg_len = int(0.75 * SR)
    if i0 + seg_len < n_samples:
        lt = np.arange(seg_len, dtype=np.float32) / SR
        sub_boom = 0.65 * np.sin(2 * np.pi * 55 * np.exp(-lt * 6.5) * lt) * np.exp(-lt * 4.5)
        crack = 0.42 * rng.standard_normal(seg_len).astype(np.float32) * np.exp(-lt * 16.0)
        mix[i0:i0 + seg_len] += sub_boom + crack

    # 6. Zombie horde low dissonant rumble (7.6s to 10.1s)
    z_env = np.clip((t - 7.55) / 0.25, 0.0, 1.0) * np.clip((T_S2_END + 0.4 - t) / 0.8, 0.0, 1.0)
    z_rumble = 0.09 * np.sin(2 * np.pi * 110 * t + 1.8 * np.sin(2 * np.pi * 3.1 * t))
    z_rumble += 0.06 * np.sin(2 * np.pi * 123 * t + 1.2 * np.sin(2 * np.pi * 4.4 * t))
    mix += z_rumble * z_env

    # 7. Helicopter rotor blade thump (11.8s to end)
    heli_env = np.clip((t - 11.4) / 2.2, 0.0, 1.0) * np.clip((T_TOTAL - t) / 0.8, 0.0, 1.0)
    rotor_lfo = np.maximum(0.0, np.sin(2 * np.pi * 5.8 * t)) ** 4.0
    rotor_thump = (
        0.22 * np.sin(2 * np.pi * 52.0 * t)
        + 0.14 * np.convolve(rng.standard_normal(n_samples).astype(np.float32), np.ones(20) / 20.0, mode="same")
    )
    mix += rotor_thump * rotor_lfo * heli_env

    # 8. Tense heartbeat at the final 3.2 seconds
    for ht in [15.8, 16.05, 16.95, 17.20, 18.0, 18.28]:
        i0 = int(ht * SR)
        seg_len = int(0.16 * SR)
        if i0 + seg_len < n_samples:
            lt = np.arange(seg_len, dtype=np.float32) / SR
            beat = 0.36 * np.sin(2 * np.pi * 48 * np.exp(-lt * 10) * lt) * np.exp(-lt * 18)
            mix[i0:i0 + seg_len] += beat

    # 9. Layer Voiceovers cleanly on top
    vo_placements = [(VO1_PATH, 0.12), (VO2_PATH, 4.50), (VO3_PATH, 10.22)]
    for path, start_s in vo_placements:
        if path.exists():
            vo = read_wav_mono(path)
            # Soft normalize voice
            peak = np.max(np.abs(vo))
            if peak > 0.01:
                vo = vo * (0.92 / peak)
            i0 = int(start_s * SR)
            end = min(n_samples, i0 + len(vo))
            mix[i0:end] *= 0.45  # duck ambience under voiceover
            mix[i0:end] += vo[: end - i0]

    # Soft clip / limiter
    mix = np.tanh(mix * 1.05) * 0.94
    pcm = (mix * 32767).astype(np.int16)

    with wave.open(str(MIX_AUDIO), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


# ---------------------------------------------------------------------------
# Procedural Drawing Helpers
# ---------------------------------------------------------------------------
def add_radial_glow(base: Image.Image, cx: float, cy: float, radius: float, color: tuple, alpha: float) -> None:
    r = int(radius)
    if r <= 2:
        return
    size = r * 2
    y, x = np.ogrid[-r:r, -r:r]
    dist = np.sqrt(x * x + y * y) / r
    mask = np.clip(1.0 - dist, 0.0, 1.0) ** 2.2
    mask = (mask * alpha * 255).astype(np.uint8)
    overlay = Image.new("RGBA", (size, size), (*color, 0))
    overlay.putalpha(Image.fromarray(mask))
    base.alpha_composite(overlay, dest=(int(cx - r), int(cy - r)))


def draw_thick_segment(draw: ImageDraw.ImageDraw, p1, p2, width: int, color, outline=None):
    if outline is not None:
        draw.line([p1, p2], fill=outline, width=width + 4)
        rr = (width + 4) / 2
        for px, py in (p1, p2):
            draw.ellipse([px - rr, py - rr, px + rr, py + rr], fill=outline)
    draw.line([p1, p2], fill=color, width=width)
    r = width / 2
    for px, py in (p1, p2):
        draw.ellipse([px - r, py - r, px + r, py + r], fill=color)


def draw_scarf_ribbon(
    draw: ImageDraw.ImageDraw,
    anchor: tuple,
    t: float,
    direction: float = -1.0,
    wind_strength: float = 1.0,
    length: float = 95.0,
    thick: int = 12,
    outline: bool = True,
):
    """Multi-segment fluttering red scarf physics."""
    pts = []
    segs = 8
    ax, ay = anchor
    for i in range(segs + 1):
        frac = i / segs
        wave_y = (
            math.sin(t * (10.0 + 9.0 * wind_strength) - frac * 5.2) * (10.0 + 22.0 * wind_strength) * frac
            + math.cos(t * 17.0 - frac * 8.0) * (4.0 * wind_strength) * frac
        )
        wave_x = direction * (length * frac) + math.sin(t * 14.0 - frac * 3.0) * 4.0 * wind_strength * frac
        # Slight upward lift in heavy wind
        lift = -10.0 * wind_strength * frac
        pts.append((ax + wave_x, ay + wave_y + lift))

    # Draw scarf tail outline first
    if outline:
        for i in range(segs):
            w = max(5, int(thick * (1.0 - 0.35 * (i / segs))))
            draw.line([pts[i], pts[i + 1]], fill=INK_BLACK, width=w + 5)
    # Main vibrant red ribbon
    for i in range(segs):
        w = max(4, int(thick * (1.0 - 0.35 * (i / segs))))
        c = SCARF_RED if i % 2 == 0 else (218, 18, 22)
        draw.line([pts[i], pts[i + 1]], fill=c, width=w)
    # Wrap collar knot around neck
    r = thick * 0.72
    if outline:
        draw.ellipse([ax - r - 2, ay - r * 0.7 - 2, ax + r + 2, ay + r * 0.7 + 2], fill=INK_BLACK)
    draw.ellipse([ax - r, ay - r * 0.7, ax + r, ay + r * 0.7], fill=SCARF_RED)


def draw_stick_hero(
    img: Image.Image,
    hip: tuple,
    scale: float = 1.0,
    pose: str = "front",
    phase: float = 0.0,
    t: float = 0.0,
    wind: float = 1.0,
    look_back: bool = False,
    head_tilt_up: float = 0.0,
    rim_color=None,
    outline_on_black: bool = False,
):
    """
    Draws the signature minimalist black stick figure:
    - Round head with expressive glowing white eyes
    - Bright red scarf
    - Small dark gray survival backpack
    """
    draw = ImageDraw.Draw(img)
    hx, hy = hip
    s = scale
    limb_w = max(4, int(11 * s))
    head_r = 25 * s
    torso_len = 66 * s
    upper_arm = 32 * s
    lower_arm = 30 * s
    upper_leg = 38 * s
    lower_leg = 38 * s

    ink = INK_BLACK
    rim = rim_color if rim_color is not None else ((230, 230, 235) if outline_on_black else None)

    def limb(p1, p2, w=limb_w):
        draw_thick_segment(draw, p1, p2, w, ink, outline=rim)

    if pose == "front":
        neck = (hx, hy - torso_len)
        head = (hx, neck[1] - head_r * 1.05)
        # Backpack peeking slightly behind shoulders
        bp = [hx - 24 * s, neck[1] + 2 * s, hx + 24 * s, hy - 10 * s]
        draw.rounded_rectangle(bp, radius=int(8 * s), fill=PACK_GRAY, outline=ink, width=max(2, int(3 * s)))
        # Legs
        limb((hx - 10 * s, hy), (hx - 16 * s, hy + upper_leg + lower_leg))
        limb((hx + 10 * s, hy), (hx + 16 * s, hy + upper_leg + lower_leg))
        # Torso
        limb((hx, hy), neck, int(13 * s))
        # Arms
        limb((hx - 4 * s, neck[1] + 8 * s), (hx - 28 * s, neck[1] + 38 * s))
        limb((hx + 4 * s, neck[1] + 8 * s), (hx + 28 * s, neck[1] + 38 * s))
        limb((hx - 28 * s, neck[1] + 38 * s), (hx - 24 * s, neck[1] + 68 * s))
        limb((hx + 28 * s, neck[1] + 38 * s), (hx + 24 * s, neck[1] + 68 * s))
        # Scarf
        draw_scarf_ribbon(draw, (hx, neck[1] + 4 * s), t, direction=-1.0, wind_strength=0.4, length=68 * s, thick=int(13 * s))
        # Head
        draw.ellipse([head[0] - head_r, head[1] - head_r, head[0] + head_r, head[1] + head_r], fill=ink, outline=rim, width=2 if rim else 0)
        # Expressive glowing white eyes
        ex, ey = head[0], head[1] - 2 * s
        draw.ellipse([ex - 12 * s, ey - 5 * s, ex - 3 * s, ey + 6 * s], fill=EYE_WHITE)
        draw.ellipse([ex + 3 * s, ey - 5 * s, ex + 12 * s, ey + 6 * s], fill=EYE_WHITE)

    elif pose == "side_idle":
        neck = (hx + 4 * s, hy - torso_len)
        head = (neck[0] + 2 * s, neck[1] - head_r * 1.08)
        # Backpack on back (left side)
        bp = [neck[0] - 28 * s, neck[1] + 8 * s, neck[0] - 4 * s, hy - 8 * s]
        draw.rounded_rectangle(bp, radius=int(7 * s), fill=PACK_GRAY, outline=ink, width=max(2, int(3 * s)))
        draw.rectangle([neck[0] - 23 * s, neck[1] + 18 * s, neck[0] - 11 * s, neck[1] + 30 * s], fill=PACK_GRAY_LIGHT)
        # Scarf behind
        draw_scarf_ribbon(draw, (neck[0], neck[1] + 5 * s), t, direction=-1.0, wind_strength=wind, length=92 * s, thick=int(13 * s))
        # Legs
        limb((hx, hy), (hx - 6 * s, hy + upper_leg))
        limb((hx - 6 * s, hy + upper_leg), (hx - 4 * s, hy + upper_leg + lower_leg))
        limb((hx, hy), (hx + 10 * s, hy + upper_leg))
        limb((hx + 10 * s, hy + upper_leg), (hx + 14 * s, hy + upper_leg + lower_leg))
        # Torso
        limb((hx, hy), neck, int(13 * s))
        # Arm
        limb((neck[0], neck[1] + 8 * s), (neck[0] + 6 * s, neck[1] + 38 * s))
        limb((neck[0] + 6 * s, neck[1] + 38 * s), (neck[0] + 12 * s, neck[1] + 64 * s))
        # Head (optionally tilting up toward helicopter spotlight)
        draw.ellipse([head[0] - head_r, head[1] - head_r, head[0] + head_r, head[1] + head_r], fill=ink, outline=rim, width=2 if rim else 0)
        ex = head[0] + 10 * s
        ey = head[1] - (3 + 9 * head_tilt_up) * s
        if img.mode == "RGBA":
            add_radial_glow(img, ex, ey, 16 * s, (255, 255, 255), 0.35)
        draw = ImageDraw.Draw(img)
        draw.polygon(
            [
                (ex - 7 * s, ey - 5 * s),
                (ex + 9 * s, ey - 2 * s - 2 * s * head_tilt_up),
                (ex + 6 * s, ey + 5 * s),
                (ex - 6 * s, ey + 4 * s),
            ],
            fill=EYE_WHITE,
        )

    elif pose == "run":
        lean = 0.34
        neck = (hx + math.sin(lean) * torso_len, hy - math.cos(lean) * torso_len)
        head = (neck[0] + 6 * s, neck[1] - head_r * 1.0)
        # Backpack angled with torso
        bp_pts = [
            (neck[0] - 28 * s, neck[1] + 10 * s),
            (neck[0] - 6 * s, neck[1] + 4 * s),
            (hx - 14 * s, hy - 12 * s),
            (hx - 35 * s, hy - 6 * s),
        ]
        draw.polygon(bp_pts, fill=PACK_GRAY, outline=ink)
        # Straps accent
        draw.line([bp_pts[0], bp_pts[3]], fill=ink, width=max(2, int(3 * s)))

        # Scarf trailing dynamically behind
        draw_scarf_ribbon(draw, (neck[0], neck[1] + 6 * s), t, direction=-1.0, wind_strength=1.25 * wind, length=115 * s, thick=int(13 * s))

        # Running leg helper
        def leg_cycle(p):
            a1 = math.sin(p) * 0.95
            knee = (hx + math.sin(a1) * upper_leg, hy + math.cos(a1) * upper_leg)
            bend = max(0.0, -math.cos(p + 0.6)) * 1.15
            a2 = a1 - bend - 0.15
            foot = (knee[0] + math.sin(a2) * lower_leg, knee[1] + math.cos(a2) * lower_leg)
            limb((hx, hy), knee)
            limb(knee, foot)

        def arm_cycle(p):
            a1 = math.sin(p) * 0.9
            sh = (neck[0] - 2 * s, neck[1] + 8 * s)
            el = (sh[0] + math.sin(a1) * upper_arm, sh[1] + math.cos(a1) * upper_arm)
            a2 = a1 + 0.95
            hand = (el[0] + math.sin(a2) * lower_arm, el[1] + math.cos(a2) * lower_arm)
            limb(sh, el)
            limb(el, hand)

        # Back limbs
        leg_cycle(phase + math.pi)
        arm_cycle(phase)
        # Torso
        limb((hx, hy), neck, int(13 * s))
        # Front limbs
        leg_cycle(phase)
        arm_cycle(phase + math.pi)
        # Head
        draw.ellipse([head[0] - head_r, head[1] - head_r, head[0] + head_r, head[1] + head_r], fill=ink, outline=rim, width=2 if rim else 0)
        # Eyes (panic glance back when look_back=True)
        eye_dir = -1.0 if look_back else 1.0
        ex = head[0] + eye_dir * 10 * s
        ey = head[1] - 3 * s
        if img.mode == "RGBA":
            add_radial_glow(img, ex, ey, 16 * s, (255, 255, 255), 0.35)
        draw = ImageDraw.Draw(img)
        draw.polygon(
            [
                (ex - 6 * s, ey - 5 * s),
                (ex + 8 * s * eye_dir, ey - 2 * s),
                (ex + 5 * s * eye_dir, ey + 5 * s),
                (ex - 5 * s, ey + 4 * s),
            ],
            fill=EYE_WHITE,
        )

    elif pose == "duck":
        # Crouched tightly behind wooden barricade
        neck = (hx + 20 * s, hy - 36 * s)
        head = (neck[0] + 10 * s, neck[1] - 20 * s)
        bp = [hx - 14 * s, neck[1] - 8 * s, hx + 14 * s, hy - 14 * s]
        draw.rounded_rectangle(bp, radius=int(7 * s), fill=PACK_GRAY, outline=ink, width=max(2, int(3 * s)))
        draw_scarf_ribbon(draw, (neck[0], neck[1] + 2 * s), t, direction=-1.0, wind_strength=1.1, length=92 * s, thick=int(12 * s))
        # Bent crouched legs
        limb((hx, hy), (hx + 24 * s, hy + 18 * s))
        limb((hx + 24 * s, hy + 18 * s), (hx + 16 * s, hy + 52 * s))
        limb((hx, hy), (hx - 10 * s, hy + 24 * s))
        limb((hx - 10 * s, hy + 24 * s), (hx - 2 * s, hy + 52 * s))
        # Torso & tucked arm
        limb((hx, hy), neck, int(13 * s))
        limb((neck[0], neck[1] + 6 * s), (neck[0] + 18 * s, neck[1] + 26 * s))
        limb((neck[0] + 18 * s, neck[1] + 26 * s), (neck[0] + 8 * s, neck[1] + 40 * s))
        # Head glancing back toward stairwell door
        draw.ellipse([head[0] - head_r, head[1] - head_r, head[0] + head_r, head[1] + head_r], fill=ink, outline=rim, width=2 if rim else 0)
        ex = head[0] - 9 * s
        ey = head[1] - 3 * s
        if img.mode == "RGBA":
            add_radial_glow(img, ex, ey, 18 * s, (255, 255, 255), 0.45)
        draw = ImageDraw.Draw(img)
        draw.ellipse([ex - 7 * s, ey - 6 * s, ex + 5 * s, ey + 6 * s], fill=EYE_WHITE)


def draw_zombie(img: Image.Image, hip: tuple, scale: float, phase: float, direction: float = 1.0, glow_alpha: float = 0.65):
    """Draws a hunched stick-figure zombie with glowing green eyes."""
    draw = ImageDraw.Draw(img)
    hx, hy = hip
    s = scale
    limb_w = max(2, int(8 * s))
    head_r = 18 * s
    lean = 0.48 * direction
    neck = (hx + math.sin(lean) * 52 * s, hy - math.cos(lean) * 52 * s)
    head = (neck[0] + 6 * s * direction, neck[1] - 13 * s)
    col = (14, 16, 15)

    # Shuffling legs
    for off in (0.0, math.pi):
        a = math.sin(phase + off) * 0.65
        knee = (hx + math.sin(a) * 28 * s, hy + math.cos(a) * 28 * s)
        foot = (knee[0] + math.sin(a - 0.3 * direction) * 28 * s, knee[1] + math.cos(a) * 28 * s)
        draw_thick_segment(draw, (hx, hy), knee, limb_w, col)
        draw_thick_segment(draw, knee, foot, limb_w, col)

    # Torso
    draw_thick_segment(draw, (hx, hy), neck, int(limb_w * 1.15), col)
    # Outstretched grabbing arms
    arm_bob = math.sin(phase * 1.4) * 8 * s
    draw_thick_segment(draw, neck, (neck[0] + 42 * s * direction, neck[1] - 4 * s + arm_bob), max(2, int(7 * s)), col)
    draw_thick_segment(draw, neck, (neck[0] + 34 * s * direction, neck[1] + 10 * s - arm_bob), max(2, int(7 * s)), col)
    # Head
    draw.ellipse([head[0] - head_r, head[1] - head_r, head[0] + head_r, head[1] + head_r], fill=col)
    # Glowing green eyes
    ex = head[0] + 7 * s * direction
    ey = head[1] - 2 * s
    if img.mode == "RGBA" and glow_alpha > 0:
        add_radial_glow(img, ex, ey, max(8, 16 * s), ZOMBIE_GREEN, glow_alpha)
    draw = ImageDraw.Draw(img)
    draw.ellipse([ex - 3.5 * s, ey - 3.5 * s, ex + 3.5 * s, ey + 3.5 * s], fill=ZOMBIE_GREEN)


def draw_burning_skyline(img: Image.Image, scroll_x: float, t: float, ground_y: int, bw_mode: bool = False):
    """Draws distant burning city skyline with atmospheric fog & rim glow."""
    draw = ImageDraw.Draw(img)
    # Sky gradient
    if bw_mode:
        arr = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)
        y_frac = np.linspace(0.0, 1.0, HEIGHT)[:, None]
        val = (8 + 26 * (y_frac ** 1.4)).astype(np.uint8)
        arr[:, :, 0] = val
        arr[:, :, 1] = val
        arr[:, :, 2] = (val * 1.06).clip(0, 255).astype(np.uint8)
        arr[:, :, 3] = 255
        img.paste(Image.fromarray(arr, "RGBA"), (0, 0))
    else:
        arr = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)
        y_frac = np.linspace(0.0, 1.0, HEIGHT)[:, None]
        horizon = np.exp(-((y_frac - 0.56) ** 2) / 0.045)
        flicker = 0.90 + 0.10 * math.sin(t * 7.5)
        r = (14 + 145 * horizon * flicker).clip(0, 255).astype(np.uint8)
        g = (16 + 48 * horizon * flicker).clip(0, 255).astype(np.uint8)
        b = (22 + 24 * horizon).clip(0, 255).astype(np.uint8)
        arr[:, :, 0] = r
        arr[:, :, 1] = g
        arr[:, :, 2] = b
        arr[:, :, 3] = 255
        img.paste(Image.fromarray(arr, "RGBA"), (0, 0))

        # Distant glowing fire plumes
        for fx in [120, 390, 610]:
            px = (fx - scroll_x * 0.08) % (WIDTH + 200) - 100
            add_radial_glow(img, px, ground_y - 160, 140 + 18 * math.sin(t * 6 + fx), FIRE_ORANGE, 0.30 * flicker)

    # Far buildings
    rng_b = random.Random(101)
    bx = -int(scroll_x * 0.22) % 900 - 200
    draw = ImageDraw.Draw(img)
    for i in range(18):
        bw = rng_b.randint(60, 120)
        bh = rng_b.randint(150, 390)
        x0 = bx + i * 78
        if x0 > WIDTH + 120:
            x0 -= 1404
        col = (18, 20, 24) if not bw_mode else (14, 14, 16)
        draw.rectangle([x0, ground_y - bh, x0 + bw, ground_y], fill=col)
        # Sparse lit windows
        for wy in range(ground_y - bh + 22, ground_y - 40, 26):
            for wx in range(x0 + 12, x0 + bw - 16, 22):
                if (i * 17 + wx * 3 + wy) % 13 == 0:
                    wcol = (190, 190, 200) if bw_mode else (255, 132, 60)
                    draw.rectangle([wx, wy, wx + 8, wy + 12], fill=wcol)

    # Mid buildings closer
    rng_m = random.Random(202)
    mx = -int(scroll_x * 0.45) % 1000 - 200
    for i in range(14):
        bw = rng_m.randint(85, 155)
        bh = rng_m.randint(110, 270)
        x0 = mx + i * 102
        if x0 > WIDTH + 160:
            x0 -= 1428
        draw.rectangle([x0, ground_y - bh, x0 + bw, ground_y], fill=(10, 11, 14))
        # Subtle rim edge
        rim_c = (70, 72, 78) if bw_mode else (120, 52, 34)
        draw.line([(x0, ground_y - bh), (x0 + bw, ground_y - bh)], fill=rim_c, width=2)


def draw_fog_band(img: Image.Image, y_center: int, height: int, alpha: int, t: float, speed: float = 40.0):
    fog = Image.new("RGBA", (WIDTH, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(fog)
    for i in range(7):
        cx = int(((i * 190 + t * speed) % (WIDTH + 340)) - 170)
        cy = height // 2 + int(math.sin(t + i) * 14)
        rx = 160 + (i % 3) * 45
        ry = int(height * 0.48)
        d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(195, 200, 208, alpha))
    fog = fog.filter(ImageFilter.GaussianBlur(radius=22))
    img.alpha_composite(fog, dest=(0, y_center - height // 2))


def draw_wooden_barricade(img: Image.Image, x: float, ground_y: int):
    draw = ImageDraw.Draw(img)
    bx = int(x)
    # Vertical support posts
    for ox in (0, 68):
        draw.rectangle([bx + ox, ground_y - 125, bx + ox + 14, ground_y], fill=WOOD_DARK, outline=INK_BLACK, width=3)
    # Diagonal brace
    draw.line([(bx + 4, ground_y - 12), (bx + 82, ground_y - 118)], fill=WOOD_MID, width=14)
    draw.line([(bx + 4, ground_y - 12), (bx + 82, ground_y - 118)], fill=INK_BLACK, width=2)
    # Horizontal nailed planks
    for py, tilt in [(ground_y - 110, -4), (ground_y - 76, 3), (ground_y - 42, -2)]:
        pts = [
            (bx - 16, py + tilt),
            (bx + 98, py - tilt),
            (bx + 98, py + 22 - tilt),
            (bx - 16, py + 22 + tilt),
        ]
        draw.polygon(pts, fill=WOOD_LIGHT, outline=INK_BLACK)
        # Nails
        draw.ellipse([bx + 4, py + 8 + tilt, bx + 9, py + 13 + tilt], fill=(30, 30, 35))
        draw.ellipse([bx + 72, py + 8 - tilt, bx + 77, py + 13 - tilt], fill=(30, 30, 35))


def draw_caption(img: Image.Image, text: str, y: int = 1045, font=None, accent_color=None):
    """Bold comic-style subtitle pill for vertical 9:16 readability."""
    if not text:
        return
    if font is None:
        font = FONT_SUB
    draw = ImageDraw.Draw(img)
    lines = text.split("\n")
    line_h = font.size + 10
    total_h = len(lines) * line_h + 24
    max_w = 0
    max_allowed = WIDTH - 96
    for ln in lines:
        bb = draw.textbbox((0, 0), ln, font=font)
        max_w = max(max_w, bb[2] - bb[0])
    if max_w > max_allowed:
        scale_f = max_allowed / max_w
        new_sz = max(18, int(font.size * scale_f))
        font = load_font(FONT_BOLD_PATH, new_sz)
        line_h = font.size + 10
        total_h = len(lines) * line_h + 24
        max_w = max(draw.textbbox((0, 0), ln, font=font)[2] - draw.textbbox((0, 0), ln, font=font)[0] for ln in lines)
    box_w = min(WIDTH - 48, max_w + 48)
    x0 = (WIDTH - box_w) // 2
    y0 = y - total_h // 2

    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.rounded_rectangle([x0, y0, x0 + box_w, y0 + total_h], radius=16, fill=(8, 8, 12, 188), outline=(255, 255, 255, 65), width=2)
    img.alpha_composite(overlay)

    draw = ImageDraw.Draw(img)
    for i, ln in enumerate(lines):
        bb = draw.textbbox((0, 0), ln, font=font)
        tw = bb[2] - bb[0]
        tx = (WIDTH - tw) // 2
        ty = y0 + 12 + i * line_h
        col = accent_color if (accent_color and i == len(lines) - 1) else (255, 255, 255)
        # Bold black outline
        for dx, dy in [(-2, 0), (2, 0), (0, -2), (0, 2)]:
            draw.text((tx + dx, ty + dy), ln, font=font, fill=(0, 0, 0))
        draw.text((tx, ty), ln, font=font, fill=col)


# ---------------------------------------------------------------------------
# Scene Renderers
# ---------------------------------------------------------------------------
def render_character_sheet(t: float) -> Image.Image:
    """Clean minimalist 2D stick figure character design sheet (front & side view)."""
    img = Image.new("RGBA", (WIDTH, HEIGHT), (*OFF_WHITE, 255))
    draw = ImageDraw.Draw(img)

    # Subtle comic frame border
    draw.rectangle([28, 36, WIDTH - 28, HEIGHT - 36], outline=INK_BLACK, width=5)
    draw.rectangle([38, 46, WIDTH - 38, HEIGHT - 46], outline=INK_BLACK, width=2)

    # Header bar
    draw.rectangle([38, 46, WIDTH - 38, 126], fill=INK_BLACK)
    title = "CHARACTER DESIGN SHEET"
    bb = draw.textbbox((0, 0), title, font=FONT_TITLE)
    draw.text(((WIDTH - (bb[2] - bb[0])) // 2, 66), title, font=FONT_TITLE, fill=OFF_WHITE)

    # Horizontal divider line
    draw.line([(68, 220), (WIDTH - 68, 220)], fill=(190, 186, 178), width=2)
    draw.text((70, 175), "SUBJECT: SURVIVOR #01", font=FONT_LABEL, fill=INK_BLACK)
    draw.text((WIDTH - 230, 175), "STATUS: DAY 1", font=FONT_LABEL, fill=SCARF_RED)

    # Ground line
    gy = 835
    draw.line([(70, gy), (WIDTH - 70, gy)], fill=INK_BLACK, width=4)

    # Front & Side views
    draw_stick_hero(img, hip=(225, gy - 148), scale=1.95, pose="front", t=t)
    draw_stick_hero(img, hip=(495, gy - 148), scale=1.95, pose="side_idle", t=t, wind=0.55)

    draw = ImageDraw.Draw(img)
    draw.text((152, gy + 20), "FRONT VIEW", font=FONT_LABEL, fill=INK_BLACK)
    draw.text((430, gy + 20), "SIDE VIEW", font=FONT_LABEL, fill=INK_BLACK)

    # Color swatches
    swatches = [(INK_BLACK, "INK"), (SCARF_RED, "SCARF"), (PACK_GRAY, "PACK"), (EYE_WHITE, "EYES")]
    sx = 105
    for col, lbl in swatches:
        draw.rectangle([sx, 910, sx + 88, 954], fill=col, outline=INK_BLACK, width=3)
        draw.text((sx + 10, 962), lbl, font=FONT_LABEL, fill=INK_BLACK)
        sx += 135

    # Bottom hook caption
    draw_caption(img, "HARI KE-1 DI KOTA INI...", y=1100, font=FONT_SUB, accent_color=SCARF_RED)
    return img


def render_scene1_hook(t: float) -> Image.Image:
    """Rooftop night intro with burning skyline rim light & flickering street lamp."""
    img = Image.new("RGBA", (WIDTH, HEIGHT), (12, 14, 18, 255))
    local_t = t - T_SHEET_END
    ground_y = 890
    scroll = local_t * 210.0

    draw_burning_skyline(img, scroll, t, ground_y, bw_mode=False)

    # Flickering rooftop street lamp
    lamp_x = (540 - scroll * 0.85) % (WIDTH + 220) - 80
    draw = ImageDraw.Draw(img)
    draw.line([(lamp_x, ground_y), (lamp_x, ground_y - 310)], fill=(20, 22, 26), width=9)
    draw.line([(lamp_x, ground_y - 310), (lamp_x - 36, ground_y - 300)], fill=(20, 22, 26), width=7)
    flicker = 1.0 if math.sin(t * 29.0) > -0.65 else 0.15
    add_radial_glow(img, lamp_x - 36, ground_y - 294, 150, (255, 210, 140), 0.34 * flicker)

    # Fog layers
    draw_fog_band(img, ground_y - 120, 160, 28, t, speed=55)

    # Rooftop floor & parapet
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, ground_y, WIDTH, HEIGHT], fill=(10, 11, 14))
    draw.line([(0, ground_y), (WIDTH, ground_y)], fill=(120, 56, 36), width=4)

    # Hero sprinting right
    phase = local_t * 13.0
    bob = abs(math.sin(phase)) * 11
    draw_stick_hero(img, hip=(310, ground_y - 118 - bob), scale=1.55, pose="run", phase=phase, t=t, wind=1.1, rim_color=(255, 110, 62))

    # Fog in front
    draw_fog_band(img, ground_y + 10, 120, 22, t, speed=95)

    # Subtitle
    if t < 2.9:
        draw_caption(img, "Hari ke-1 di kota ini.", y=1060)
    else:
        draw_caption(img, "Kalau aku salah langkah satu detik saja,\nsemuanya berakhir.", y=1060)
    return img


def render_scene2_konflik(t: float) -> Image.Image:
    """Fast side-tracking sprint -> wooden barricade -> door burst + green-eyed zombie swarm."""
    img = Image.new("RGBA", (WIDTH, HEIGHT), (10, 12, 16, 255))
    local_t = t - T_S1_END
    ground_y = 890
    burst_time = 7.55  # global seconds
    is_burst = t >= burst_time

    # Camera shake when stairwell door bursts open
    shake_x = shake_y = 0
    if is_burst:
        decay = max(0.0, 1.0 - (t - burst_time) / 1.1)
        shake_x = int(math.sin(t * 78.0) * 18 * decay)
        shake_y = int(math.cos(t * 64.0) * 14 * decay)

    # Scroll slows and stops once hero ducks at barricade
    if t < 7.25:
        scroll = (T_S1_END - T_SHEET_END) * 210.0 + local_t * 360.0
    else:
        scroll = (T_S1_END - T_SHEET_END) * 210.0 + (7.25 - T_S1_END) * 360.0 + (t - 7.25) * 45.0

    draw_burning_skyline(img, scroll, t, ground_y, bw_mode=False)

    # Rooftop stairwell structure on left (rolls into frame)
    door_x = 110 if t >= 7.0 else -180 + (t - T_S1_END) * 105
    draw = ImageDraw.Draw(img)
    if door_x > -200:
        bx0 = int(door_x - 130)
        draw.rectangle([bx0, ground_y - 260, bx0 + 170, ground_y], fill=(22, 24, 28), outline=INK_BLACK, width=4)
        # Stairwell doorway
        d_x0 = int(door_x - 30)
        if not is_burst:
            draw.rectangle([d_x0, ground_y - 175, d_x0 + 68, ground_y], fill=(52, 56, 62), outline=INK_BLACK, width=4)
        else:
            # Dark blown-open stairwell + eerie green backlight
            draw.rectangle([d_x0, ground_y - 175, d_x0 + 68, ground_y], fill=(8, 18, 10), outline=INK_BLACK, width=4)
            add_radial_glow(img, d_x0 + 34, ground_y - 88, 150, ZOMBIE_GREEN, 0.25)
            # Flying door panel + wood splinters
            dt = t - burst_time
            fx = d_x0 + 65 + dt * 210
            fy = ground_y - 110 - dt * 65 + 160 * dt * dt
            draw = ImageDraw.Draw(img)
            draw.rectangle([fx, fy, fx + 54, fy + 115], fill=(64, 68, 74), outline=INK_BLACK, width=3)
            rng_sp = random.Random(7)
            for k in range(18):
                ang = rng_sp.uniform(-0.8, 0.5)
                spd = rng_sp.uniform(180, 460)
                sx = d_x0 + 45 + math.cos(ang) * spd * dt
                sy = ground_y - 95 + math.sin(ang) * spd * dt + 220 * dt * dt
                draw.line([(sx, sy), (sx + 16, sy - 6)], fill=WOOD_LIGHT if k % 2 else (190, 195, 200), width=4)

    draw_fog_band(img, ground_y - 110, 165, 30, t, speed=68)

    # Rooftop floor
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, ground_y, WIDTH, HEIGHT], fill=(10, 11, 14))
    draw.line([(0, ground_y), (WIDTH, ground_y)], fill=(125, 58, 38), width=4)

    # Wooden barricade approaching from right
    barricade_x = 525 if t >= 7.15 else 920 - (t - T_S1_END) * 145
    draw_wooden_barricade(img, barricade_x, ground_y)

    # Zombies bursting out behind!
    if is_burst:
        dt = t - burst_time
        for zi in range(11):
            delay = zi * 0.08
            if dt > delay:
                zt = dt - delay
                zx = door_x + 15 + zt * (120 + (zi % 4) * 32)
                zy = ground_y - 82 - (zi % 3) * 10
                zscale = 1.0 + (zi % 3) * 0.14
                draw_zombie(img, (zx, zy), scale=zscale, phase=t * 10 + zi * 1.3, direction=1.0, glow_alpha=0.7)

    # Hero pose: run -> glance back in panic -> duck behind barricade
    look_back = 6.2 <= t < 7.25
    if t < 7.35:
        phase = t * 14.5
        bob = abs(math.sin(phase)) * 12
        hero_x = 300 + (t - T_S1_END) * 48
        draw_stick_hero(
            img,
            hip=(hero_x, ground_y - 116 - bob),
            scale=1.52,
            pose="run",
            phase=phase,
            t=t,
            wind=1.25,
            look_back=look_back,
            rim_color=(255, 115, 65),
        )
    else:
        draw_stick_hero(
            img,
            hip=(barricade_x - 32, ground_y - 68),
            scale=1.42,
            pose="duck",
            t=t,
            wind=1.35,
            rim_color=(255, 115, 65),
        )

    # Re-draw front plank slightly overlapping crouched hero for depth
    if t >= 7.35:
        draw_wooden_barricade(img, barricade_x + 12, ground_y)

    # Apply camera shake via offset crop
    if shake_x != 0 or shake_y != 0:
        canvas = Image.new("RGBA", (WIDTH, HEIGHT), (8, 8, 10, 255))
        canvas.alpha_composite(img, dest=(shake_x, shake_y))
        img = canvas

    # Subtitles
    if t < 7.55:
        draw_caption(img, "Mereka tidak tidur, tidak lelah,\ndan jumlahnya terus bertambah.", y=1060)
    else:
        draw_caption(img, "Satu-satunya jalan keluar\nada di atap gedung seberang.", y=1060)
    return img


def render_scene3_cliffhanger(t: float) -> Image.Image:
    """High-contrast B&W with selective red scarf + green zombie eyes, rain, helicopter spotlight & zoom-out."""
    local_t = t - T_S2_END
    dur = T_TOTAL - T_S2_END

    # Slow motion feel in the final 1.5s
    if local_t > dur - 1.5:
        eff_t = T_S2_END + (dur - 1.5) + (local_t - (dur - 1.5)) * 0.32
    else:
        eff_t = t

    # Render slightly larger canvas for smooth dramatic zoom-out
    img = Image.new("RGBA", (WIDTH, HEIGHT), (8, 8, 10, 255))
    edge_y = 665
    edge_x = 465

    draw_burning_skyline(img, 320, eff_t, edge_y, bw_mode=True)

    # Crowded dark alley below packed with glowing green zombie eyes
    draw = ImageDraw.Draw(img)
    draw.rectangle([edge_x - 20, edge_y, WIDTH, HEIGHT], fill=(6, 6, 8))
    rng_z = random.Random(404)
    for i in range(42):
        zx = rng_z.randint(edge_x + 15, WIDTH - 15)
        zy = rng_z.randint(edge_y + 135, HEIGHT - 150)
        sc = 0.45 + (zy - edge_y) / 1400.0
        shuf = math.sin(eff_t * 3.5 + i) * 3.0
        draw_zombie(img, (zx + shuf, zy), scale=sc, phase=eff_t * 4.5 + i, direction=-1.0 if i % 2 else 1.0, glow_alpha=0.55)

    # Rooftop ledge (high contrast black concrete with crisp white rim highlight)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, edge_y, edge_x, HEIGHT], fill=(12, 12, 14))
    draw.line([(0, edge_y), (edge_x, edge_y)], fill=(235, 235, 240), width=5)
    draw.line([(edge_x, edge_y), (edge_x, HEIGHT)], fill=(180, 180, 190), width=4)

    # Shadowy helicopter hovering high above
    heli_x = 520 - math.sin(local_t * 0.45) * 65
    heli_y = 148 + math.sin(eff_t * 2.2) * 8
    draw.ellipse([heli_x - 52, heli_y - 16, heli_x + 48, heli_y + 20], fill=(18, 18, 22), outline=(90, 90, 98), width=2)
    draw.line([(heli_x + 44, heli_y), (heli_x + 108, heli_y - 6)], fill=(18, 18, 22), width=10)
    # Spinning rotor blade blur
    rotor_w = 115 + math.sin(eff_t * 58.0) * 18
    draw.line([(heli_x - rotor_w, heli_y - 24), (heli_x + rotor_w, heli_y - 24)], fill=(200, 200, 210), width=4)

    # Sweeping stark white spotlight beam cutting through dark rain and fog
    sweep = math.sin(min(1.0, local_t / 4.2) * math.pi * 0.5)
    beam_target_x = edge_x - 190 + sweep * 125
    beam_overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    bd = ImageDraw.Draw(beam_overlay)
    bd.polygon(
        [
            (heli_x - 16, heli_y + 16),
            (heli_x + 6, heli_y + 16),
            (beam_target_x + 135, edge_y + 18),
            (beam_target_x - 145, edge_y + 18),
        ],
        fill=(255, 255, 255, 78),
    )
    beam_overlay = beam_overlay.filter(ImageFilter.GaussianBlur(radius=14))
    img.alpha_composite(beam_overlay)

    # Hero standing frozen at the edge, red scarf fluttering violently
    # Head tilts slowly up toward the helicopter spotlight in final 3 seconds
    head_tilt = float(np.clip((local_t - 4.2) / 3.2, 0.0, 1.0))
    draw_stick_hero(
        img,
        hip=(edge_x - 62, edge_y - 122),
        scale=1.62,
        pose="side_idle",
        t=eff_t,
        wind=2.1,
        head_tilt_up=head_tilt,
        rim_color=(245, 245, 250),
        outline_on_black=True,
    )

    # Heavy diagonal rain streaks
    rain_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    rd = ImageDraw.Draw(rain_layer)
    rng_r = random.Random(int(eff_t * 18))
    for _ in range(95):
        rx = rng_r.randint(-40, WIDTH + 40)
        ry = rng_r.randint(-40, HEIGHT + 40)
        rlen = rng_r.randint(28, 62)
        rd.line([(rx, ry), (rx - int(rlen * 0.34), ry + rlen)], fill=(235, 240, 250, 115), width=2)
    img.alpha_composite(rain_layer)

    draw_fog_band(img, edge_y + 30, 175, 26, eff_t, speed=110)

    # Dramatic zoom-out pulling back from rooftop edge
    zoom_prog = min(1.0, local_t / dur)
    zoom = 1.24 - 0.24 * (1.0 - (1.0 - zoom_prog) ** 2.2)
    crop_w = int(WIDTH / zoom)
    crop_h = int(HEIGHT / zoom)
    cx = int(edge_x - 60 + (WIDTH // 2 - (edge_x - 60)) * zoom_prog)
    cy = int(edge_y - 110 + (HEIGHT // 2 - (edge_y - 110)) * zoom_prog)
    x0 = max(0, min(WIDTH - crop_w, cx - crop_w // 2))
    y0 = max(0, min(HEIGHT - crop_h, cy - crop_h // 2))
    img = img.crop((x0, y0, x0 + crop_w, y0 + crop_h)).resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)

    # Subtitles & cliffhanger CTA
    if local_t < 2.9:
        draw_caption(img, "Tapi waktu aku sampai di tepi atap...", y=1060)
    elif local_t < 5.0:
        draw_caption(img, "Suara baling-baling itu muncul.", y=1060)
    elif local_t < 7.2:
        draw_caption(img, "Menurut kalian,\naku harus LOMPAT atau LARI?", y=1060, accent_color=SCARF_RED)
    else:
        draw_caption(img, "TUNGGU PART 2!", y=1050, font=FONT_BADGE, accent_color=SCARF_RED)

    # Subtle fade to black on the very last 0.6s
    if local_t > dur - 0.6:
        fade = int(255 * ((local_t - (dur - 0.6)) / 0.6))
        black = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, min(255, fade)))
        img.alpha_composite(black)

    return img


# ---------------------------------------------------------------------------
# Main Render Pipeline
# ---------------------------------------------------------------------------
def main():
    INTER_DIR.mkdir(parents=True, exist_ok=True)
    BASE_DIR.mkdir(parents=True, exist_ok=True)

    print("Building mixed cinematic audio track...")
    build_mixed_audio()

    print(f"Rendering {TOTAL_FRAMES} frames ({WIDTH}x{HEIGHT} @ {FPS}fps)...")
    import cv2

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(RAW_VIDEO), fourcc, FPS, (WIDTH, HEIGHT))

    for f_idx in range(TOTAL_FRAMES):
        t = f_idx / FPS
        if t < T_SHEET_END:
            frame_rgba = render_character_sheet(t)
        elif t < T_S1_END:
            frame_rgba = render_scene1_hook(t)
        elif t < T_S2_END:
            frame_rgba = render_scene2_konflik(t)
        else:
            frame_rgba = render_scene3_cliffhanger(t)

        # Quick white comic flash at whip-cuts
        for cut_t in (T_SHEET_END, T_S1_END, T_S2_END):
            if abs(t - cut_t) < 0.055:
                flash = Image.new("RGBA", (WIDTH, HEIGHT), (255, 255, 255, 195))
                frame_rgba.alpha_composite(flash)

        rgb = np.array(frame_rgba.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        writer.write(bgr)

        if (f_idx + 1) % 96 == 0 or f_idx == TOTAL_FRAMES - 1:
            print(f"  Rendered {f_idx + 1}/{TOTAL_FRAMES} frames ({t:.2f}s)")

    writer.release()

    print("Muxing H.264 MP4 with AAC audio via FFmpeg...")
    cmd = [
        "ffmpeg", "-y",
        "-i", str(RAW_VIDEO),
        "-i", str(MIX_AUDIO),
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        str(OUT_VIDEO),
    ]
    subprocess.run(cmd, check=True)
    print(f"Done! Output video saved to: {OUT_VIDEO}")


if __name__ == "__main__":
    main()
