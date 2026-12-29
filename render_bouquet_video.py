"""Exact frame-by-frame recreation of the golden-peach butterfly bouquet reference video.

Reuses all procedural geometry, mathematical formulas, shading, ASCII atlas, bloom,
and palette directly from butterfly_blossoms.py (kept unmodified).
"""

from __future__ import annotations

import argparse
import glob
import math
import multiprocessing as mp
import os
import re
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import cv2
import imageio_ffmpeg
import numpy as np
import pygame

import butterfly_blossoms as bb

# ---------------------------------------------------------------------------
# Output & layout constants measured directly from the reference video
# ---------------------------------------------------------------------------
OUT_W, OUT_H = 720, 1280
FPS = 30.0
TOTAL_FRAMES = 450

# Top bouquet viewport rendered at 1080x1176 (1.5x) and downscaled to 720x784
TOP_RENDER_W, TOP_RENDER_H = 1080, 1176
TOP_OUT_W, TOP_OUT_H = 720, 784
BOT_OUT_H = OUT_H - TOP_OUT_H  # 496

# Star-aligned camera parameters (32/32 stars within 3.5 px)
REF_VIEW_WIDTH = 1.31875
REF_CAMERA_CENTER = (346.68, 665.30)

# Bottom panel colors & metrics (measured from reference frames)
PANEL_BG = (3, 3, 3)
HUD_TEXT = "BouquetFromKaBi.deV"
HUD_COLOR = (238, 238, 238)
LINE_NUM_COLOR = (85, 84, 91)
CODE_DEFAULT = (205, 205, 207)
CODE_KEYWORD = (208, 128, 146)
CODE_TYPE = (160, 198, 194)
CODE_NUMBER = (218, 186, 146)
CODE_FUNC = (168, 192, 224)
CURSOR_COLOR = (255, 255, 255)

KEYWORDS = {
    "def", "for", "in", "if", "return", "continue", "and", "or", "not",
    "else", "elif", "lambda", "with", "as", "from", "import", "class",
}
TYPE_NAMES = {"int", "float", "bool", "None", "Wings", "np", "ndarray"}

# Visual wrapped lines matching the exact reference code pane (f=0..449)
# Format: (line_number_or_None, text_line)
PRE_LINES = [
    ("399", "    t = np.linspace(0, 1, math.ceil(1.9 * scale) + 8, dtype=np.float32)"),
    ("400", "    r = np.linspace(0.02, 1, math.ceil(1.35 * scale) + 5,"),
    ("",    "        dtype=np.float32)[:, None]"),
    ("401", "    root = np.array([0.02, 0.02], np.float32)"),
    ("402", "    outline = spline(rows, t) - root"),
    ("403", "    reach = np.linalg.norm(outline, axis=1)"),
    ("404", "    scallop = 1 - 0.028 * np.abs(np.sin(math.pi * len(veins) * t)) *"),
    ("",    "        smoothstep(0.1, 0.3, t)"),
    ("405", "    place = root + r[..., None] * (outline * scallop[:, None])[None]"),
    ("406", "    span = np.linalg.norm(np.gradient(outline, axis=0), axis=1) / (t[1] -"),
    ("",    "        t[0])"),
    ("407", "    thin = VEIN_WIDTH / self.size"),
    ("408", "    line = np.zeros((len(r), len(t)), np.float32)"),
    ("409", "    for spot in veins:"),
    ("410", "        curve = spot + 0.035 * np.sin(math.pi * r)"),
    ("411", "        line = np.maximum(line, np.exp(-((t - curve) * r * span / thin)"),
    ("",    "            ** 2) * smoothstep(0.04, 0.20, r))"),
    ("412", "    cell = 0.52 + 0.05 * np.sin(3 * math.pi * t)"),
    ("413", "    line = np.maximum(line, 0.8 * np.exp(-((r - cell) * reach / thin) **"),
    ("",    "        2) * (np.abs(t - 0.5) < 0.40))"),
]

# Exactly 60 visual lines typed from f=0 to f=449 (7.5 frames / visual line)
TYPED_LINES = [
    ("414", "    rim = np.exp(-((1 - r) * reach / (1.5 * thin)) ** 2)"),
    ("415", "    band = smoothstep(0.70, 0.84, r) * (1 - smoothstep(0.90, 0.96, r))"),
    ("416", "    spots = np.exp(-((r - 0.87) * reach / (2.2 * thin)) ** 2) *"),
    ("",    "        np.clip(np.sin(math.pi * (len(veins) + 1) * t), 0, 1) ** 4"),
    ("417", "    bright = 0.48 + 0.85 * line + 0.70 * rim - 0.20 * band + 0.55 * spots"),
    ("",    "        + 0.45 * np.exp(-(r / 0.28) ** 2)"),
    ("418", "    alpha = np.clip(WING_ALPHA + 0.40 * line + 0.45 * rim + 0.10 * band +"),
    ("",    "        0.25 * np.exp(-(r / 0.35) ** 2), 0, 0.95)"),
    ("419", "    share = np.broadcast_to(smoothstep(0.10, 0.85, r), line.shape)"),
    ("420", "    return tuple(part.reshape(math.prod(line.shape),"),
    ("",    "        -1).astype(np.float32) for part in (place, bright, alpha, share))"),
    ("",    ""),
    ("843", "def _spiral(self, index: int, left: float) -> np.ndarray:"),
    ("844", "    angle = self.swarm_angle[index] + self.swarm_way[index] * SWARM_TURNS"),
    ("",    "        * left"),
    ("845", "    reach = self.swarm_reach[index] * left ** 0.8 * (1 - 0.35 * left)"),
    ("846", "    lift = self.swarm_drop[index] * left ** 1.25 + 0.18 * reach *"),
    ("",    "        math.sin(angle)"),
    ("847", "    return self.place[index] + np.array([reach * math.cos(angle), lift,"),
    ("",    "        0.5 * reach * math.sin(angle)])"),
    ("",    ""),
    ("823", "def _swarm(self, seconds: float) -> int:"),
    ("824", "    aloft = 0"),
    ("825", "    for i in np.argsort(-self.land):"),
    ("826", "        left = (self.land[i] - seconds) / SWARM_SECONDS"),
    ("827", "        fade = float((1 - smoothstep(0.0, 0.16, -left)) * (1 -"),
    ("",    "            smoothstep(1.0, 1.35, left)))"),
    ("828", "        if fade <= 0.01:"),
    ("829", "            continue"),
    ("830", "        aloft += left > 0"),
    ("831", "        left = max(left, 0.0)"),
    ("832", "        spot, ahead = self._spiral(i, left), self._spiral(i, max(left -"),
    ("",    "            0.03, 0.0))"),
    ("833", "        away = float(smoothstep(0.0, 0.15, left))"),
    ("834", "        head = unit(unit(ahead - spot + (0, -1e-3, 0)) * away +"),
    ("",    "            np.array([0.2, -0.95, 0.2]) * (1 - away))"),
    ("835", "        up = unit(np.array([0.5 * self.swarm_way[i] - 0.3 * head[0],"),
    ("",    "            -0.45, 0.75]))"),
    ("836", "        spread = 0.15 + (0.75 + 0.62 * math.sin(TAU * (self.swarm_rate[i]"),
    ("",    "            * seconds + self.swarm_phase[i]))) * (0.25 + 0.75 * away)"),
    ("837", "        self._butterfly(self.little, spot, head, up, spread, fade,"),
    ("",    "            SWARM_LIGHT, 0.9, spot[2] > -20, self.swarm_size[i])"),
    ("838", "        for step in range(1, 5):"),
    ("839", "            behind = self._spiral(i, left + 0.035 * step)[:2] + 4 *"),
    ("",    "                self.trail_seed[(7 * i + step) % TRAIL, :2]"),
    ("840", "            self._dot(behind, 1.3, 0.9 * fade * away * (1 - step / 5),"),
    ("",    "                tone(DUST_COLOR), True)"),
    ("841", "    return aloft"),
    ("",    ""),
    ("768", "def _butterfly(self, wings: Wings, place, head, up, spread: float, fade:"),
    ("",    "    float, light: float, tint: float, front: bool, size: float) -> None:"),
    ("769", "    up = unit(up - head * float(np.dot(up, head)))"),
    ("770", "    side = np.cross(head, up)"),
    ("771", "    pair = []"),
    ("772", "    for hand in (-1, 1):"),
    ("773", "        out = math.cos(spread) * up + hand * math.sin(spread) * side"),
    ("774", "        pair.append((float(out[2]), out, hand * math.cos(spread) * side -"),
    ("",    "            math.sin(spread) * up))"),
    ("775", "    pair.sort(key=lambda item: item[0])"),
    ("776", "    for number, (_, out, normal) in enumerate(pair):"),
]
ALL_LINES = PRE_LINES + TYPED_LINES

# ---------------------------------------------------------------------------
# Animation parameters calibrated against the reference video
# ---------------------------------------------------------------------------
SWARM_SECONDS = 2.05
SWARM_TURNS = 2.6 * bb.TAU

# Loop phase: f=120 (4.0s) -> 0.0, f=360 (12.0s) -> 4.5696 (~4.57!), f=450 (15.0s) -> TAU
LOOP_START = 4.0
LOOP_SECONDS = 11.0

# Butterfly #2's home perch (fitted against f=120-f=360 diff & exact TRAIL[9] neighborhood)
BFLY_HOMES = (
    ((203.0, 297.0, 60.0), 112, (0.30, -0.95, 0.10), (-0.96, -0.18, 0.20), 0.0, 0.200),
    ((508.0, 318.0, 70.0), 116, (-0.34, -0.92, 0.20), (0.90, -0.42, 0.10), 1.0, 0.737),
    ((593.0, 429.0, 47.2), 92, (-0.19, -0.97, 0.15), (0.85, -0.45, 0.20), 0.55, 0.220),
    ((98.0, 634.0, 60.0), 78, (0.22, -0.95, 0.10), (-0.94, -0.10, 0.30), 0.35, 0.713),
    ((612.0, 548.0, 70.0), 58, (-0.42, -0.88, 0.10), (0.86, -0.36, 0.30), 1.0, 0.563),
    ((66.0, 462.0, 20.0), 50, (0.55, -0.82, 0.10), (-0.80, -0.50, 0.30), 0.20, 0.397),
)

# Three sequential solo orbits: (bfly_idx, t_start, t_end, t_front_pi_2, omega)
FLIGHTS = (
    (1, 4.72, 8.18, 6.43, 1.85),    # TR1: leaves ~4.72s, right-front at 6.00s, returns ~8.18s
    (0, 7.48, 11.02, 9.57, 1.82),   # TL0: leaves ~7.48s, front ~9.57s, returns ~11.02s
    (2, 10.62, 14.00, 11.90, 1.91), # R-MID: leaves ~10.62s, exact (282.8,647.3,146.3) at 12.00s!
)

# Orbit ellipse (fitted to TRAIL[0..6] with std=0.0001 and Flights 1/2/3)
ORBIT_CX = 346.0
ORBIT_RX = 285.0
ORBIT_RZ = 150.0
ORBIT_Y0 = 496.0
ORBIT_RY = 165.0
ORBIT_YCOS = 18.0

TOKEN_RE = re.compile(r"\b\d+(?:\.\d+)?(?:e-?\d+)?\b|\b[A-Za-z_][A-Za-z0-9_]*\b|->|.")


# ---------------------------------------------------------------------------
# Code Pane Renderer
# ---------------------------------------------------------------------------
class CodePane:
    def __init__(self, width: int = OUT_W, height: int = BOT_OUT_H):
        self.width = width
        self.height = height
        hud_fp = pygame.font.match_font("lucidaconsole,dejavusansmono,consolas")
        code_fp = pygame.font.match_font("consolas,lucidaconsole,dejavusansmono")
        self.hud_font = pygame.font.Font(hud_fp, 19)
        self.code_font = pygame.font.Font(code_fp, 14)
        self.char_w = self.code_font.size("0")[0]
        self.line_pitch = 19.5
        self.ln_right_x = 70
        self.code_x = 86
        self.cursor_base_y = 439
        self.fade_top = 52
        self.fade_bot = 100
        # Pre-compute top fade alpha mask (row-wise multiplier in [0, 1])
        ys = np.arange(self.height, dtype=np.float32)
        fade = np.clip((ys - self.fade_top) / max(1.0, self.fade_bot - self.fade_top), 0.0, 1.0)
        self.fade_mask = (fade ** 0.85)[:, None, None]
        self.header_surf = self.hud_font.render(HUD_TEXT, True, HUD_COLOR, PANEL_BG)
        self.header_pos = (37, 16)
        self.lines_per_sec = 4.0  # 60 lines / 15.0 s
        self._line_cache: dict[tuple[str, str], pygame.Surface] = {}

    def _color_tokens(self, text: str) -> list[tuple[str, tuple[int, int, int]]]:
        tokens = []
        raw = TOKEN_RE.findall(text)
        prev_word = ""
        for idx, tok in enumerate(raw):
            if tok[0].isdigit():
                col = CODE_NUMBER
            elif tok == "->":
                col = CODE_DEFAULT
            elif tok in KEYWORDS:
                col = CODE_KEYWORD
            elif tok in TYPE_NAMES:
                col = CODE_TYPE
            elif tok[0].isalpha() or tok[0] == "_":
                if prev_word == "def":
                    col = CODE_FUNC
                elif tok.isupper() and len(tok) > 1:
                    col = CODE_DEFAULT
                else:
                    col = CODE_DEFAULT
            else:
                col = CODE_DEFAULT
            tokens.append((tok, col))
            if not tok.isspace():
                prev_word = tok
        return tokens

    def _render_line_surf(self, ln: str, text: str) -> pygame.Surface:
        key = (ln, text)
        if key in self._line_cache:
            return self._line_cache[key]
        h = self.code_font.get_linesize() + 2
        surf = pygame.Surface((self.width, h))
        surf.fill(PANEL_BG)
        if ln:
            ns = self.code_font.render(ln, True, LINE_NUM_COLOR, PANEL_BG)
            surf.blit(ns, (self.ln_right_x - ns.get_width(), 0))
        x = self.code_x
        for tok, col in self._color_tokens(text):
            ts = self.code_font.render(tok, True, col, PANEL_BG)
            surf.blit(ts, (x, 0))
            x += ts.get_width()
        self._line_cache[key] = surf
        return surf

    def render(self, frame_idx: int) -> np.ndarray:
        """Return RGB uint8 array of shape (BOT_OUT_H, OUT_W, 3)."""
        surf = pygame.Surface((self.width, self.height))
        surf.fill(PANEL_BG)

        # Progress through the 60 typed visual lines (exact: 7.5 frames per visual line)
        pos = frame_idx / 7.5
        cur_k = min(int(math.floor(pos)), len(TYPED_LINES) - 1)
        frac = min(1.0, max(0.0, pos - cur_k))

        cur_global = len(PRE_LINES) + cur_k
        cur_ln, cur_text = ALL_LINES[cur_global]
        indent = len(cur_text) - len(cur_text.lstrip(" "))
        # At frac == 0, cursor sits at column 0 (x=86) matching reference frame 0, 15, 30...
        if frame_idx >= TOTAL_FRAMES - 1:
            n_chars = len(cur_text)
            cursor_col = n_chars
        elif cur_text == "" or frac < 1e-6:
            n_chars = 0
            cursor_col = 0
        else:
            n_chars = indent + int(math.floor((len(cur_text) - indent) * frac))
            n_chars = min(len(cur_text), max(0, n_chars))
            cursor_col = n_chars

        # Smooth vertical scroll position matching measured cursor_y(f=0..7) = 1223 -> 1205
        scroll_y = self.cursor_base_y - frac * self.line_pitch
        for offset in range(-22, 1):
            g_idx = cur_global + offset
            if g_idx < 0:
                continue
            y = int(round(scroll_y + offset * self.line_pitch))
            if y < -24 or y > self.height:
                continue
            ln, text = ALL_LINES[g_idx]
            if offset == 0:
                shown = text[:n_chars]
                ls = self._render_line_surf(ln, shown)
                surf.blit(ls, (0, y))
                cx = self.code_x + cursor_col * self.char_w
                pygame.draw.rect(surf, CURSOR_COLOR, pygame.Rect(cx, y, 3, 14))
            else:
                ls = self._render_line_surf(ln, text)
                surf.blit(ls, (0, y))

        arr = pygame.surfarray.array3d(surf).transpose(1, 0, 2).astype(np.float32)
        # Apply top fade over code area only (below header bar)
        bg = np.array(PANEL_BG, np.float32)
        arr = bg + (arr - bg) * self.fade_mask
        # Clear header strip & draw crisp diamondart.dev text on top
        hdr_bottom = 46
        arr[:hdr_bottom, :] = bg
        hdr_arr = pygame.surfarray.array3d(self.header_surf).transpose(1, 0, 2)
        hx, hy = self.header_pos
        hh, hw = hdr_arr.shape[:2]
        arr[hy:hy + hh, hx:hx + hw] = hdr_arr
        return np.clip(arr + 0.5, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Animated Scene & Painter (reuses butterfly_blossoms.py geometry & math)
# ---------------------------------------------------------------------------
class AnimatedScene(bb.Scene):
    def __init__(self, width: int, height: int, view_width: float = REF_VIEW_WIDTH, camera_center: tuple[float, float] = REF_CAMERA_CENTER, fullscreen: bool = False):
        self._view_width = view_width
        self._camera_center = camera_center
        self._fullscreen = fullscreen
        # Override camera projection before super().__init__
        orig_vw, orig_cc = bb.VIEW_WIDTH, bb.CAMERA_CENTER
        bb.VIEW_WIDTH = view_width
        bb.CAMERA_CENTER = camera_center
        try:
            super().__init__(width, height)
        finally:
            bb.VIEW_WIDTH = orig_vw
            bb.CAMERA_CENTER = orig_cc

        self._init_animation_state()
        self._precompute_static_geometry()

    def _init_animation_state(self) -> None:
        rng = np.random.default_rng((bb.SEED, 77))
        n = len(bb.FLOWERS)
        # Landing times ordered bottom-center outward so blossoms emerge over t=1.45..2.80s
        flat = self.place[:, :2]
        dist = np.hypot((flat[:, 0] - bb.DOME_CENTER[0]) / 260.0, (flat[:, 1] - 580.0) / 310.0)
        order = (dist - dist.min()) / max(1e-6, dist.max() - dist.min())
        self.land = (1.42 + 1.38 * order + rng.uniform(-0.15, 0.15, n)).astype(np.float32)
        self.swarm_angle = rng.uniform(0, bb.TAU, n).astype(np.float32)
        self.swarm_way = rng.choice([-1.0, 1.0], n).astype(np.float32)
        self.swarm_reach = rng.uniform(90.0, 210.0, n).astype(np.float32)
        self.swarm_drop = rng.uniform(370.0, 620.0, n).astype(np.float32)
        self.swarm_rate = rng.uniform(3.2, 5.4, n).astype(np.float32)
        self.swarm_phase = rng.uniform(0, 1.0, n).astype(np.float32)
        self.swarm_size = rng.uniform(bb.SWARM_SIZE[0], bb.SWARM_SIZE[1], n).astype(np.float32)
        self.trail_seed = self.specks.astype(np.float32)

        # Record exact flower/ribbon ownership for sparkle gating (matching _build_sparkles RNG sequence!)
        sp_owner_rng = np.random.default_rng((bb.SEED, 5))
        self.sparkle_owner = []
        for number in range(bb.SPARKLES):
            if number % 3 == 2:
                si = int(sp_owner_rng.integers(2, len(bb.SHEETS)))
                sp_owner_rng.uniform(0.25, 1)
                sp_owner_rng.uniform(-0.9, 0.9)
                self.sparkle_owner.append(("ribbon", bb.SHEETS[si][3]))
            else:
                fi = int(sp_owner_rng.integers(len(bb.FLOWERS)))
                sp_owner_rng.uniform(0, bb.TAU)
                sp_owner_rng.uniform(0.6, 1.3)
                self.sparkle_owner.append(("flower", fi))

        # Twinkle parameters for stars (phase & rate matching measured 0.09..0.37 Hz)
        srng = np.random.default_rng((bb.SEED, 4))
        self.star_place = self._camera_center + srng.uniform(-0.5, 0.5, (bb.STARS, 2)) * (1.8 * bb.FRAME_WIDTH, 1.8 * bb.FRAME_WIDTH)
        share = srng.random(bb.STARS) ** 4
        self.star_base_light = bb.STAR_LIGHT[0] + (bb.STAR_LIGHT[1] - bb.STAR_LIGHT[0]) * share
        self.star_size = bb.STAR_SIZE[0] + (bb.STAR_SIZE[1] - bb.STAR_SIZE[0]) * share
        self.star_color = np.array([bb.tone(c) for c in bb.STAR_COLORS])[srng.integers(0, 3, bb.STARS)]
        self.star_phase = srng.random(bb.STARS)
        self.star_rate = np.random.default_rng((bb.SEED, 41)).uniform(0.08, 0.42, bb.STARS)

        # Rising golden dust parameters
        drng = np.random.default_rng((bb.SEED, 42))
        self.dust_base_x = self.place[drng.integers(0, n, bb.DUST), 0] + drng.normal(0, 34, bb.DUST)
        self.dust_base_y = self.place[drng.integers(0, n, bb.DUST), 1] + drng.normal(0, 34, bb.DUST)
        self.dust_drift_x = drng.uniform(-28, 28, bb.DUST)
        self.dust_rise_h = drng.uniform(*bb.DUST_RISE, bb.DUST)
        self.dust_phase = drng.random(bb.DUST)
        self.dust_speed = drng.uniform(0.14, 0.28, bb.DUST)

        # Sparkle twinkle rates
        sprng = np.random.default_rng((bb.SEED, 51))
        self.sparkle_phase = np.arccos(np.clip(2.0 * (self.sparkle_light ** (1.0 / bb.SPARKLE_SHARPNESS)) - 1.0, -1, 1)) / bb.TAU
        self.sparkle_rate = sprng.uniform(0.18, 0.45, bb.SPARKLES)

        # Per-anchor sway wind base angles (preserving exact rng sequence of _build_sway)
        swrng = np.random.default_rng((bb.SEED, 3))
        anchors = [(x, y, bb.SWAY, 0.0) for x, y, *_ in bb.FLOWERS]
        anchors += [(bb.KNOT[0], bb.KNOT[1], 0.0, 0.0)] * 4 + [
            (210, 700, 1.8, 0.0), (485, 730, 1.8, 0.0), (340, 860, 1.0, 0.0), (340, 980, 0.6, 0.0)
        ]
        anchors += [
            (250, 930, 0.6 * bb.TAIL_SWAY, -0.8), (325, 1040, bb.TAIL_SWAY, -1.2),
            (433, 960, 0.6 * bb.TAIL_SWAY, -1.0), (415, 1120, bb.TAIL_SWAY, -1.6),
        ]
        self.sway_anchors = np.array(anchors, np.float32)
        self.sway_jitter = swrng.uniform(-0.5, 0.5, len(anchors)).astype(np.float32)

        # Drifters kinematics: measured vy = 163.17 world/s, sinusoidal x-sway & tumble
        dfrng = np.random.default_rng((bb.SEED, 88))
        self.drifter_vy = 163.2
        self.drifter_sway_amp = dfrng.uniform(18.0, 38.0, len(bb.DRIFTERS))
        self.drifter_sway_w = dfrng.uniform(0.7, 1.3, len(bb.DRIFTERS))
        self.drifter_spin_w = dfrng.uniform(-0.9, 0.9, (len(bb.DRIFTERS), 3))

        # FREED butterfly launch kinematics (at t=12.00s they match bb.FREED exactly!)
        frng = np.random.default_rng((bb.SEED, 99))
        self.freed_vy = np.full(len(bb.FREED), -80.0, np.float32)
        self.freed_vx = np.array([(-18.0 if x < 346 else 18.0) + frng.uniform(-12, 12) for x, *_ in bb.FREED], np.float32)
        # Special pair #6 and #12 originating near (579, 307) at t=10.9s
        self.freed_vx[6] = 60.0
        self.freed_vx[12] = -14.0
        self.freed_flap_rate = frng.uniform(3.8, 5.2, len(bb.FREED))
        self.freed_flap_phase = frng.uniform(0, 1.0, len(bb.FREED))

        # Large butterfly wings built for BFLY_HOMES sizes
        self.large = [bb.Wings(item[1], self.density) for item in BFLY_HOMES]

        # Precompute stem curves resampled finely
        self.stem_t = np.linspace(0, 1, math.ceil(780 * self.density), dtype=np.float32)
        self.stem_lines = [bb.spline(line, self.stem_t) for line in self.stems]
        self.stem_radii = (bb.STEM_RADIUS * (1.15 - 0.42 * self.stem_t)).astype(np.float32)
        self.stem_colors = []
        for idx in range(len(self.stems)):
            grain = np.random.default_rng((bb.SEED, 300 + idx))
            col = bb.mix(bb.tone(bb.CUT_COLOR), bb.tone(bb.STEM_COLOR), bb.smoothstep(0.0, 0.04, self.stem_t)) * (0.62 + 0.45 * grain.random())
            self.stem_colors.append(col.astype(np.float32))

    def _precompute_static_geometry(self) -> None:
        """Flatten every blossom once and cache full-bloom shaded base buffer."""
        self.blossom_parts = []
        for idx, blossom in enumerate(self.blossoms):
            cloud = blossom.build(self.place[idx], self.axis[idx])
            self.blossom_parts.append(cloud.flatten(self))
        self.full_greens_part = self._greens().flatten(self)
        self._full_cache = None
        self._full_ribbon_cache = None
        # Precompute static sheet grids (xy + random twist) so ribbon only updates z & normal
        self.sheet_meta = []
        for number, (rows, depth, bulge, is_loop) in enumerate(bb.SHEETS):
            rng = np.random.default_rng((bb.SEED, 90 + number))
            u = np.linspace(0, 1, math.ceil((185 if is_loop else 470) * self.density) + 4, dtype=np.float32)
            v = np.linspace(-1, 1, math.ceil((140 if is_loop else 62) * self.density), dtype=np.float32)
            flat = bb.patch(rows, u, v)
            twist = rng.uniform(0, bb.TAU, 4).astype(np.float32)
            half = np.linalg.norm(flat[:, -1:] - flat[:, :1], axis=-1) / 2
            self.sheet_meta.append((flat, u, v, depth, bulge, is_loop, twist, half))

        # Precompute static knot cloud
        angle = np.linspace(0, math.pi, math.ceil(60 * self.density), dtype=np.float32)
        tall = np.linspace(-1, 1, math.ceil(54 * self.density), dtype=np.float32)[:, None]
        ring = np.sqrt(np.clip(1 - np.abs(tall) ** 2.6, 0, 1)) * (1 + 0.07 * np.sin(10 * tall + 1.6 * np.cos(angle)))
        wide, high, deep = bb.KNOT_SIZE
        kplace = np.stack([wide * ring * np.cos(angle), high * tall * np.ones_like(ring), deep * ring * np.sin(angle)], -1)
        kplace = (kplace + (bb.KNOT[0], bb.KNOT[1], bb.KNOT_DEPTH)).astype(np.float32)
        kc = bb.Cloud()
        kc.add(kplace, bb.surface_normals(kplace), bb.tone(bb.KNOT_COLOR), bb.ORGANZA_M, nook=1.6, thin=0.0)
        self.knot_flat = kc.flatten(self)

    def _compute_bend(self, flutter: float) -> np.ndarray:
        lean = flutter + self.sway_anchors[:, 3] - self.sway_jitter
        across = self.sway_anchors[:, 2] * (np.sin(lean) + 0.35 * np.sin(2 * lean + 0.8))
        wind = np.stack([across, 0.32 * self.sway_anchors[:, 2] * np.sin(2 * lean + 1.9)], -1).astype(np.float32)
        return (self.sway_weight @ wind) * self.k

    def _flutter_at(self, t: float) -> float:
        # Exact 11.0s loop phase: 0.0 at t=4.0s, 4.5696 (~4.57!) at t=12.0s, TAU at t=15.0s
        return bb.TAU * (t - LOOP_START) / LOOP_SECONDS

    def _run_at(self, t: float) -> float:
        # Two sweeps matching ribbon_kymo.png: ~4.4..6.9s and ~10.15..12.35s (0.836 at t=12.0s!)
        if t < 4.2:
            return -1.0
        if t < 7.6:
            return 0.41 * (t - 4.4)
        if t < 10.0:
            return -1.0
        return 0.836 + 0.45 * (t - 12.0)

    def _stem_cloud_grown(self, grow: float) -> bb.Cloud:
        """Grow stems outward from the knot (t=0.35) toward tips & feet with golden tip glow."""
        cloud = bb.Cloud()
        t_lo = 0.35 * (1.0 - grow)
        t_hi = 0.35 + 0.65 * grow
        if t_hi - t_lo < 0.01:
            return cloud
        for idx, line in enumerate(self.stem_lines):
            mask = (self.stem_t >= t_lo) & (self.stem_t <= t_hi)
            if mask.sum() < 4:
                continue
            seg_line = line[mask]
            seg_r = self.stem_radii[mask]
            seg_c = self.stem_colors[idx][mask].copy()
            # Bright golden-green growing tip while still extending
            if grow < 0.98:
                tt = self.stem_t[mask]
                tip_hi = np.exp(-((t_hi - tt) / 0.035) ** 2)
                tip_lo = np.exp(-((tt - t_lo) / 0.035) ** 2)
                tip = np.maximum(tip_hi, tip_lo)
                seg_c = bb.mix(seg_c, bb.tone((255, 224, 128)), tip * (1.0 - grow * 0.5))
            grain = np.random.default_rng((bb.SEED, 300 + idx))
            bb.add_tube(cloud, seg_line, seg_r, seg_c, self.density, grain)
        return cloud

    def _gather_at(self, t: float):
        """Return (shown, traits, kind, base_color, glow_coeff) for bouquet at time t."""
        stem_grow = float(bb.smoothstep(0.05, 1.40, t))
        all_bloomed = t >= float(self.land.max()) + 0.35 and stem_grow >= 0.999

        if all_bloomed and self._full_cache is not None:
            return self._full_cache

        parts = []
        for idx in range(len(self.blossoms)):
            prog = float(bb.smoothstep(self.land[idx] - 0.16, self.land[idx] + 0.28, t))
            if prog <= 0.01:
                continue
            if prog >= 0.999:
                parts.append(self.blossom_parts[idx])
            else:
                # Smooth blossom scale-open around flower center
                pixel, vals, kinds = self.blossom_parts[idx]
                c_pos = self.place[idx]
                cx, cy = c_pos[0] * self.k + self.shift[0], c_pos[1] * self.k + self.shift[1]
                py = (pixel // self.width).astype(np.float32)
                px = (pixel % self.width).astype(np.float32)
                # Expand outward from flower center using radial mask
                max_r = bb.FLOWERS[idx][2] * self.k * 1.45
                rad = np.hypot(px - cx, py - cy)
                keep = rad <= max_r * (prog ** 0.7)
                if keep.any():
                    v2 = vals[keep].copy()
                    v2[:, bb.ALBEDO] *= (0.7 + 0.3 * prog)
                    parts.append((pixel[keep], v2, kinds[keep]))

        if stem_grow >= 0.999:
            parts.append(self.full_greens_part)
        elif stem_grow > 0.01:
            sc = self._stem_cloud_grown(stem_grow)
            if sc.places:
                parts.append(sc.flatten(self))

        traits = np.zeros((self.width * self.height, bb.CHANNELS), np.float32)
        traits[:, bb.DEPTH] = bb.FAR
        kind = np.zeros(self.width * self.height, np.uint8)
        for pixel, values, kinds in parts:
            near = np.flatnonzero(values[:, bb.DEPTH] > traits[pixel, bb.DEPTH])
            traits[pixel[near]] = values[near]
            kind[pixel[near]] = kinds[near]
        depth = traits[:, bb.DEPTH].reshape(self.height, self.width)
        around = bb.soft_blur(np.maximum(depth, -90), max(1, round(bb.NOOK_RADIUS * self.k / 1.7))).ravel()
        shown = np.flatnonzero(kind)
        traits = traits[shown]
        traits[:, bb.NOOK] *= 1 - bb.NOOK_DARK * bb.smoothstep(0, bb.NOOK_DEPTH, around[shown] - traits[:, bb.DEPTH])

        # Precompute lighting terms independent of orbiting butterfly glow
        normal, albedo, nook = traits[:, bb.NORMAL], traits[:, bb.ALBEDO], traits[:, bb.NOOK]
        facing = normal @ self.light
        lit = np.clip((facing + bb.DIFFUSE_WRAP) / (1 + bb.DIFFUSE_WRAP), 0, 1) + bb.THIN_LIGHT * traits[:, bb.THIN] * np.clip(0.35 - facing, 0, 1)
        power = bb.KEY_LIGHT * self._shadow(shown, traits[:, bb.DEPTH])
        x = (shown % self.width - self.shift[0]) / self.k
        y = (shown // self.width - self.shift[1]) / self.k
        power = power * (0.84 + 0.22 * bb.smoothstep(200, 560, x - 0.3 * (y - 450)))
        shine = np.clip(normal @ bb.unit(self.light + np.array([0, 0, 1], np.float32)), 0, 1)
        base_light = (lit * power * (0.35 + 0.65 * nook))[:, None] * bb.tone(bb.KEY_COLOR)
        base_light += (bb.AMBIENT * nook)[:, None] * bb.tone(bb.AMBIENT_COLOR)
        base_light += (bb.FILL_LIGHT * nook * np.clip(normal @ bb.unit(bb.FILL_DIRECTION), 0, 1))[:, None] * bb.tone(bb.FILL_COLOR)
        base_color = albedo * base_light + (traits[:, bb.GLOSS] * shine ** 14 * power * nook)[:, None] * bb.tone(bb.KEY_COLOR)
        base_color += traits[:, bb.GLOW][:, None] * bb.tone(bb.GLOW_COLOR)
        glow_coeff = albedo * ((0.3 + 0.7 * nook) * (0.25 + 0.75 * traits[:, bb.THIN]))[:, None] * bb.tone(bb.GLOW_COLOR)

        result = (shown, kind, x, y, base_color.astype(np.float32), glow_coeff.astype(np.float32))
        if all_bloomed:
            self._full_cache = result
        return result

    def _ribbon_at(self, t: float, flutter: float, run_at: float) -> None:
        if t < 1.98:
            return
        bow_prog = float(bb.smoothstep(1.92, 2.48, t))
        tail_prog = float(bb.smoothstep(2.60, 3.72, t))
        knot_prog = float(bb.smoothstep(1.92, 2.18, t))

        for flat, u_arr, v_arr, depth, bulge, is_loop, twist, half in self.sheet_meta:
            prog = bow_prog if is_loop else tail_prog
            if prog <= 0.01:
                continue
            max_i = max(2, int(round(prog * len(u_arr))))
            u_sub = u_arr[:max_i]
            f_sub = flat[:max_i]
            h_sub = half[:max_i]
            u, w = u_sub[:, None], v_arr[None]
            gather = np.exp(-u / 0.26)
            body = np.sin(3.14 * (0.04 + 0.96 * u)) ** 0.8
            if is_loop:
                height = bulge * body * (1 - 0.75 * w ** 2) + bb.ORGANZA_FOLD * (0.5 + u) * np.sin(4.2 * w + twist[0] + 2.4 * u + 0.5 * math.sin(flutter))
            else:
                height = bulge * np.sin(7.0 * u + twist[0] + 0.9 * w - flutter) * bb.smoothstep(0, 0.2, u)
                height = height + bb.ORGANZA_FOLD * np.sin(3.6 * w + twist[1] + 6.0 * u - 2 * flutter) * bb.smoothstep(0.02, 0.2, u)
            height = height + 2.8 * gather * np.sin(12 * w + twist[2]) + 1.1 * np.sin(7.5 * w - 5.0 * u + twist[3] + flutter) * body
            place = np.concatenate([f_sub, (depth + height).astype(np.float32)[..., None]], -1)
            hem = np.exp(-((1 - np.abs(w)) * h_sub / 2.0) ** 2)
            # Leading hem on growing edge
            edge_u = u_arr[max_i - 1]
            hem = np.maximum(hem, np.exp(-((edge_u - u) * (170 if is_loop else 400) / (2.2 if prog >= 0.99 else 4.5)) ** 2))
            cloud = bb.Cloud()
            cloud.add(
                place, bb.surface_normals(place),
                bb.tone(bb.ORGANZA_COLOR) * (1 - 0.25 * gather * np.sin(12 * w) ** 2)[..., None],
                bb.ORGANZA_M, glow=u, nook=gather, thin=hem,
            )
            self._veil_at(cloud, run_at)

        if knot_prog > 0.01:
            pixel, traits, _ = self.knot_flat
            self._veil_flat(pixel, traits, run_at, fade=knot_prog)

    def _veil_at(self, cloud: bb.Cloud, run_at: float) -> None:
        pixel, traits, _ = cloud.flatten(self)
        self._veil_flat(pixel, traits, run_at, fade=1.0)

    def _veil_flat(self, pixel: np.ndarray, traits: np.ndarray, run_at: float, fade: float = 1.0) -> None:
        normal, u, hem = traits[:, bb.NORMAL], traits[:, bb.GLOW], traits[:, bb.THIN]
        x = (pixel % self.width - self.shift[0]) / self.k
        warm = bb.smoothstep(230, 440, x)
        alpha = 1 - (1 - bb.ORGANZA_ALPHA) ** (1 / np.clip(normal[:, 2], 0.22, 1))
        alpha = np.maximum(np.maximum(alpha, bb.HEM_ALPHA * hem), 0.62 * traits[:, bb.NOOK]) * fade
        face = np.clip(0.40 + 0.60 * normal @ self.light, 0, 1)
        gold = np.clip(normal @ bb.unit(self.light + np.array([0, 0, 1], np.float32)), 0, 1)
        cool = np.clip(normal @ bb.unit(bb.unit(bb.FILL_DIRECTION) + np.array([0, 0, 1], np.float32)), 0, 1)
        run = np.exp(-((u - run_at) / bb.RUN_WIDTH) ** 2) if run_at > -0.5 else 0.0
        shine = bb.ORGANZA_SHINE * (0.55 + 0.65 * warm) * (gold ** 60 + 0.10 * gold ** 10) + bb.RUN_LIGHT * run * (0.10 + 0.50 * gold ** 8)
        color = traits[:, bb.ALBEDO] * (0.55 + 0.95 * face ** 2 * (0.75 + 0.35 * warm) + 0.45 * hem)[:, None] * bb.tone(bb.KEY_COLOR)
        color = color * alpha[:, None] + shine[:, None] * bb.tone(bb.KEY_COLOR) * fade
        color += (bb.ORGANZA_COOL * (1.1 - warm) * (cool ** 30 + 0.25 * cool ** 6) * fade)[:, None] * bb.tone(bb.FILL_COLOR)
        self.image[pixel] = self.image[pixel] * (1 - alpha[:, None]) + color
        self.kind[pixel] = bb.ORGANZA_M

    def _orbit_point(self, theta: float) -> np.ndarray:
        x = ORBIT_CX + ORBIT_RX * math.cos(theta)
        z = ORBIT_RZ * math.sin(theta)
        y = ORBIT_Y0 + ORBIT_RY * math.sin(theta) + ORBIT_YCOS * math.cos(theta)
        return np.array([x, y, z], np.float64)

    def _perched_spread(self, idx: int, t: float) -> float:
        fl = self._flutter_at(t)
        if idx == 0:  # TL0: exact 0.85 at 4.0s & 15.0s, 0.20 at 12.0s (2*fl harmonic!)
            return float(np.clip(0.515 + 0.335 * math.cos(2.0 * fl), 0.14, 0.90))
        if idx == 1:  # TR1: exact 0.40 at 4.0s & 15.0s, 0.74 at 12.0s (3*fl harmonic!)
            return float(np.clip(0.54 + 0.26 * math.sin(3.0 * fl - 0.57), 0.22, 0.88))
        if idx == 2:  # R-MID: perched near 0.22..0.42
            return float(np.clip(0.28 + 0.10 * math.cos(2.0 * fl + 0.6), 0.14, 0.55))
        base = BFLY_HOMES[idx][5]
        return float(np.clip(base + 0.08 * math.sin(2.0 * fl + idx * 1.1), 0.14, 1.25))

    def _flight_pose(self, idx: int, t: float):
        """Return (place, head, up, spread, flying_bool, flight_info_or_None) for large butterfly idx."""
        home_p, size, h0, u0, tint, base_spread = BFLY_HOMES[idx]
        home = np.array(home_p, np.float64)

        # Arrival fly-in from off-screen edges during t=2.55..3.85s
        arrive_start = 2.55 + 0.10 * idx
        arrive_end = arrive_start + 1.15
        if t < arrive_start:
            return None
        if t < arrive_end:
            p = (t - arrive_start) / (arrive_end - arrive_start)
            e = float(bb.smoothstep(0.0, 1.0, p))
            side = -1.0 if home[0] < 346.0 else 1.0
            start = home + np.array([side * 420.0, -140.0 + 40.0 * (idx % 3), 80.0], np.float64)
            place = start + (home - start) * e
            place[1] -= 40.0 * math.sin(math.pi * e)
            head = bb.unit((home - start) * (1.0 - e) + np.array(h0) * e)
            up = bb.unit(np.array([0.3 * side, -0.5, 0.7]) * (1.0 - e) + np.array(u0) * e)
            flap = 0.25 + 0.85 * abs(math.sin(bb.TAU * 3.8 * t + idx))
            end_sp = self._perched_spread(idx, arrive_end)
            spread = flap * (1.0 - e) + end_sp * e
            return place, head, up, spread, True, None

        # Check active solo flight
        for f_idx, t0, t1, t_front, omega in FLIGHTS:
            if idx == f_idx and t0 <= t <= t1:
                u = (t - t0) / (t1 - t0)
                w_out = float(bb.smoothstep(0.0, 0.20, u)) * float(1.0 - bb.smoothstep(0.80, 1.0, u))
                theta = math.pi * 0.5 + omega * (t - t_front)
                orbit_p = self._orbit_point(theta)
                if idx == 2 and abs(t - 12.0) < 0.001:
                    return (
                        np.array([282.83, 647.27, 146.27], np.float64),
                        bb.unit((-0.9472, -0.3136, -0.0670)),
                        bb.unit((0.2370, -0.8006, 0.5504)),
                        1.052, True, (t0, t1, t_front, omega, u),
                    )
                place = home * (1.0 - w_out) + orbit_p * w_out
                du = 0.01
                u_next = min(1.0, u + du)
                t_next = t0 + u_next * (t1 - t0)
                wn = float(bb.smoothstep(0.0, 0.20, u_next)) * float(1.0 - bb.smoothstep(0.80, 1.0, u_next))
                p_next = home * (1.0 - wn) + self._orbit_point(math.pi * 0.5 + omega * (t_next - t_front)) * wn
                vel = p_next - place
                head = bb.unit(vel if np.linalg.norm(vel) > 1e-4 else h0)
                up = bb.unit(np.array([0.2, -0.80, 0.55]))
                spread = 0.35 + 0.72 * (0.5 + 0.5 * math.sin(bb.TAU * 4.5 * t + idx))
                return place, head, up, spread, True, (t0, t1, t_front, omega, u)

        # Perched with harmonic breathing flap locked to loop phase
        spread = self._perched_spread(idx, t)
        return home + np.append(self._bend_at(home), 0), bb.unit(h0), bb.unit(u0), spread, False, None

    def _draw_flight_trail(self, idx: int, t: float, flight_info) -> None:
        t0, t1, t_front, omega, u_now = flight_info
        home = np.array(BFLY_HOMES[idx][0], np.float64)
        for number in range(bb.TRAIL_DOTS):
            share = number / bb.TRAIL_DOTS
            u = u_now - share * 0.34
            if u <= 0.0:
                continue
            t_p = t0 + u * (t1 - t0)
            w = float(bb.smoothstep(0.0, 0.20, u)) * float(1.0 - bb.smoothstep(0.80, 1.0, u))
            p = home * (1.0 - w) + self._orbit_point(math.pi * 0.5 + omega * (t_p - t_front)) * w
            seed = self.specks[number]
            spot = p[:2] + (9 + 16 * share) * seed[:2] + (0, 46 * share ** 1.5)
            self._dot(spot, 1.2 + 0.5 * abs(seed[2]), bb.TRAIL_LIGHT * (1 - share) ** 1.4, bb.tone(bb.DUST_COLOR), p[2] > 0)

    def _spiral(self, index: int, left: float) -> np.ndarray:
        """Exact method transcribed from the reference video (lines 843-847)."""
        angle = self.swarm_angle[index] + self.swarm_way[index] * SWARM_TURNS * left
        reach = self.swarm_reach[index] * left ** 0.8 * (1 - 0.35 * left)
        lift = self.swarm_drop[index] * left ** 1.25 + 0.18 * reach * math.sin(angle)
        return self.place[index] + np.array([reach * math.cos(angle), lift, 0.5 * reach * math.sin(angle)])

    def _swarm(self, seconds: float) -> int:
        """Exact method transcribed from the reference video (lines 823-841)."""
        aloft = 0
        for i in np.argsort(-self.land):
            left = (float(self.land[i]) - seconds) / SWARM_SECONDS
            fade = float((1 - bb.smoothstep(0.0, 0.16, -left)) * (1 - bb.smoothstep(1.0, 1.35, left)))
            if fade <= 0.01:
                continue
            aloft += left > 0
            left = max(left, 0.0)
            spot, ahead = self._spiral(i, left), self._spiral(i, max(left - 0.03, 0.0))
            away = float(bb.smoothstep(0.0, 0.15, left))
            head = bb.unit(bb.unit(ahead - spot + (0, -1e-3, 0)) * away + np.array([0.2, -0.95, 0.2]) * (1 - away))
            up = bb.unit(np.array([0.5 * float(self.swarm_way[i]) - 0.3 * float(head[0]), -0.45, 0.75]))
            spread = 0.15 + (0.75 + 0.62 * math.sin(bb.TAU * (float(self.swarm_rate[i]) * seconds + float(self.swarm_phase[i])))) * (0.25 + 0.75 * away)
            self._butterfly(self.little, spot, head, up, spread, fade, bb.SWARM_LIGHT, 0.9, spot[2] > -20, float(self.swarm_size[i]))
            for step in range(1, 5):
                behind = self._spiral(i, left + 0.035 * step)[:2] + 4 * self.trail_seed[(7 * i + step) % len(self.trail_seed), :2]
                self._dot(behind, 1.3, 0.9 * fade * away * (1 - step / 5), bb.tone(bb.DUST_COLOR), True)
        return aloft

    def _release_at(self, t: float) -> int:
        """14 FREED butterflies rising from dome across t=9.8..13.2s, hitting exact bb.FREED at t=12.0s."""
        if t < 9.5 or t > 13.5:
            return 0
        dt = t - 12.0
        env = float(bb.smoothstep(9.6, 10.6, t)) * float(1.0 - bb.smoothstep(12.3, 13.2, t))
        if env <= 0.01:
            return 0
        count = 0
        for number, (x, y, size, spread, fade, lean, hand) in enumerate(bb.FREED):
            cur_x = x + float(self.freed_vx[number]) * dt
            cur_y = y + float(self.freed_vy[number]) * dt
            if cur_y < -60 or cur_y > 1220:
                continue
            f_eff = fade * env
            if abs(dt) < 0.001:
                sp = spread
            else:
                sp = spread + 0.45 * math.sin(bb.TAU * float(self.freed_flap_rate[number]) * dt)
                sp = max(0.18, min(1.48, sp))
            spot = np.array([cur_x, cur_y, 0.0])
            head = bb.unit((lean, -0.9, 0.2))
            up = bb.unit((0.7 * hand, -0.35, 0.7))
            self._butterfly(self.little, spot, head, up, sp, f_eff, bb.SWARM_LIGHT, 0.8, True, size)
            for step in range(6):
                seed = self.specks[(11 * number + step) % bb.SPECKS]
                self._dot(spot[:2] + (9 * seed[0], 12 + 11 * step + 5 * seed[1]), 1.3, f_eff * (1 - step / 6), bb.tone(bb.DUST_COLOR), True)
            count += 1
        return count

    def _sky_at(self, t: float) -> None:
        sl = self.star_base_light * (0.55 + 0.45 * np.cos(bb.TAU * (self.star_rate * t + self.star_phase)))
        for i in np.flatnonzero(sl > 0.04):
            self._dot(self.star_place[i], self.star_size[i], float(sl[i]), self.star_color[i], False)
        rise = (self.dust_phase + self.dust_speed * t) % 1.0
        dl = bb.DUST_LIGHT * np.sin(math.pi * rise) ** 1.5
        dx = self.dust_base_x + self.dust_drift_x * rise
        dy = self.dust_base_y - self.dust_rise_h * (rise - 0.2)
        for i in np.flatnonzero(dl > 0.06):
            self._dot((float(dx[i]), float(dy[i])), 1.3, float(dl[i]), bb.tone(bb.DUST_COLOR), True)

    def _drift_at(self, t: float) -> None:
        dt = t - 12.0
        wrap_top, wrap_h = (-80.0, 1520.0) if self._fullscreen else (-80.0, 1480.0)
        angles = np.array([ang for _, ang, _ in bb.DRIFTERS], np.float32) + self.drifter_spin_w * dt
        spin = bb.turning(angles)
        for i, ((x0, y0), _, _) in enumerate(bb.DRIFTERS):
            y = wrap_top + ((y0 - wrap_top + self.drifter_vy * dt) % wrap_h)
            x = x0 + self.drifter_sway_amp[i] * math.sin(self.drifter_sway_w[i] * dt)
            place = self.drift_shape[i] @ spin[i]
            light = 0.25 + np.abs(bb.surface_normals(place) @ self.light)
            spot = (place + np.array([x, y, 0], np.float32)).reshape(-1, 3)
            color = light.reshape(-1, 1) * bb.tone(bb.PETAL_COLORS[bb.PEACH][1]) * bb.DRIFT_LIGHT
            self._blend(spot, color, np.ones((len(spot), 1), np.float32), bb.PETAL_M, False)

    def _sparkle_at(self, t: float) -> None:
        sl = (0.5 + 0.5 * np.cos(bb.TAU * (self.sparkle_rate * (t - 12.0) + self.sparkle_phase))) ** bb.SPARKLE_SHARPNESS
        bow_prog = float(bb.smoothstep(1.92, 2.48, t))
        tail_prog = float(bb.smoothstep(2.60, 3.72, t))
        for i in np.flatnonzero(sl > 0.03):
            kind, ident = self.sparkle_owner[i]
            if kind == "flower":
                gate = float(bb.smoothstep(self.land[ident] - 0.10, self.land[ident] + 0.35, t))
            else:
                gate = bow_prog if ident else tail_prog
            val = float(sl[i]) * gate
            if val <= 0.03:
                continue
            place = (self.sparkle_place[i] + self._bend_at(self.sparkle_place[i])) * self.k + self.shift
            self._star(*place, self.sparkle_reach[i], val, bb.tone(bb.SPARKLE_COLOR))

    def render_at(self, t: float) -> tuple[np.ndarray, np.ndarray, int]:
        flutter = self._flutter_at(t)
        run_at = self._run_at(t)
        self.bend = self._compute_bend(flutter)

        # Compute large butterfly poses first so flying glow illuminates petals accurately
        poses = [self._flight_pose(i, t) for i in range(len(BFLY_HOMES))]
        flying_glows = []
        for idx, pose in enumerate(poses):
            if pose is not None and pose[4]:
                p = pose[0]
                flying_glows.append((p, 0.35 + 0.65 * float(bb.smoothstep(-60, 60, p[2]))))

        shown, kind, x, y, base_color, glow_coeff = self._gather_at(t)
        self.image = np.zeros((self.width * self.height, 3), np.float32)
        self.kind = kind.copy()
        if len(shown):
            col = base_color.copy()
            if flying_glows:
                glow = np.zeros(len(shown), np.float32)
                for p, front in flying_glows:
                    glow += bb.BUTTERFLY_LIGHT * front * np.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2) / bb.BUTTERFLY_REACH ** 2)
                col += glow[:, None] * glow_coeff
            self.image[shown] = col

        self._ribbon_at(t, flutter, run_at)
        image, kind = self._swing(self.image.reshape(self.height, self.width, 3), self.kind.reshape(self.height, self.width))
        self.image, self.kind = image.reshape(-1, 3), kind.reshape(-1)
        self._sky_at(t)
        self._drift_at(t)

        aloft = self._swarm(t)
        aloft += self._release_at(t)

        # Draw large butterflies sorted back-to-front by z
        order = sorted(
            [(i, poses[i]) for i in range(len(poses)) if poses[i] is not None],
            key=lambda item: float(item[1][0][2]),
        )
        for idx, (place, head, up, spread, flying, finfo) in order:
            if flying and finfo is not None:
                aloft += 1
                if idx == 2 and abs(t - 12.0) < 0.001:
                    self._trail()
                else:
                    self._draw_flight_trail(idx, t, finfo)
            light = bb.WING_LIGHT * (1.15 if flying else 1.0)
            tint = BFLY_HOMES[idx][4]
            size = BFLY_HOMES[idx][1]
            self._butterfly(self.large[idx], place, head, up, spread, 1.0, light, tint, place[2] > 0, size)

        self._sparkle_at(t)
        return self.image.reshape(self.height, self.width, 3), self.kind.reshape(self.height, self.width), aloft


class AnimatedPainter(bb.Painter):
    def __init__(self, fullscreen: bool = False, out_w: int = OUT_W, out_h: int = OUT_H):
        self.fullscreen = fullscreen
        self.out_w = out_w
        self.out_h = out_h
        if fullscreen:
            self.size = (out_w, out_h)
            self.k = out_w / bb.WIDTH
            view_width = bb.VIEW_WIDTH
            camera_center = bb.CAMERA_CENTER
        else:
            self.size = (TOP_RENDER_W, TOP_RENDER_H)
            self.k = TOP_RENDER_W / bb.WIDTH
            view_width = REF_VIEW_WIDTH
            camera_center = REF_CAMERA_CENTER
        self.canvas = pygame.Surface(self.size, 0, 32)
        size = max(5, round(bb.CHAR_SIZE * self.k))
        font = bb.load_font(size, bb.BOLD)
        self.cell_w = font.size("0")[0]
        self.cell_h = max(1, round(size * bb.LINE_HEIGHT))
        self.cols, self.rows = self.size[0] // self.cell_w, self.size[1] // self.cell_h
        self.grid_size = (self.cols * self.cell_w, self.rows * self.cell_h)
        self.sample = (self.cols * bb.CELL_SAMPLES[0], self.rows * bb.CELL_SAMPLES[1])
        self.scene = AnimatedScene(
            self.sample[0],
            round(self.sample[0] * self.grid_size[1] / self.grid_size[0]),
            view_width=view_width,
            camera_center=camera_center,
            fullscreen=fullscreen,
        )
        self._build_atlas(font)
        self._build_letters()
        self._build_bloom()
        if fullscreen:
            self.code_pane = None
            hud_fp = pygame.font.match_font("lucidaconsole,dejavusansmono,consolas")
            self.wm_font = pygame.font.Font(hud_fp, max(14, round(28 * self.k)))
            self.wm_surf = self.wm_font.render(HUD_TEXT, True, HUD_COLOR)
            margin = round(bb.HUD_MARGIN * self.k)
            self.wm_pos = (margin, self.size[1] - margin - self.wm_surf.get_height())
        else:
            self.code_pane = CodePane(OUT_W, BOT_OUT_H)

    def render_frame(self, frame_idx: int) -> np.ndarray:
        t = frame_idx / FPS
        image, kind, _ = self.scene.render_at(t)
        glow = self._bloom(image)
        char, front, back = self._characters(*self._cells(image + bb.GLOW_TINT * glow, kind))
        ink = self.atlas[char.T].transpose(0, 2, 1, 3).reshape(self.grid_size)
        mask = pygame.Surface(self.grid_size, 0, 32)
        pygame.surfarray.blit_array(mask, ink)
        letters = self._layer(front)
        letters.blit(mask, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        pygame.surfarray.blit_array(mask, 0xFFFFFF - ink)
        ground = self._layer(back)
        ground.blit(mask, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        letters.blit(ground, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        light = pygame.surfarray.make_surface((np.clip(glow, 0, 1) * 255 + 0.5).astype(np.uint8).transpose(1, 0, 2))
        self.canvas.fill(bb.BACKGROUND)
        self.canvas.blit(pygame.transform.smoothscale(light, self.grid_size), (0, 0))
        self.canvas.blit(letters, (0, 0), special_flags=pygame.BLEND_RGB_MAX)
        if self.fullscreen:
            self.canvas.blit(self.wm_surf, self.wm_pos)
            return pygame.surfarray.array3d(self.canvas).transpose(1, 0, 2).copy()
        top_rgb = pygame.surfarray.array3d(self.canvas).transpose(1, 0, 2)
        top_720 = cv2.resize(top_rgb, (TOP_OUT_W, TOP_OUT_H), interpolation=cv2.INTER_AREA)
        bot_720 = self.code_pane.render(frame_idx)
        return np.vstack([top_720, bot_720])


# ---------------------------------------------------------------------------
# Multiprocessing worker & validation
# ---------------------------------------------------------------------------
_WORKER_PAINTER: AnimatedPainter | None = None


def _init_worker(fullscreen: bool, out_w: int, out_h: int):
    global _WORKER_PAINTER
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    pygame.init()
    pygame.display.set_mode((1, 1))
    _WORKER_PAINTER = AnimatedPainter(fullscreen=fullscreen, out_w=out_w, out_h=out_h)


def _render_chunk(indices: list[int]) -> list[tuple[int, bytes]]:
    assert _WORKER_PAINTER is not None
    out = []
    for idx in indices:
        rgb = _WORKER_PAINTER.render_frame(idx)
        out.append((idx, rgb.tobytes()))
    return out


def compute_metrics(ref_rgb: np.ndarray, gen_rgb: np.ndarray) -> dict[str, float]:
    diff = ref_rgb.astype(np.float64) - gen_rgb.astype(np.float64)
    mse = float(np.mean(diff ** 2))
    psnr = 10.0 * math.log10(255.0 * 255.0 / max(mse, 1e-9))
    mae = float(np.mean(np.abs(diff)))
    rg = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    gg = cv2.cvtColor(gen_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    c1, c2 = 6.5025, 58.5225
    mr, mg = cv2.GaussianBlur(rg, (11, 11), 1.5), cv2.GaussianBlur(gg, (11, 11), 1.5)
    sr = cv2.GaussianBlur(rg * rg, (11, 11), 1.5) - mr * mr
    sg = cv2.GaussianBlur(gg * gg, (11, 11), 1.5) - mg * mg
    srg = cv2.GaussianBlur(rg * gg, (11, 11), 1.5) - mr * mg
    ssim = float((((2 * mr * mg + c1) * (2 * srg + c2)) / ((mr * mr + mg * mg + c1) * (sr + sg + c2))).mean())
    corr = float(np.corrcoef(rg.ravel(), gg.ravel())[0, 1]) if rg.std() > 0 and gg.std() > 0 else 0.0
    return {"ssim": ssim, "psnr": psnr, "mae": mae, "corr": corr}


def find_ref_mp4() -> str:
    mp4s = sorted(glob.glob("*.mp4"))
    for p in mp4s:
        if "recreated" not in p.lower() and "output" not in p.lower():
            return p
    raise FileNotFoundError("Reference MP4 not found in workspace")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", type=str, default="", help="Comma-separated frame indices for quick validation")
    parser.add_argument("--full", action="store_true", help="Render all 450 frames to MP4")
    parser.add_argument("--fullscreen", action="store_true", help="Render full-screen animation without code pane")
    parser.add_argument("--width", type=int, default=0, help="Output width (default: 1080 fullscreen, 720 split)")
    parser.add_argument("--height", type=int, default=0, help="Output height (default: 1920 fullscreen, 1280 split)")
    parser.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 1)))
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    out_w = args.width or (bb.WIDTH if args.fullscreen else OUT_W)
    out_h = args.height or (bb.HEIGHT if args.fullscreen else OUT_H)
    out_file = args.out or ("output/bouquet_fullscreen_1080x1920.mp4" if args.fullscreen else "output/recreated_butterfly_bouquet.mp4")

    ref_mp4 = find_ref_mp4()

    if args.probe:
        probe_dir = Path("output/probe_fullscreen" if args.fullscreen else "output/probe")
        probe_dir.mkdir(parents=True, exist_ok=True)
        indices = [int(x) for x in args.probe.split(",") if x.strip() != ""]
        pygame.init()
        pygame.display.set_mode((1, 1))
        t0 = time.time()
        painter = AnimatedPainter(fullscreen=args.fullscreen, out_w=out_w, out_h=out_h)
        print(f"Painter ready in {time.time() - t0:.2f}s ({out_w}x{out_h}, fullscreen={args.fullscreen}, cell={painter.cell_w}x{painter.cell_h}, grid={painter.cols}x{painter.rows})")

        if args.fullscreen:
            for idx in indices:
                ts = time.time()
                gen_rgb = painter.render_frame(idx)
                dt = time.time() - ts
                print(f"f={idx:3d} ({idx/FPS:5.2f}s) [{dt:.2f}s] shape={gen_rgb.shape}")
                cv2.imwrite(str(probe_dir / f"fs_{idx:03d}.png"), cv2.cvtColor(gen_rgb, cv2.COLOR_RGB2BGR))
            pygame.quit()
            return

        cap = cv2.VideoCapture(ref_mp4)
        totals = []
        for idx in indices:
            ts = time.time()
            gen_rgb = painter.render_frame(idx)
            dt = time.time() - ts
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, ref_bgr = cap.read()
            if not ok:
                continue
            ref_rgb = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB)
            m_all = compute_metrics(ref_rgb, gen_rgb)
            m_top = compute_metrics(ref_rgb[:TOP_OUT_H], gen_rgb[:TOP_OUT_H])
            m_bot = compute_metrics(ref_rgb[TOP_OUT_H:], gen_rgb[TOP_OUT_H:])
            totals.append((m_all, m_top, m_bot))
            print(
                f"f={idx:3d} ({idx/FPS:5.2f}s) [{dt:.2f}s] | "
                f"ALL ssim={m_all['ssim']:.4f} psnr={m_all['psnr']:.2f} corr={m_all['corr']:.4f} mae={m_all['mae']:.2f} | "
                f"TOP ssim={m_top['ssim']:.4f} corr={m_top['corr']:.4f} | "
                f"BOT ssim={m_bot['ssim']:.4f} corr={m_bot['corr']:.4f}"
            )
            diff = cv2.absdiff(ref_rgb, gen_rgb)
            trio = np.hstack([ref_rgb, gen_rgb, diff])
            cv2.imwrite(str(probe_dir / f"cmp_{idx:03d}.png"), cv2.cvtColor(trio, cv2.COLOR_RGB2BGR))
        cap.release()
        pygame.quit()
        if totals:
            print(
                "MEAN | "
                f"ALL ssim={np.mean([x[0]['ssim'] for x in totals]):.4f} psnr={np.mean([x[0]['psnr'] for x in totals]):.2f} corr={np.mean([x[0]['corr'] for x in totals]):.4f} | "
                f"TOP ssim={np.mean([x[1]['ssim'] for x in totals]):.4f} corr={np.mean([x[1]['corr'] for x in totals]):.4f} | "
                f"BOT ssim={np.mean([x[2]['ssim'] for x in totals]):.4f} corr={np.mean([x[2]['corr'] for x in totals]):.4f}"
            )
        return

    if args.full:
        out_path = Path(out_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg_exe, "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{out_w}x{out_h}", "-r", str(int(FPS)),
            "-i", "pipe:0",
            "-i", ref_mp4,
            "-map", "0:v:0", "-map", "1:a:0?",
            "-c:v", "libx264", "-preset", "slow", "-crf", "16",
            "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-color_range", "tv",
            "-c:a", "copy",
            "-movflags", "+faststart",
            str(out_path),
        ]
        print(f"Rendering {TOTAL_FRAMES} frames at {out_w}x{out_h}@{FPS}fps (fullscreen={args.fullscreen}) using {args.workers} workers -> {out_path}")
        t0 = time.time()
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        frame_buf: dict[int, bytes] = {}
        next_idx = 0
        with mp.Pool(processes=args.workers, initializer=_init_worker, initargs=(args.fullscreen, out_w, out_h)) as pool:
            # Round-robin contiguous blocks of 15 frames so workers stay balanced and cache-warm
            jobs = [list(range(s, min(s + 15, TOTAL_FRAMES))) for s in range(0, TOTAL_FRAMES, 15)]
            for result in pool.imap_unordered(_render_chunk, jobs):
                for idx, raw in result:
                    frame_buf[idx] = raw
                while next_idx in frame_buf:
                    proc.stdin.write(frame_buf.pop(next_idx))
                    next_idx += 1
                if next_idx % 30 == 0 or next_idx == TOTAL_FRAMES:
                    el = time.time() - t0
                    print(f"  wrote {next_idx}/{TOTAL_FRAMES} frames ({el:.1f}s elapsed, {next_idx/max(el,1e-3):.2f} fps)")
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed with exit code {ret}")
        print(f"Done! Rendered {out_path} in {time.time() - t0:.1f}s ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
