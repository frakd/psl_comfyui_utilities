# -*- coding: utf-8 -*-
"""按词表里的 d 参数生成示意图 SVG。

覆盖光位、光质与器材、层次与光比三类条目，以及全部一键风格的缩略图。
色温、镜头/胶片/后期、氛围三类用的是模型生成的样张（tools/gen_lighting_samples.py）。

    python tools/gen_lighting_diagrams.py

输出到 ui/assets/lighting/<thumb>，文件名由词表决定；已存在的文件会被覆盖。
"""

from __future__ import annotations

import json
import math
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
CATALOG = ROOT / "ui" / "lighting_catalog.json"
OUT = ROOT / "ui" / "assets" / "lighting"

SIZE = 160
CX, CY = 76.0, 73.0          # 头部中心
R = 40.0                     # 算阴影用的等效半径
BLUR = {"h": 0.9, "m": 4.0, "s": 9.0}

TONES = {
    "mid":    {"bg": "#262626", "skin": ("#f3e7d9", "#d8c6b1", "#a08b76"), "shadow": "#140f0b", "gain": 1.0},
    "high":   {"bg": "#8c8c8c", "skin": ("#ffffff", "#f6efe6", "#d6c8b8"), "shadow": "#3a322b", "gain": 0.55},
    "low":    {"bg": "#0d0d0d", "skin": ("#e6d9c9", "#b9a794", "#6d5e50"), "shadow": "#050403", "gain": 1.15},
    "sil":    {"bg": "#d9d9d9", "skin": ("#161616", "#0d0d0d", "#050505"), "shadow": "#000000", "gain": 1.0},
    "warm":   {"bg": "#2b2118", "skin": ("#ffe9cf", "#e6bf96", "#9c7350"), "shadow": "#1a0f08", "gain": 1.0},
    "blue":   {"bg": "#131c2b", "skin": ("#e2ecff", "#a9bfe6", "#5d739c"), "shadow": "#050a14", "gain": 1.0},
    "neon":   {"bg": "url(#neonbg)", "skin": ("#ffd9f2", "#d58ad6", "#6a4b9c"), "shadow": "#12061c", "gain": 1.0},
    "pastel": {"bg": "#f2d6d6", "skin": ("#ffffff", "#fbe9e4", "#e0c4bd"), "shadow": "#8a6b66", "gain": 0.5},
    "mono":   {"bg": "#262626", "skin": ("#f2f2f2", "#c9c9c9", "#8c8c8c"), "shadow": "#0a0a0a", "gain": 1.0},
}

ROLE_COLOR = {
    "key": "#ffd27a", "fill": "#8fb8ff", "rim": "#ff9d5c", "hair": "#ffe9a8",
    "bg": "#9a9a9a", "eye": "#ffffff", "fx": "#c58cff", "accent": "#7ef0c0",
    "top": "#ffd27a", "under": "#ffd27a",
}


def svg_open(extra_defs: str = "") -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SIZE} {SIZE}" width="{SIZE}" height="{SIZE}">',
        "<defs>",
        '<linearGradient id="neonbg" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0" stop-color="#3a0f4a"/><stop offset="1" stop-color="#0d3a4a"/></linearGradient>',
        '<filter id="soft" x="-60%" y="-60%" width="220%" height="220%"><feGaussianBlur stdDeviation="9"/></filter>',
        '<filter id="med" x="-60%" y="-60%" width="220%" height="220%"><feGaussianBlur stdDeviation="4"/></filter>',
        '<filter id="hard" x="-60%" y="-60%" width="220%" height="220%"><feGaussianBlur stdDeviation="0.9"/></filter>',
        '<filter id="feat" x="-60%" y="-60%" width="220%" height="220%"><feGaussianBlur stdDeviation="1.4"/></filter>',
        extra_defs,
        "</defs>",
    ]


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


# ───────────────────────── 模特（无脸人台） ─────────────────────────

FACE_HINTS = True   # 是否保留面部起伏（眉弓/眼窝/鼻梁/唇线）；关掉就是纯剪影

HEAD_PATH = (
    "M76 30 C88 30 100 36 104 48 C107 57 107 66 105 76 C103 86 100 93 96 99 "
    "C92 105 86 116 76 116 C66 116 60 105 56 99 C52 93 49 86 47 76 "
    "C45 66 45 57 48 48 C52 36 64 30 76 30 Z"
)
NECK_PATH = "M61 104 C61 114 60 121 56 127 Q76 137 96 127 C92 121 91 114 91 104 Z"
TORSO_PATH = "M10 160 C13 145 32 135 56 127 L96 127 C120 135 139 145 142 160 Z"

CLOTH = {
    "mid": ("#4a443e", "#6b635a"),
    "high": ("#4f4f4f", "#6e6e6e"),
    "low": ("#2a2622", "#3d3832"),
    "sil": ("#111111", "#242424"),
    "warm": ("#4d3b2b", "#6e5740"),
    "blue": ("#2b3a55", "#41557a"),
    "neon": ("#3b2454", "#5d3a80"),
    "pastel": ("#b79191", "#cfa9a9"),
    "mono": ("#575757", "#7a7a7a"),
}


def face_svg(d: dict) -> str:
    """无脸人台：靠头肩体积、明暗交界线和极淡的面部起伏表达光位，不画五官。"""
    az = math.radians(float(d.get("az", 0)))
    el = math.radians(float(d.get("el", 20)))
    hard = d.get("hard", "m")
    fill = clamp(float(d.get("fill", 0.5)), 0.0, 1.0)
    feat = d.get("feat", "")
    rim = bool(d.get("rim"))
    tone_key = d.get("tone", "mid")
    tone = TONES[tone_key]
    cloth, cloth_hi = CLOTH[tone_key]
    light, skin_mid, skin_dark = tone["skin"]
    shadow = tone["shadow"]

    ux = math.sin(az) * math.cos(el)      # 屏幕 x（右为正）
    uy = -math.sin(el)                    # 屏幕 y（下为正）
    uz = math.cos(az) * math.cos(el)      # 朝向相机为正
    angle = math.degrees(math.atan2(uy, ux))
    offset = -R * uz                      # 明暗交界线沿光线方向的偏移
    side = -1 if ux >= 0 else 1           # 背光侧（x 方向）
    turn = 0.0
    if feat == "broad":
        turn = -8.0 if ux >= 0 else 8.0
    elif feat == "short":
        turn = 8.0 if ux >= 0 else -8.0

    shadow_opacity = clamp((1.0 - fill) * tone["gain"], 0.03, 0.96)
    span = {"h": 10.0, "m": 22.0, "s": 48.0}.get(hard, 22.0)   # 明暗交界线的渐变宽度

    defs = [
        f'<radialGradient id="skin" cx="0.5" cy="0.42" r="0.74" '
        f'fx="{0.5 + 0.24 * ux:.3f}" fy="{0.42 + 0.24 * uy:.3f}">',
        "".join(
            f'<stop offset="{off}" stop-color="{color}"/>'
            for off, color in zip((0, 0.5, 1), tone["skin"])
        ),
        "</radialGradient>",
        f'<linearGradient id="depth" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0.45" stop-color="{shadow}" stop-opacity="0"/>'
        f'<stop offset="1" stop-color="{shadow}" stop-opacity="0.26"/></linearGradient>',
        f'<linearGradient id="chin" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0" stop-color="{shadow}" stop-opacity="0.5"/>'
        f'<stop offset="0.45" stop-color="{shadow}" stop-opacity="0.3"/>'
        f'<stop offset="0.8" stop-color="{shadow}" stop-opacity="0.08"/>'
        f'<stop offset="1" stop-color="{shadow}" stop-opacity="0"/></linearGradient>',
        f'<radialGradient id="vig" cx="0.5" cy="0.45" r="0.8">'
        f'<stop offset="0.5" stop-color="{shadow}" stop-opacity="0"/>'
        f'<stop offset="1" stop-color="{shadow}" stop-opacity="0.45"/></radialGradient>',
        f'<clipPath id="head"><path d="{HEAD_PATH}"/></clipPath>',
        f'<clipPath id="neck"><path d="{NECK_PATH}"/></clipPath>',
        f'<clipPath id="torso"><path d="{TORSO_PATH}"/></clipPath>',
        '<filter id="hint" x="-80%" y="-80%" width="260%" height="260%">'
        '<feGaussianBlur stdDeviation="2.2"/></filter>',
        f'<clipPath id="rim"><rect transform="translate({CX} {CY}) rotate({angle:.2f})" '
        f'x="{0.52 * R:.1f}" y="-200" width="200" height="400"/>',
    ]
    if uz < -0.2:
        defs.append(
            f'<rect transform="translate({CX} {CY}) rotate({angle:.2f})" x="-200" y="-200" '
            f'width="{200 - 0.52 * R:.1f}" height="400"/>'
        )
    defs.append("</clipPath>")
    defs.append(
        f'<linearGradient id="sh" gradientUnits="userSpaceOnUse" x1="{offset:.1f}" y1="0" '
        f'x2="{offset - span:.1f}" y2="0">'
        f'<stop offset="0" stop-color="{shadow}" stop-opacity="0"/>'
        f'<stop offset="1" stop-color="{shadow}" stop-opacity="1"/></linearGradient>'
    )
    parts = svg_open("".join(defs))

    parts.append(f'<rect width="{SIZE}" height="{SIZE}" fill="{tone["bg"]}"/>')
    parts.append(f'<rect width="{SIZE}" height="{SIZE}" fill="url(#vig)"/>')

    # 肩颈：躯干阴影先画、脖子再盖上去，否则躯干顶边会在领口留一条横线
    parts.append(f'<path d="{TORSO_PATH}" fill="{cloth}"/>')
    width = 200 + offset
    if offset > -R:
        parts.append(
            f'<g clip-path="url(#torso)"><g transform="translate({CX} {CY}) rotate({angle:.2f})">'
            f'<rect x="-200" y="-200" width="{width:.1f}" height="400" fill="url(#sh)" '
            f'opacity="{shadow_opacity * 0.42:.3f}"/></g></g>'
        )
    parts.append(f'<path d="{NECK_PATH}" fill="{skin_mid}"/>')
    # 下巴投影：沿脖子自上而下渐隐，没有硬边
    parts.append(f'<path d="{NECK_PATH}" fill="url(#chin)"/>')
    # 脖子阴影跟脖子同一层画，免得盖到下巴上
    if offset > -R:
        parts.append(
            f'<g clip-path="url(#neck)"><g transform="translate({CX} {CY}) rotate({angle:.2f})">'
            f'<rect x="-200" y="-200" width="{width:.1f}" height="400" fill="url(#sh)" '
            f'opacity="{shadow_opacity * 0.5:.3f}"/></g></g>'
        )

    # 耳朵
    parts.append(f'<ellipse cx="45.5" cy="70" rx="3.4" ry="7" fill="{skin_dark}"/>')
    parts.append(f'<ellipse cx="106.5" cy="70" rx="3.4" ry="7" fill="{skin_dark}"/>')

    # 头
    parts.append(f'<path d="{HEAD_PATH}" fill="url(#skin)"/>')
    parts.append(f'<path d="{HEAD_PATH}" fill="url(#depth)"/>')

    if offset > -R:
        parts.append(
            f'<g clip-path="url(#head)"><g transform="translate({CX} {CY}) rotate({angle:.2f})">'
            f'<rect x="-200" y="-200" width="{width:.1f}" height="400" fill="url(#sh)" '
            f'opacity="{shadow_opacity:.3f}"/></g></g>'
        )

    if uz > -0.25:
        parts.append(
            f'<ellipse cx="{CX + 14 * ux:.1f}" cy="{CY - 10 + 14 * uy:.1f}" rx="13" ry="16" '
            f'fill="{light}" opacity="0.28" filter="url(#soft)" clip-path="url(#head)"/>'
        )

    # 面部起伏：眉弓、眼窝、鼻梁、唇线，全是软影，不画五官
    if FACE_HINTS:
        parts.append('<g clip-path="url(#head)"><g transform="translate({:.1f} 0)">'.format(turn))
        parts.append(
            f'<ellipse cx="{CX}" cy="67" rx="23" ry="4.2" fill="{shadow}" opacity="0.1" filter="url(#med)"/>'
        )
        for sign in (-1, 1):
            parts.append(
                f'<ellipse cx="{CX + sign * 13}" cy="72" rx="7.5" ry="4.2" fill="{shadow}" '
                f'opacity="0.11" filter="url(#med)"/>'
            )
        nose_dark = 0.13 + 0.13 * abs(ux)
        nose_lit = 0.11 - 0.05 * abs(ux)
        for sign in (-1, 1):
            op = nose_dark if sign * ux <= 0 else nose_lit
            parts.append(
                f'<path d="M{CX + sign * 1.2:.1f} 64 Q{CX + sign * 6.5:.1f} 78 {CX + sign * 4.5:.1f} 90 '
                f'Q{CX + sign * 2:.1f} 92.5 {CX + sign * 0.6:.1f} 89 Z" fill="{shadow}" '
                f'opacity="{op:.3f}" filter="url(#hint)"/>'
            )
        parts.append(
            f'<path d="M{CX} 66 L{CX} 88" stroke="{light}" stroke-width="2.4" stroke-linecap="round" '
            f'opacity="0.32" filter="url(#hint)"/>'
        )
        parts.append(f'<ellipse cx="{CX}" cy="91" rx="5" ry="2" fill="{shadow}" opacity="0.28" filter="url(#hint)"/>')
        parts.append(
            f'<path d="M{CX - 7} 101 Q{CX} 103.5 {CX + 7} 101" stroke="{shadow}" stroke-width="1.6" '
            f'fill="none" stroke-linecap="round" opacity="0.3" filter="url(#feat)"/>'
        )
        parts.append(f'<ellipse cx="{CX}" cy="105.5" rx="5" ry="1.8" fill="{shadow}" opacity="0.12" filter="url(#hint)"/>')
        parts.append("</g></g>")

    # 特征阴影 / 补光
    if feat == "rembrandt":
        parts.append(
            f'<path d="M{CX + side * 4} 74 L{CX + side * 24} 70 L{CX + side * 13} 95 Z" '
            f'fill="{light}" opacity="0.9" filter="url(#feat)"/>'
        )
    elif feat == "butterfly":
        parts.append(
            f'<path d="M{CX} 84 Q{CX - 9} 89 {CX - 7} 95 Q{CX} 92 {CX} 88 '
            f'Q{CX} 92 {CX + 7} 95 Q{CX + 9} 89 {CX} 84 Z" '
            f'fill="{shadow}" opacity="0.72" filter="url(#feat)"/>'
        )
    elif feat == "loop":
        parts.append(
            f'<ellipse cx="{CX + side * 7}" cy="89" rx="7.5" ry="4" '
            f'transform="rotate({side * 18} {CX + side * 7} 89)" fill="{shadow}" opacity="0.68" '
            f'filter="url(#feat)"/>'
        )
    elif feat == "clamshell":
        parts.append(f'<ellipse cx="{CX}" cy="112" rx="26" ry="11" fill="#ffffff" opacity="0.32" filter="url(#soft)"/>')
    elif feat == "ring":
        parts.append(
            f'<ellipse cx="{CX}" cy="68" rx="20" ry="20" fill="none" stroke="#ffffff" stroke-width="3" '
            f'opacity="0.42" filter="url(#feat)"/>'
        )
    elif feat == "blinds":
        parts.append(f'<g clip-path="url(#head)"><g transform="rotate(-8 {CX} {CY})">')
        for index in range(6):
            parts.append(
                f'<rect x="{CX - 50}" y="{38 + index * 14}" width="100" height="6.5" fill="{shadow}" opacity="0.55"/>'
            )
        parts.append("</g></g>")
    elif feat == "dappled":
        parts.append('<g clip-path="url(#head)">')
        for cx, cy, rx, ry in ((58, 54, 13, 8), (92, 66, 11, 7), (68, 88, 14, 9), (100, 96, 10, 6), (54, 100, 9, 6)):
            parts.append(
                f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" fill="{shadow}" opacity="0.42" '
                f'filter="url(#med)"/>'
            )
        parts.append("</g>")
    elif feat == "caustics":
        parts.append('<g clip-path="url(#head)">')
        for index in range(4):
            y = 80 + index * 9
            parts.append(
                f'<path d="M40 {y} Q52 {y - 6} 64 {y} T88 {y} T112 {y}" stroke="#e8fbff" stroke-width="1.6" '
                f'fill="none" opacity="0.55"/>'
            )
        parts.append("</g>")

    if rim:
        parts.append(
            f'<path d="{HEAD_PATH}" fill="none" stroke="#fff6e6" stroke-width="3.2" opacity="0.92" '
            f'clip-path="url(#rim)"/>'
        )

    # 右上角俯视灯位小图
    ix, iy, ir = 134.0, 26.0, 15.0
    lx = ix + ir * math.sin(az)
    ly = iy + ir * math.cos(az)
    parts.append('<rect x="112" y="4" width="44" height="44" rx="6" fill="#0e0e0e" opacity="0.86"/>')
    parts.append(f'<circle cx="{ix}" cy="{iy}" r="5" fill="#cfc6ba"/>')
    parts.append(f'<rect x="{ix - 3.2}" y="{iy + 11.5}" width="6.4" height="5.5" rx="1.2" fill="#8c8c8c"/>')
    parts.append(f'<line x1="{lx:.1f}" y1="{ly:.1f}" x2="{ix}" y2="{iy}" stroke="#ffd27a" stroke-width="1.2" opacity="0.6"/>')
    parts.append(f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="3.4" fill="#ffd27a"/>')

    parts.append("</svg>")
    return "".join(parts)

# ───────────────────────── 俯视布光图 ─────────────────────────

def rig_svg(d: dict) -> str:
    parts = svg_open()
    parts.append(f'<rect width="{SIZE}" height="{SIZE}" fill="#1b1b1b"/>')
    parts.append('<circle cx="80" cy="76" r="60" fill="none" stroke="#333333" stroke-width="1" stroke-dasharray="3 4"/>')
    for light in d.get("lights", []):
        az, el, role = light[0], light[1], light[2]
        color = ROLE_COLOR.get(role, "#ffd27a")
        rad = math.radians(az)
        radius = 56.0
        x = 80 + radius * math.sin(rad)
        y = 76 + radius * math.cos(rad)
        spread = 9.0 + 6.0 * math.cos(math.radians(el))
        dx, dy = 80 - x, 76 - y
        length = math.hypot(dx, dy) or 1.0
        px, py = -dy / length * spread, dx / length * spread
        parts.append(
            f'<path d="M{x:.1f} {y:.1f} L{80 + px:.1f} {76 + py:.1f} L{80 - px:.1f} {76 - py:.1f} Z" '
            f'fill="{color}" opacity="0.16"/>'
        )
        parts.append(f'<line x1="{x:.1f}" y1="{y:.1f}" x2="80" y2="76" stroke="{color}" stroke-width="1.4" opacity="0.7"/>')
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{color}"/>')
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="none" stroke="#1b1b1b" stroke-width="1.5"/>')
    parts.append('<circle cx="80" cy="76" r="15" fill="#cfc6ba"/>')
    parts.append('<path d="M80 91 L76 85 L84 85 Z" fill="#8f867a"/>')
    parts.append('<rect x="68" y="134" width="24" height="15" rx="3" fill="#7a7a7a"/>')
    parts.append('<rect x="74" y="127" width="12" height="8" rx="2" fill="#9a9a9a"/>')
    parts.append("</svg>")
    return "".join(parts)


# ───────────────────────── 器材图标 ─────────────────────────

def _icon_softbox() -> str:
    return (
        '<path d="M46 44 L114 44 L104 96 L56 96 Z" fill="#f4efe6"/>'
        '<path d="M52 50 L108 50 L100 90 L60 90 Z" fill="#ffffff"/>'
        '<rect x="76" y="96" width="8" height="14" fill="#6b6b6b"/>'
        '<path d="M60 118 L100 118" stroke="#6b6b6b" stroke-width="3" stroke-linecap="round"/>'
        '<path d="M80 110 L80 118" stroke="#6b6b6b" stroke-width="3"/>'
    )


def _icon_strip() -> str:
    return (
        '<rect x="62" y="26" width="36" height="104" rx="4" fill="#f4efe6"/>'
        '<rect x="67" y="31" width="26" height="94" rx="3" fill="#ffffff"/>'
        '<rect x="77" y="130" width="6" height="12" fill="#6b6b6b"/>'
    )


def _icon_octa() -> str:
    points = "80,28 116,43 131,79 116,115 80,130 44,115 29,79 44,43"
    return (
        f'<polygon points="{points}" fill="#f4efe6"/>'
        '<polygon points="80,38 108,49 120,79 108,109 80,120 52,109 40,79 52,49" fill="#ffffff"/>'
    )


def _icon_umbrella() -> str:
    return (
        '<path d="M28 92 A52 52 0 0 1 132 92 Z" fill="#f4efe6"/>'
        '<path d="M40 92 A40 40 0 0 1 120 92 Z" fill="#ffffff"/>'
        '<path d="M80 92 L80 136" stroke="#6b6b6b" stroke-width="3"/>'
        '<path d="M80 92 L48 60 M80 92 L112 60 M80 92 L80 44" stroke="#c9c9c9" stroke-width="1.2"/>'
    )


def _icon_chinaball() -> str:
    return (
        '<circle cx="80" cy="78" r="46" fill="#f4efe6"/>'
        '<circle cx="80" cy="78" r="38" fill="#ffffff"/>'
        '<path d="M80 32 L80 124 M52 46 L52 110 M108 46 L108 110 M40 60 L40 96 M120 60 L120 96" '
        'stroke="#d8d8d8" stroke-width="1.4"/>'
        '<rect x="77" y="124" width="6" height="12" fill="#6b6b6b"/>'
    )


def _icon_scrim() -> str:
    lines = "".join(
        f'<path d="M{44 + i * 12} 34 L{44 + i * 12} 118" stroke="#bdbdbd" stroke-width="1"/>'
        for i in range(7)
    ) + "".join(
        f'<path d="M44 {34 + i * 12} L116 {34 + i * 12}" stroke="#bdbdbd" stroke-width="1"/>'
        for i in range(8)
    )
    return (
        '<rect x="44" y="34" width="72" height="84" rx="3" fill="#f4efe6" opacity="0.35"/>'
        + lines
        + '<circle cx="80" cy="18" r="7" fill="#ffd27a"/>'
        '<path d="M80 26 L64 40 M80 26 L96 40" stroke="#ffd27a" stroke-width="1.5" opacity="0.7"/>'
    )


def _icon_beautydish() -> str:
    return (
        '<circle cx="80" cy="74" r="44" fill="#f4efe6"/>'
        '<circle cx="80" cy="74" r="34" fill="#ffffff"/>'
        '<circle cx="80" cy="74" r="10" fill="#b9b9b9"/>'
        '<rect x="77" y="118" width="6" height="14" fill="#6b6b6b"/>'
    )


def _icon_bounce() -> str:
    return (
        '<rect x="92" y="30" width="12" height="96" rx="2" fill="#f4efe6" transform="rotate(14 98 78)"/>'
        '<circle cx="34" cy="44" r="8" fill="#ffd27a"/>'
        '<path d="M42 48 L92 84" stroke="#ffd27a" stroke-width="2" opacity="0.8"/>'
        '<path d="M92 84 L44 112" stroke="#ffffff" stroke-width="2" opacity="0.65" stroke-dasharray="4 4"/>'
    )


def _icon_snoot() -> str:
    return (
        '<path d="M56 26 L104 26 L92 74 L68 74 Z" fill="#6b6b6b"/>'
        '<path d="M68 74 L92 74 L84 104 L76 104 Z" fill="#4a4a4a"/>'
        '<path d="M76 104 L84 104 L96 146 L64 146 Z" fill="#ffd27a" opacity="0.55"/>'
    )


def _icon_grid() -> str:
    cells = []
    for row in range(5):
        for col in range(5):
            x = 44 + col * 15 + (7.5 if row % 2 else 0)
            y = 36 + row * 13
            cells.append(f'<circle cx="{x}" cy="{y}" r="6.2" fill="#f4efe6" opacity="0.85"/>')
    return "".join(cells)


def _icon_flag() -> str:
    return (
        '<circle cx="36" cy="52" r="9" fill="#ffd27a"/>'
        '<path d="M45 56 L96 84" stroke="#ffd27a" stroke-width="2" opacity="0.8"/>'
        '<rect x="92" y="38" width="10" height="84" rx="2" fill="#0a0a0a" stroke="#8a8a8a" stroke-width="1.5"/>'
        '<path d="M92 84 L124 100" stroke="#ffd27a" stroke-width="2" opacity="0.35" stroke-dasharray="4 4"/>'
    )


def _icon_gobo() -> str:
    slots = "".join(
        f'<rect x="50" y="{34 + i * 13}" width="60" height="6" rx="2" fill="#f4efe6"/>'
        for i in range(6)
    )
    return (
        '<rect x="42" y="26" width="76" height="86" rx="4" fill="#161616" stroke="#8a8a8a" stroke-width="1.5"/>'
        + slots
        + '<path d="M52 122 L108 122 M52 134 L108 134 M52 146 L108 146" stroke="#ffd27a" stroke-width="3" opacity="0.45"/>'
    )


def _icon_fresnel() -> str:
    return (
        '<rect x="40" y="48" width="56" height="56" rx="6" fill="#6b6b6b"/>'
        '<circle cx="68" cy="76" r="22" fill="#f4efe6"/>'
        '<circle cx="68" cy="76" r="15" fill="#ffffff"/>'
        '<circle cx="68" cy="76" r="7" fill="#e0e0e0"/>'
        '<path d="M96 58 L146 40 L146 112 L96 94 Z" fill="#ffd27a" opacity="0.45"/>'
    )


def _icon_practical() -> str:
    return (
        '<path d="M58 30 L102 30 L112 56 L48 56 Z" fill="#6b6b6b"/>'
        '<circle cx="80" cy="68" r="13" fill="#ffe9a8"/>'
        '<path d="M80 84 L80 130" stroke="#6b6b6b" stroke-width="3"/>'
        '<path d="M62 130 L98 130" stroke="#6b6b6b" stroke-width="3" stroke-linecap="round"/>'
        '<circle cx="80" cy="68" r="30" fill="#ffd27a" opacity="0.18"/>'
    )


def _icon_mirror() -> str:
    return (
        '<circle cx="34" cy="48" r="8" fill="#ffd27a"/>'
        '<path d="M42 52 L100 96" stroke="#ffd27a" stroke-width="2.2" opacity="0.85"/>'
        '<rect x="96" y="34" width="8" height="100" rx="2" fill="#d8ecff" transform="rotate(18 100 84)"/>'
        '<path d="M100 96 L48 128" stroke="#ffffff" stroke-width="2.2" opacity="0.7" stroke-dasharray="5 4"/>'
    )


def _icon_water() -> str:
    waves = "".join(
        f'<path d="M24 {y} Q40 {y - 8} 56 {y} T88 {y} T120 {y} T152 {y}" stroke="#8fd0ff" stroke-width="2" fill="none" opacity="0.8"/>'
        for y in (104, 118, 132)
    )
    return (
        '<circle cx="40" cy="40" r="9" fill="#ffd27a"/>'
        '<path d="M46 46 L76 100" stroke="#ffd27a" stroke-width="2" opacity="0.8"/>'
        + waves
        + '<path d="M76 100 L124 66" stroke="#ffffff" stroke-width="2" opacity="0.6" stroke-dasharray="5 4"/>'
    )


ICONS = {
    "softbox": _icon_softbox, "strip": _icon_strip, "octa": _icon_octa, "umbrella": _icon_umbrella,
    "chinaball": _icon_chinaball, "scrim": _icon_scrim, "beautydish": _icon_beautydish,
    "bounce": _icon_bounce, "snoot": _icon_snoot, "grid": _icon_grid, "flag": _icon_flag,
    "gobo": _icon_gobo, "fresnel": _icon_fresnel, "practical": _icon_practical,
    "mirror": _icon_mirror, "water": _icon_water,
}


def icon_svg(d: dict) -> str:
    parts = svg_open()
    parts.append(f'<rect width="{SIZE}" height="{SIZE}" fill="#1b1b1b"/>')
    parts.append(ICONS[d["n"]]())
    parts.append("</svg>")
    return "".join(parts)


# ───────────────────────── 影子软硬 ─────────────────────────

def shadow_svg(d: dict) -> str:
    blur = clamp(float(d.get("blur", 0.5)), 0.0, 1.0)
    beam = d.get("beam", "none")
    parts = svg_open(
        '<radialGradient id="ball" cx="0.42" cy="0.35" r="0.8">'
        '<stop offset="0" stop-color="#ffffff"/><stop offset="0.6" stop-color="#cfcfcf"/>'
        '<stop offset="1" stop-color="#6e6e6e"/></radialGradient>'
    )
    parts.append(f'<rect width="{SIZE}" height="{SIZE}" fill="#1b1b1b"/>')
    parts.append('<rect x="0" y="112" width="160" height="48" fill="#2a2a2a"/>')

    if beam == "spot":
        parts.append('<path d="M26 24 L78 60 L52 96 Z" fill="#ffd27a" opacity="0.22"/>')
    elif beam == "flood":
        parts.append('<path d="M26 24 L136 70 L24 118 Z" fill="#ffd27a" opacity="0.16"/>')
    elif beam == "area":
        parts.append('<rect x="14" y="20" width="64" height="12" rx="3" fill="#ffd27a" opacity="0.8"/>')
        parts.append('<path d="M14 32 L78 32 L132 112 L24 112 Z" fill="#ffd27a" opacity="0.14"/>')
    elif beam == "point":
        parts.append('<circle cx="26" cy="24" r="4" fill="#ffd27a"/>')
        for angle in range(0, 360, 30):
            rad = math.radians(angle)
            parts.append(
                f'<line x1="{26 + 7 * math.cos(rad):.1f}" y1="{24 + 7 * math.sin(rad):.1f}" '
                f'x2="{26 + 13 * math.cos(rad):.1f}" y2="{24 + 13 * math.sin(rad):.1f}" stroke="#ffd27a" stroke-width="1.2" opacity="0.7"/>'
            )
    else:
        parts.append('<circle cx="26" cy="24" r="6" fill="#ffd27a"/>')

    parts.append(
        f'<ellipse cx="96" cy="116" rx="{46 - blur * 10:.1f}" ry="{10 - blur * 2:.1f}" fill="#000000" '
        f'opacity="{0.82 - blur * 0.3:.2f}" filter="url(#{"soft" if blur > 0.6 else "med" if blur > 0.2 else "hard"})"/>'
    )
    parts.append('<circle cx="62" cy="88" r="24" fill="url(#ball)"/>')
    parts.append("</svg>")
    return "".join(parts)


BUILDERS = {"face": face_svg, "rig": rig_svg, "icon": icon_svg, "shadow": shadow_svg}


def main() -> int:
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    written = 0
    skipped = 0
    for entry in list(catalog["items"]) + list(catalog["styles"]):
        spec = entry.get("d")
        thumb = entry.get("thumb", "")
        if not spec or not thumb.endswith(".svg"):
            skipped += 1
            continue
        builder = BUILDERS.get(spec.get("k"))
        if builder is None:
            print(f"未知示意图类型：{entry['id']} {spec}")
            return 1
        target = OUT / thumb
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(builder(spec), encoding="utf-8")
        written += 1
    print(f"已生成 {written} 个 SVG，跳过 {skipped} 个（样张类或无示意图）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
