#!/usr/bin/env python3
"""Build README.md, README_zh.md, light/dark SVG figures, and site/index.html from data/.

    python3 scripts/build.py          # generate all outputs
    python3 scripts/build.py --check  # exit 1 if any generated file or asset link is out of date

Inputs:  data/taxonomy.json, data/works.json, data/milestones.json, data/resources.json,
         scripts/readme_template.md, scripts/readme_zh_template.md, assets/logo-{light,dark}.svg.
Outputs: README.md, README_zh.md, assets/figures/*-{light,dark}.svg, and site/index.html.
Uses only the Python standard library.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIGURES = ROOT / "assets" / "figures"
TEMPLATE_EN = ROOT / "scripts" / "readme_template.md"
TEMPLATE_ZH = ROOT / "scripts" / "readme_zh_template.md"
README_EN = ROOT / "README.md"
README_ZH = ROOT / "README_zh.md"
DOC_BENCH_ZH = ROOT / "docs" / "benchmarks_zh.md"
DOC_DATA_ZH = ROOT / "docs" / "datasets_zh.md"
SITE = ROOT / "site" / "index.html"

FONT = "-apple-system, BlinkMacSystemFont, 'PingFang SC', 'Segoe UI', Helvetica, Arial, sans-serif"

GRADIENTS = {
    "benchmark": ("#f59e0b", "#ea580c"),
    "dataset": ("#06b6d4", "#2563eb"),
    "accent": ("#4f46e5", "#7c3aed"),
}

SOURCE_BADGES = {
    "real-robot": ("R", "#dc2626"),
    "scan-rgbd": ("3D", "#0284c7"),
    "physics-sim": ("S", "#7c3aed"),
    "cad-code": ("C", "#0d9488"),
    "ego-video": ("V", "#d97706"),
    "gui-tool": ("UI", "#2563eb"),
}

RETENTION_EN = {
    "core": "",
    "scoped": "Scoped",
    "trimmed": "Trimmed",
    "pipeline": "Pipeline",
    "framework": "Harness",
}

RETENTION_ZH = {
    "core": "核心保留",
    "scoped": "专项裁剪",
    "trimmed": "大幅裁剪",
    "pipeline": "造数管线",
    "framework": "评测套件",
}


class DataError(Exception):
    """Raised when data/ files or asset links fail validation."""


@dataclass(frozen=True)
class Theme:
    name: str
    text: str
    muted: str
    surface: str
    row: str
    line: str
    accent: str
    soft: str


LIGHT = Theme("light", "#1f2328", "#59636e", "#ffffff", "#f6f8fa", "#d0d7de", "#4f46e5", "#eef2ff")
DARK = Theme("dark", "#e6edf3", "#9198a1", "#0d1117", "#161b22", "#30363d", "#818cf8", "#1e1b4b")


# --------------------------------------------------------------------------- data loading & validation


def load() -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    taxonomy = json.loads((DATA / "taxonomy.json").read_text(encoding="utf-8"))
    works = json.loads((DATA / "works.json").read_text(encoding="utf-8"))
    milestones_raw = json.loads((DATA / "milestones.json").read_text(encoding="utf-8"))["milestones"]
    resources = json.loads((DATA / "resources.json").read_text(encoding="utf-8"))
    validate(taxonomy, works, milestones_raw, resources)
    by_id = {w["id"]: w for w in works}
    milestones = [{**by_id[m["id"]], "month": m["month"], "keyword": m["keyword"], "keyword_zh": m["keyword_zh"]}
                  for m in milestones_raw]
    return taxonomy, works, milestones, resources


def validate(taxonomy: dict[str, Any], works: list[dict[str, Any]],
             milestones: list[dict[str, Any]], resources: dict[str, Any]) -> None:
    cats = {c["key"]: c for c in taxonomy["categories"]}
    groups = {g["key"]: g for g in taxonomy["groups"]}
    src_keys = {s["key"] for s in taxonomy["source_tags"]}
    dim_keys = {d["key"] for d in taxonomy["eval_dims"]}
    seen_ids: set[str] = set()
    req_fields = ("id", "code_id", "name", "name_zh", "year", "venue", "institution", "kind", "category",
                  "subcategory", "source_tag", "eval_dims", "case_image", "scale_en", "io_en", "metric_en",
                  "how_en", "scale_zh", "source_zh", "annotation_zh", "feature_zh", "io_in_zh", "io_out_zh",
                  "case_fig_zh")
    for idx, w in enumerate(works):
        where = f"works.json[{idx}] ({w.get('id', '?')})"
        missing = [k for k in req_fields if k not in w or w[k] in (None, "")]
        if missing:
            raise DataError(f"{where}: missing {', '.join(missing)}")
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", w["id"]):
            raise DataError(f"{where}: id must be lowercase alphanumeric/hyphen slug")
        if w["id"] in seen_ids:
            raise DataError(f"{where}: duplicate id {w['id']!r}")
        seen_ids.add(w["id"])
        cat = cats.get(w["category"])
        if cat is None:
            raise DataError(f"{where}: unknown category {w['category']!r}")
        if w["kind"] not in groups[cat["group"]]["kinds"]:
            raise DataError(f"{where}: kind {w['kind']!r} incompatible with category {w['category']!r}")
        valid_subs = {s["key"] for s in cat["subcategories"]}
        if w["subcategory"] not in valid_subs:
            raise DataError(f"{where}: subcategory {w['subcategory']!r} not in {sorted(valid_subs)}")
        if w["source_tag"] not in src_keys:
            raise DataError(f"{where}: unknown source_tag {w['source_tag']!r}")
        bad_dims = set(w["eval_dims"]) - dim_keys
        if bad_dims:
            raise DataError(f"{where}: unknown eval_dims {sorted(bad_dims)}")
        if not any(w.get(k) for k in ("paper", "code", "data", "project")):
            raise DataError(f"{where}: must provide at least one of paper, code, data, project")
        if not (ROOT / w["case_image"]).is_file():
            raise DataError(f"{where}: case_image {w['case_image']!r} does not exist")

    for idx, m in enumerate(milestones):
        if m.get("id") not in seen_ids:
            raise DataError(f"milestones.json[{idx}]: unknown work id {m.get('id')!r}")
        if not m.get("keyword") or not m.get("keyword_zh") or not re.fullmatch(r"\d{4}-\d{2}", m.get("month", "")):
            raise DataError(f"milestones.json[{idx}]: requires YYYY-MM month, keyword, and keyword_zh")

    for idx, plat in enumerate(resources.get("platforms", [])):
        if not all(plat.get(k) for k in ("name", "name_zh", "key", "url", "note", "note_zh")):
            raise DataError(f"resources.json platforms[{idx}]: missing fields")


def by_category(taxonomy: dict[str, Any], works: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Preserve curated priority order within each category."""
    grouped: dict[str, list[dict[str, Any]]] = {c["key"]: [] for c in taxonomy["categories"]}
    for w in works:
        grouped[w["category"]].append(w)
    return grouped


# --------------------------------------------------------------------------- SVG primitives


def esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def text(x: float, y: float, value: str, size: float, fill: str, weight: int = 400,
         anchor: str = "start", extra: str = "") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-family="{FONT}" '
        f'font-size="{size}" font-weight="{weight}" fill="{fill}"{extra}>{esc(value)}</text>'
    )


def text_width(value: str, size: float, bold: bool = False) -> float:
    """Estimated pixel width supporting mixed ASCII and CJK strings."""
    units = 0.0
    for ch in value:
        if ord(ch) > 127:
            units += 1.02 if ch not in "·—–" else 0.65
        elif ch == " ":
            units += 0.28
        elif ch in "il.,:;'|!":
            units += 0.26
        elif ch.isupper() or ch in "mwMW@%&":
            units += 0.68
        elif ch.isdigit():
            units += 0.58
        else:
            units += 0.53
    return units * size * (1.10 if bold else 1.03)


def fit(value: str, width: float, size: float, bold: bool = False) -> str:
    if text_width(value, size, bold) <= width:
        return value
    while value and text_width(value + "…", size, bold) > width:
        value = value[:-1]
    return value.rstrip() + "…"


def wrap(value: str, width: float, size: float, bold: bool = False, lines: int = 2) -> list[str]:
    if lines == 1 or text_width(value, size, bold) <= width:
        return [fit(value, width, size, bold)]
    has_cjk = any(ord(ch) > 127 for ch in value)
    if not has_cjk and " " in value:
        words = value.split(" ")
        for cut in range(len(words) - 1, 0, -1):
            first = " ".join(words[:cut])
            if text_width(first, size, bold) <= width:
                return [first] + wrap(" ".join(words[cut:]), width, size, bold, lines - 1)
    # Character-level wrap for CJK or long tokens
    for cut in range(len(value) - 1, 0, -1):
        first = value[:cut]
        if text_width(first, size, bold) <= width:
            return [first.rstrip()] + wrap(value[cut:].lstrip(), width, size, bold, lines - 1)
    return [fit(value, width, size, bold)]


def gradient_defs(prefix: str) -> str:
    return "".join(
        f'<linearGradient id="{prefix}-{key}" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0" stop-color="{a}"/><stop offset="1" stop-color="{b}"/></linearGradient>'
        for key, (a, b) in GRADIENTS.items()
    )


GLYPHS = {
    "cube": '<polygon points="12,3.5 20,8 20,16 12,20.5 4,16 4,8" {s}/><path d="M12,3.5v8.5M12,12l8,-4M12,12l-8,-4M12,12v8.5" {s}/>',
    "arm": '<path d="M5,19.5h14M9,19.5v-5l5,-6.5l4.5,3" {s}/><circle cx="9" cy="14.5" r="1.8" fill="#fff"/><circle cx="14" cy="8" r="1.8" fill="#fff"/>',
    "compass": '<circle cx="12" cy="12" r="8.2" {s}/><polygon points="10,10 16.2,7.8 14,14 7.8,16.2" fill="#fff"/>',
    "refresh": '<path d="M19,8A7.5,7.5 0 1,0 19.5,15M19,4v4.5h-4.5" {s}/>',
    "check": '<circle cx="12" cy="12" r="8.2" {s}/><path d="M8.3,12.3l2.6,2.6l5,-5.2" {s}/>',
    "shield": '<path d="M12,3.5l7.5,3.2v5.3c0,4.6-3.2,7.6-7.5,9c-4.3-1.4-7.5-4.4-7.5-9V6.7z" {s}/><path d="M12,8.5v4M12,15.8h0.01" {s}/>',
    "bulb": '<path d="M9,17.5h6M10,20.2h4M8.5,14.2A5.5,5.5 0 1,1 15.5,14.2c-.7.7-1.2,1.5-1.3,2.3H9.8c-.1-.8-.6-1.6-1.3-2.3z" {s}/>',
    "clock": '<circle cx="12" cy="12" r="8.2" {s}/><path d="M12,7.5v4.8l3.3,2" {s}/>',
    "scale": '<path d="M12,4v15.5M5.5,7.5h13M8.5,20h7M4,13.5l2.5,-6l2.5,6zM15,13.5l2.5,-6l2.5,6z" {s}/>',
    "globe": '<circle cx="12" cy="12" r="8.2" {s}/><ellipse cx="12" cy="12" rx="3.8" ry="8.2" {s}/><path d="M4.2,9.5h15.6M4.2,14.5h15.6" {s}/>',
    "terminal": '<rect x="3.5" y="4.5" width="17" height="15" rx="2.5" {s}/><path d="M7.5,9.5l3,2.5l-3,2.5M12.5,15h4" {s}/>',
    "layers": '<polygon points="12,4 20,8.5 12,13 4,8.5" {s}/><path d="M4,12.8l8,4.4l8,-4.4M4,16.8l8,4.2l8,-4.2" {s}/>',
    "target": '<circle cx="12" cy="12" r="7.5" {s}/><circle cx="12" cy="12" r="2.6" fill="#fff"/><path d="M12,2.8v3M12,18.2v3M2.8,12h3M18.2,12h3" {s}/>',
    "route": '<circle cx="6.5" cy="17.5" r="2.3" fill="#fff"/><circle cx="17.5" cy="6.5" r="2.3" fill="#fff"/><path d="M8.8,17.5h3.7a2.5,2.5 0 0,0 0,-5h-1a2.5,2.5 0 0,1 0,-5h3.7" {s}/>',
    "robot": '<rect x="5" y="7.5" width="14" height="11.5" rx="3" {s}/><path d="M12,4v3.5M9,12.5h.01M15,12.5h.01M9,16h6" {s}/><circle cx="9" cy="12.2" r="1.4" fill="#fff"/><circle cx="15" cy="12.2" r="1.4" fill="#fff"/>',
    "video": '<rect x="3.5" y="6" width="12.5" height="12" rx="2.2" {s}/><polygon points="16,10 20.5,7.5 20.5,16.5 16,14" fill="#fff"/>',
    "monitor": '<rect x="3.5" y="4.5" width="17" height="12" rx="2.2" {s}/><path d="M8.5,20h7M12,16.5V20" {s}/>',
    "hinge": '<rect x="4.5" y="4" width="15" height="16" rx="2.2" {s}/><path d="M12,4v16" {s}/><circle cx="12" cy="8.5" r="1.6" fill="#fff"/><circle cx="12" cy="15.5" r="1.6" fill="#fff"/>',
}


def glyph(name: str, x: float, y: float, size: float) -> str:
    stroke = 'fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"'
    body = GLYPHS[name].replace("{s}", stroke)
    return f'<g transform="translate({x:.1f},{y:.1f}) scale({size / 24:.4f})">{body}</g>'


def tile(x: float, y: float, size: float, fill: str, glyph_name: str | None = None, label: str | None = None) -> str:
    out = f'<rect x="{x:.1f}" y="{y:.1f}" width="{size:.1f}" height="{size:.1f}" rx="{size * 0.24:.1f}" fill="{fill}"/>'
    if glyph_name:
        inner = size * 0.62
        out += glyph(glyph_name, x + (size - inner) / 2, y + (size - inner) / 2, inner)
    if label:
        font = size * (0.44 if len(label) <= 1 else 0.36)
        out += (
            f'<text x="{x + size / 2:.1f}" y="{y + size / 2:.1f}" dy="0.35em" text-anchor="middle" '
            f'font-family="{FONT}" font-size="{font:.1f}" font-weight="700" fill="#ffffff">{esc(label)}</text>'
        )
    return out


def svg(width: float, height: float, body: str, defs: str = "") -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
        f'viewBox="0 0 {width:.0f} {height:.0f}"><defs>{defs}</defs>{body}</svg>\n'
    )


def logo_svg(theme: Theme, cx: float, cy: float, width: float) -> str:
    path = ROOT / "assets" / f"logo-{theme.name}.svg"
    src = path.read_text(encoding="utf-8").strip()
    box = re.search(r'viewBox="([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+)"', src)
    if not box:
        raise DataError(f"Invalid viewBox in {path}")
    vw, vh = float(box[3]), float(box[4])
    inner = re.sub(r"<title>.*?</title>", "", src[src.index(">") + 1:-len("</svg>")], flags=re.S)
    height = width * vh / vw
    return (
        f'<svg x="{cx - width / 2:.1f}" y="{cy - height / 2:.1f}" width="{width:.1f}" height="{height:.1f}" '
        f'viewBox="{box[1]} {box[2]} {box[3]} {box[4]}">{inner}</svg>'
    )


# --------------------------------------------------------------------------- 1. Overview Hero SVG


MDI = {
    "podium": "M12,7.09L14.45,8.58L13.8,5.77L16,3.89L13.11,3.64L12,1L10.87,3.64L8,3.89L10.18,5.77L9.5,8.58L12,7.09M15,23H9V10H15V23M7,23H1V17H7V23M23,23H17V13H23V23Z",
    "cube-scan": "M17,22V20H20V17H22V20.5A1.5,1.5 0 0,1 20.5,22H17M7,22H3.5A1.5,1.5 0 0,1 2,20.5V17H4V20H7V22M17,2H20.5A1.5,1.5 0 0,1 22,3.5V7H20V4H17V2M7,2V4H4V7H2V3.5A1.5,1.5 0 0,1 3.5,2H7M12,6.2L17,9V15L12,17.8L7,15V9L12,6.2Z",
    "robot": "M12,2A2,2 0 0,1 14,4C14,4.74 13.6,5.39 13,5.73V7H14A7,7 0 0,1 21,14H22A1,1 0 0,1 23,15V18A1,1 0 0,1 22,19H21V20A2,2 0 0,1 19,22H5A2,2 0 0,1 3,20V19H2A1,1 0 0,1 1,18V15A1,1 0 0,1 2,14H3A7,7 0 0,1 10,7H11V5.73C10.4,5.39 10,4.74 10,4A2,2 0 0,1 12,2M7.5,13A2.5,2.5 0 0,0 5,15.5A2.5,2.5 0 0,0 7.5,18A2.5,2.5 0 0,0 10,15.5A2.5,2.5 0 0,0 7.5,13M16.5,13A2.5,2.5 0 0,0 14,15.5A2.5,2.5 0 0,0 16.5,18A2.5,2.5 0 0,0 19,15.5A2.5,2.5 0 0,0 16.5,13Z",
    "code": "M8,3A2,2 0 0,0 6,5V9A2,2 0 0,1 4,11H3V13H4A2,2 0 0,1 6,15V19A2,2 0 0,0 8,21H10V19H8V14A2,2 0 0,0 6,12A2,2 0 0,0 8,10V5H10V3M16,3A2,2 0 0,1 18,5V9A2,2 0 0,0 20,11H21V13H20A2,2 0 0,0 18,15V19A2,2 0 0,1 16,21H14V19H16V14A2,2 0 0,1 18,12A2,2 0 0,1 16,10V5H14V3H16Z",
    "map": "M20.5,3L15,5.1L9,3L3.36,4.9A0.5,0.5 0 0,0 3,5.38V20.5A0.5,0.5 0 0,0 3.5,21L9,18.9L15,21L20.64,19.1A0.5,0.5 0 0,0 21,18.62V3.5A0.5,0.5 0 0,0 20.5,3M10,5.47L14,6.87V18.53L10,17.13V5.47Z",
}


def render_overview(taxonomy: dict[str, Any], groups: dict[str, list[dict[str, Any]]],
                    theme: Theme, works: list[dict[str, Any]], zh: bool = False) -> str:
    prefix = f"ov{theme.name}{'z' if zh else 'e'}"
    width, panel_w, row_h, pitch = 1280.0, 396.0, 42.0, 47.0
    left_x, card_x, card_w, right_x = 18.0, 464.0, 352.0, 866.0
    curve_col = "#818cf8" if theme is DARK else "#6366f1"
    cats = taxonomy["categories"]
    left = [c for c in cats if c["group"] == "benchmark"]
    right = [c for c in cats if c["group"] == "dataset"]
    top = 8.0
    left_h = 52.0 + len(left) * pitch
    right_h = 52.0 + len(right) * pitch
    total_h = max(left_h, right_h)
    right_top = top + (total_h - right_h) / 2
    mid_y = top + total_h / 2

    defs = [
        gradient_defs(prefix),
        f'<marker id="{prefix}-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
        f'<path d="M0,0 L10,5 L0,10 z" fill="{curve_col}"/></marker>',
    ]
    curves: list[str] = []
    body: list[str] = []

    def draw_panel(x: float, y0: float, h: float, hdr: str, items: list[dict[str, Any]], side: str) -> None:
        body.append(f'<rect x="{x}" y="{y0:.1f}" width="{panel_w}" height="{h:.1f}" rx="13" fill="{theme.surface}" stroke="{theme.line}"/>')
        body.append(text(x + 16, y0 + 28, hdr, 13, theme.muted, 700))
        for i, cat in enumerate(items):
            ry = y0 + 44 + i * pitch
            cy = ry + row_h / 2
            if side == "left":
                curves.append(
                    f'<path d="M{x + panel_w},{cy:.1f} C{x + panel_w + 26},{cy:.1f} {card_x - 26},{mid_y:.1f} {card_x},{mid_y:.1f}" '
                    f'fill="none" stroke="{curve_col}" stroke-width="1.35" stroke-opacity="0.72"/>'
                )
            else:
                curves.append(
                    f'<path d="M{card_x + card_w},{mid_y:.1f} C{card_x + card_w + 26},{mid_y:.1f} {x - 28},{cy:.1f} {x - 2},{cy:.1f}" '
                    f'fill="none" stroke="{curve_col}" stroke-width="1.35" stroke-opacity="0.78" marker-end="url(#{prefix}-arr)"/>'
                )
            body.append(f'<rect x="{x + 10}" y="{ry:.1f}" width="{panel_w - 20}" height="{row_h}" rx="9" fill="{theme.row}"/>')
            body.append(tile(x + 18, ry + 5, 32, f"url(#{prefix}-{cat['group']})", cat["glyph"]))
            short = cat["short_zh"] if zh else cat["short"]
            tag = cat["tagline_zh"] if zh else cat["tagline"]
            cnt_txt = f"{len(groups[cat['key']])} 项" if zh else f"{len(groups[cat['key']])} works"
            body.append(text(x + 58, ry + 18, fit(short, panel_w - 132, 13.5, True), 13.5, theme.text, 700))
            body.append(text(x + 58, ry + 34, fit(tag, panel_w - 132, 11), 11, theme.muted))
            body.append(text(x + panel_w - 18, ry + 25, cnt_txt, 11.5, theme.muted, 600, "end"))

    draw_panel(left_x, top, left_h,
               "评测基准 · 11 大类 (46 项)" if zh else "MEASURE · 11 BENCHMARK DOMAINS (46)", left, "left")
    draw_panel(right_x, right_top, right_h,
               "训练数据集 · 7 大类 (92 项)" if zh else "TRAIN · 7 DATASET DOMAINS (92)", right, "right")

    # Center card
    card_h = 312.0
    cy0 = mid_y - card_h / 2
    c_bg = "#1e2550" if theme is DARK else "#eef2ff"
    c_edge = "#a5b4fc" if theme is DARK else "#4f46e5"
    body.append(f'<rect x="{card_x}" y="{cy0:.1f}" width="{card_w}" height="{card_h}" rx="15" fill="{c_bg}" stroke="{c_edge}" stroke-width="1.7"/>')
    body.append(logo_svg(theme, card_x + card_w / 2, cy0 + 36, 310))
    sub_line = "138 项精校资产 · 18 大类 · 41 子类" if zh else f"{len(works)} curated works · 18 domains · 41 sub-tasks"
    body.append(text(card_x + card_w / 2, cy0 + 74, sub_line, 12, theme.muted, 500, "middle"))

    rows = (
        [
            ("podium", "评测基准", "46 项 · 空间/操控/安全/仿真"),
            ("cube-scan", "具身与空间", "47 项 · 公制 3D / 规划 / 动作"),
            ("code", "Sim 与孪生", "26 项 · URDF / USD / 动捕辨识"),
            ("robot", "工具与 CUA", "19+ 项 · 千万级 UI / 容器 RL"),
            ("map", "图例与核验", "138 张 Case 图 · HF 分片实测"),
        ]
        if zh else
        [
            ("podium", "Benchmarks", "46 suites · 21 capability tasks"),
            ("cube-scan", "Embodied & 3D", "47 corpora · spatial, CoT, VLA"),
            ("code", "Sim & Twins", "26 sets · URDF, Scan2Sim, SysID"),
            ("robot", "Tool & CUA", "19+ sets · 10M UI, OSWorld RL"),
            ("map", "Verified Map", "138 case figures · HF row audits"),
        ]
    )
    for i, (ic, lab, note) in enumerate(rows):
        ry = cy0 + 92 + i * 42
        body.append(
            f'<svg x="{card_x + 18}" y="{ry:.1f}" width="30" height="30" viewBox="0 0 48 48">'
            f'<rect width="48" height="48" rx="11" fill="url(#{prefix}-accent)"/>'
            f'<g fill="#ffffff" transform="translate(10 10) scale(1.1667)"><path d="{MDI[ic]}"/></g></svg>'
        )
        body.append(text(card_x + 58, ry + 20, lab, 13.5, theme.text, 700))
        body.append(text(card_x + 150, ry + 20, fit(note, card_w - 164, 11.5), 11.5, theme.muted))

    return svg(width, top + total_h + 14, "".join(curves) + "".join(body), "".join(defs))


# --------------------------------------------------------------------------- 2. Winding Roadmap SVG


def render_roadmap(milestones: list[dict[str, Any]], theme: Theme, zh: bool = False) -> str:
    prefix = f"rm{theme.name}{'z' if zh else 'e'}"
    cols, rows_n = 5, 4
    card_w, card_h, gx, gy = 212.0, 104.0, 22.0, 44.0
    pad_x, top_y = 48.0, 56.0
    width = pad_x * 2 + cols * card_w + (cols - 1) * gx
    height = top_y + rows_n * card_h + (rows_n - 1) * gy + 28.0
    road_stroke = "#6366f1" if theme is DARK else "#4f46e5"

    defs = gradient_defs(prefix)
    body: list[str] = [f'<rect x="0" y="0" width="{width:.0f}" height="{height:.0f}" rx="14" fill="{theme.surface}"/>']
    hdr = ("物理与通用智能体数据演进路线图（2015–2026 代表性里程碑）"
           if zh else "Selected Physical, Simulation & Generalist Agent Data Milestones (2015–2026)")
    legend_b = "橙色边框 = 评测基准" if zh else "Amber edge = Benchmark"
    legend_d = "青蓝边框 = 训练数据集" if zh else "Cyan-blue edge = Training Dataset"
    body.append(text(pad_x, 32, hdr, 14, theme.text, 700))
    body.append(text(width - pad_x, 32, f"● {legend_b}   ● {legend_d}", 11.5, theme.muted, 600, "end"))

    # Winding S-curve track across the 4 rows
    centers_y = [top_y + r * (card_h + gy) + card_h / 2 for r in range(rows_n)]
    left_turn_x = pad_x - 24
    right_turn_x = width - pad_x + 24
    path_cmds = [f"M{pad_x:.1f},{centers_y[0]:.1f}"]
    for r in range(rows_n):
        cy = centers_y[r]
        if r % 2 == 0:
            path_cmds.append(f"H{width - pad_x:.1f}")
            if r + 1 < rows_n:
                ny = centers_y[r + 1]
                rad = (ny - cy) / 2
                path_cmds.append(f"A{rad:.1f},{rad:.1f} 0 0,1 {width - pad_x:.1f},{ny:.1f}")
        else:
            path_cmds.append(f"H{pad_x:.1f}")
            if r + 1 < rows_n:
                ny = centers_y[r + 1]
                rad = (ny - cy) / 2
                path_cmds.append(f"A{rad:.1f},{rad:.1f} 0 0,0 {pad_x:.1f},{ny:.1f}")
    body.append(f'<path d="{" ".join(path_cmds)}" fill="none" stroke="{road_stroke}" stroke-width="4" stroke-opacity="0.32" stroke-linecap="round"/>')

    for idx, m in enumerate(milestones[: cols * rows_n]):
        r = idx // cols
        c = (idx % cols) if r % 2 == 0 else (cols - 1 - (idx % cols))
        x = pad_x + c * (card_w + gx)
        y = top_y + r * (card_h + gy)
        is_bench = m["kind"] == "benchmark"
        edge = "#ea580c" if is_bench else ("#38bdf8" if theme is DARK else "#0284c7")
        pill_bg = "#ea580c" if is_bench else "#0284c7"
        kind_lbl = ("基准" if is_bench else "数据") if zh else ("BENCH" if is_bench else "DATA")
        disp_name = m["name"]
        kw = m["keyword_zh"] if zh else m["keyword"]

        body.append(f'<g><title>{esc(m["name"])} · {esc(m["month"])}</title>')
        body.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{card_w:.1f}" height="{card_h:.1f}" rx="11" fill="{theme.row}" stroke="{edge}" stroke-width="1.6"/>')
        body.append(f'<rect x="{x + 10:.1f}" y="{y + 10:.1f}" width="58" height="19" rx="9.5" fill="{theme.surface}" stroke="{theme.line}"/>')
        body.append(text(x + 39, y + 23, m["month"], 10.5, theme.muted, 700, "middle"))
        body.append(f'<rect x="{x + card_w - 54:.1f}" y="{y + 10:.1f}" width="44" height="19" rx="9.5" fill="{pill_bg}"/>')
        body.append(text(x + card_w - 32, y + 23, kind_lbl, 10, "#ffffff", 700, "middle"))

        body.append(text(x + 11, y + 47, fit(disp_name, card_w - 22, 13, True), 13, theme.text, 700))
        body.append(text(x + 11, y + 63, fit(m["institution"], card_w - 22, 10.5), 10.5, theme.muted, 500))
        for kl_i, line in enumerate(wrap(kw, card_w - 22, 11, lines=2)):
            body.append(text(x + 11, y + 80 + kl_i * 14, line, 11, theme.text if kl_i == 0 else theme.muted, 500))
        body.append("</g>")

    return svg(width, height, "".join(body), defs)


# --------------------------------------------------------------------------- 3. Pillars SVG


def render_pillars(theme: Theme, zh: bool = False) -> str:
    pid = f"pil-{theme.name}-{'zh' if zh else 'en'}"
    cols = [
        ("#2563eb", "#06b6d4",
         "三维空间与具身认知" if zh else "3D Spatial & Embodied Brain",
         "公制尺度 · 9-DoF 框 · 多视角与记忆" if zh else "Metric scale · 9-DoF boxes · Multi-view & memory",
         "ScanNet/++ · ARKitScenes · Ego4D",
         "cube"),
        ("#ea580c", "#f59e0b",
         "机器人闭环控制与恢复" if zh else "Closed-Loop Action & Recovery",
         "双臂遥操 · 主动探索 · 失败回退与安全" if zh else "Bimanual VLA · Active probing · Failback & safety",
         "ALOHA · AgiBot · YAM · Franka",
         "arm"),
        ("#7c3aed", "#ec4899",
         "物理仿真与世界代码" if zh else "Runnable Sim & World Code",
         "URDF/USD 孪生 · 视频转世界 · 动捕 SysID" if zh else "URDF/USD twins · Video2World · Mocap SysID",
         "MuJoCo · Isaac · SAPIEN · Genesis",
         "terminal"),
        ("#0d9488", "#2563eb",
         "工具调用与 GUI 智能体" if zh else "Tool Use & Computer-Use (CUA)",
         "千万级 UI 定位 · 跨系统长程轨迹 · 容器 RL" if zh else "10M UI grounding · Multi-OS SFT · Docker RL",
         "Web DOM · OSWorld · Android · Python",
         "monitor"),
    ]
    w, h = 1120.0, 140.0
    defs = "".join(
        f'<linearGradient id="{pid}-g{i}" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0" stop-color="{ca}"/><stop offset="1" stop-color="{cb}"/></linearGradient>'
        for i, (ca, cb, *_) in enumerate(cols)
    )
    body = [f'<rect x="0" y="0" width="{w}" height="{h}" rx="14" fill="{theme.surface}"/>']
    cw, gap = 262.0, 16.0
    for i, (ca, _cb, title_s, desc_s, plat, gl) in enumerate(cols):
        x = 12 + i * (cw + gap)
        body.append(f'<rect x="{x}" y="10" width="{cw}" height="120" rx="12" fill="{theme.row}" stroke="{theme.line}" stroke-width="1.1"/>')
        body.append(tile(x + 14, 22, 40, f"url(#{pid}-g{i})", gl))
        body.append(text(x + 64, 39, fit(title_s, cw - 74, 13.5, True), 13.5, theme.text, 700))
        body.append(text(x + 64, 56, fit(plat, cw - 74, 11), 11, theme.muted, 500))
        body.append(f'<line x1="{x + 14}" y1="73" x2="{x + cw - 14}" y2="73" stroke="{theme.line}" stroke-width="1"/>')
        for k, ln in enumerate(wrap(desc_s, cw - 28, 11.5, lines=2)):
            body.append(text(x + 14, 93 + k * 15, ln, 11.5, theme.text, 500))
        tag_lbl = ["空间 · 常识 · 记忆", "控制 · 探索 · 安全", "仿真 · 孪生 · 辨识", "GUI · 工具 · 沙盒"][i] if zh else ["Spatial · VQA · Memory", "Control · Active · Safety", "Sim · Twins · SysID", "GUI · Tools · Sandbox"][i]
        body.append(text(x + 14, 118, f"● {tag_lbl}", 10.5, ca, 700))
    return svg(w, h, "".join(body), defs)


# --------------------------------------------------------------------------- 4. Taxonomy Flowchart SVG


def render_taxonomy(taxonomy: dict[str, Any], groups: dict[str, list[dict[str, Any]]],
                    theme: Theme, zh: bool = False) -> str:
    prefix = f"tx{theme.name}{'z' if zh else 'e'}"
    cats = {c["key"]: c for c in taxonomy["categories"]}
    group_info = {g["key"]: g for g in taxonomy["groups"]}

    def resolve_target(key: str) -> tuple[dict[str, Any], int]:
        if key in cats:
            c = cats[key]
            return {
                "group": c["group"],
                "glyph": c["glyph"],
                "short": c["short_zh"] if zh else c["short"],
                "delivers": c["delivers_zh"] if zh else c["delivers"],
            }, len(groups[key])
        members = [c for c in taxonomy["categories"] if c["group"] == key]
        g = group_info[key]
        return {
            "group": key,
            "glyph": members[0]["glyph"],
            "short": g["title_zh"] if zh else g["title"],
            "delivers": g["subtitle_zh"] if zh else g["subtitle"],
        }, sum(len(groups[c["key"]]) for c in members)

    width = 1120.0
    q_x, q_w, q_h, pitch = 44.0, 500.0, 44.0, 78.0
    card_x, card_h = q_x + q_w + 82.0, 66.0
    card_w = width - 20.0 - card_x

    defs = gradient_defs(prefix) + (
        f'<marker id="{prefix}-arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{theme.muted}"/></marker>'
    )
    body = [
        f'<rect x="0" y="0" width="{width}" height="9999" fill="{theme.surface}" opacity="0"/>',
        text(20, 26, "分类路由" if zh else "ROUTING", 12, theme.accent, 700),
        text(104, 26,
             "按顺序回答问题即可定位任意基准或训练数据集的唯一归属槽位。"
             if zh else "Follow the decision steps in order to place any benchmark or dataset into its canonical home.",
             12.5, theme.muted, 500),
    ]
    start_y = 42.0
    body.append(f'<rect x="{q_x + q_w / 2 - 64:.1f}" y="{start_y}" width="128" height="28" rx="14" fill="url(#{prefix}-accent)"/>')
    body.append(text(q_x + q_w / 2, start_y + 18.5, "任意数据/基准" if zh else "Any work", 12.5, "#ffffff", 700, "middle"))

    y = start_y + 28 + 26
    prev_bottom = start_y + 28
    stay_prev = "no"

    def draw_cat_card(cx: float, cy: float, card: dict[str, Any], count: int) -> str:
        out = [f'<rect x="{cx:.1f}" y="{cy:.1f}" width="{card_w:.1f}" height="{card_h:.1f}" rx="11" fill="{theme.row}" stroke="{theme.line}"/>']
        out.append(tile(cx + 10, cy + (card_h - 34) / 2, 34, f"url(#{prefix}-{card['group']})", card["glyph"]))
        bw = card_w - 54 - 52
        out.append(text(cx + 52, cy + 24, fit(card["short"], bw, 13.5, True), 13.5, theme.text, 700))
        for k, ln in enumerate(wrap(card["delivers"], bw, 11, lines=2)):
            out.append(text(cx + 52, cy + 41 + k * 14, ln, 11, theme.muted, 500))
        out.append(text(cx + card_w - 12, cy + 31, str(count), 16, theme.accent, 700, "end"))
        out.append(text(cx + card_w - 12, cy + 46, "项" if zh else "works", 10.5, theme.muted, 500, "end"))
        return "".join(out)

    def pill(px: float, py: float, label: str) -> str:
        lbl = ({"yes": "是", "no": "否"}[label]) if zh else label
        return (
            f'<rect x="{px - 17:.1f}" y="{py - 9.5:.1f}" width="34" height="19" rx="9.5" fill="{theme.surface}" stroke="{theme.line}"/>'
            + text(px, py + 4, lbl, 11, theme.muted, 700, "middle")
        )

    for i, q in enumerate(taxonomy["questions"]):
        cy = y + q_h / 2
        stay = "no" if q["exit"] == "yes" else "yes"
        body.append(f'<path d="M{q_x + q_w / 2:.1f},{prev_bottom:.1f} V{y - 2:.1f}" stroke="{theme.muted}" stroke-width="1.5" marker-end="url(#{prefix}-arr)"/>')
        if i > 0:
            body.append(pill(q_x + q_w / 2, (prev_bottom + y) / 2, stay_prev))
        body.append(f'<rect x="{q_x}" y="{y:.1f}" width="{q_w}" height="{q_h}" rx="11" fill="{theme.surface}" stroke="{theme.accent}" stroke-width="1.4"/>')
        body.append(f'<circle cx="{q_x + 22}" cy="{cy:.1f}" r="10.5" fill="{theme.accent}"/>')
        body.append(text(q_x + 22, cy + 4, str(i + 1), 11.5, "#ffffff", 700, "middle"))
        q_txt = q["ask_zh"] if zh else q["ask"]
        body.append(text(q_x + 42, cy + 4.5, fit(q_txt, q_w - 54, 13, True), 13, theme.text, 600))

        card, cnt = resolve_target(q["to"])
        body.append(f'<path d="M{q_x + q_w},{cy:.1f} H{card_x - 2:.1f}" stroke="{theme.muted}" stroke-width="1.5" marker-end="url(#{prefix}-arr)"/>')
        body.append(pill((q_x + q_w + card_x) / 2, cy, q["exit"]))
        body.append(draw_cat_card(card_x, cy - card_h / 2, card, cnt))

        if q.get("otherwise"):
            other, ocnt = resolve_target(q["otherwise"])
            oy = cy + pitch
            body.append(f'<path d="M{q_x + q_w / 2:.1f},{y + q_h:.1f} V{oy:.1f} H{card_x - 2:.1f}" fill="none" stroke="{theme.muted}" stroke-width="1.5" marker-end="url(#{prefix}-arr)"/>')
            body.append(pill((q_x + q_w + card_x) / 2, oy, stay))
            body.append(draw_cat_card(card_x, oy - card_h / 2, other, ocnt))
            y = oy + card_h / 2 + 28
        else:
            prev_bottom = y + q_h
            y += pitch
        stay_prev = stay

    # Compact 18-category overview grid below flowchart
    body.append(text(20, y, "18 大类全景索引" if zh else "ALL 18 CANONICAL CATEGORIES", 12, theme.accent, 700))
    body.append(text(210 if not zh else 135, y,
                     "橙色 = 11 类评测基准（46 项） · 青蓝色 = 7 类训练数据集（92 项）"
                     if zh else "Amber = 11 Benchmark domains (46) · Cyan-blue = 7 Training Dataset domains (92)",
                     12, theme.muted, 500))
    y += 14
    cols_g = 3
    gap_g = 10.0
    gw = (width - 40 - gap_g * (cols_g - 1)) / cols_g
    gh = 48.0
    all_cats = taxonomy["categories"]
    for idx, cat in enumerate(all_cats):
        gx = 20 + (idx % cols_g) * (gw + gap_g)
        gy = y + (idx // cols_g) * (gh + 8)
        body.append(f'<rect x="{gx:.1f}" y="{gy:.1f}" width="{gw:.1f}" height="{gh:.1f}" rx="10" fill="{theme.row}" stroke="{theme.line}"/>')
        body.append(tile(gx + 8, gy + 8, 32, f"url(#{prefix}-{cat['group']})", cat["glyph"]))
        sh = cat["short_zh"] if zh else cat["short"]
        tg = cat["tagline_zh"] if zh else cat["tagline"]
        body.append(text(gx + 48, gy + 21, fit(sh, gw - 90, 12.5, True), 12.5, theme.text, 700))
        body.append(text(gx + 48, gy + 37, fit(tg, gw - 90, 10.5), 10.5, theme.muted, 500))
        body.append(text(gx + gw - 10, gy + 29, str(len(groups[cat["key"]])), 14, theme.accent, 700, "end"))

    total_h = y + math.ceil(len(all_cats) / cols_g) * (gh + 8) + 10
    body[0] = f'<rect x="0" y="0" width="{width}" height="{total_h:.0f}" rx="14" fill="{theme.surface}"/>'
    return svg(width, total_h, "".join(body), defs)


# --------------------------------------------------------------------------- 5. Map SVGs (Benchmarks & Datasets)


def render_map(taxonomy: dict[str, Any], groups: dict[str, list[dict[str, Any]]],
               theme: Theme, group_key: str, zh: bool = False) -> str:
    prefix = f"mp{theme.name}{group_key[:2]}{'z' if zh else 'e'}"
    width, label_w, cols, chip_h, gap, pad = 1120.0, 236.0, 4, 36.0, 8.0, 12.0
    panel_x = 20.0 + label_w + 22.0
    panel_w = width - panel_x - 20.0
    chip_w = (panel_w - 2 * pad - (cols - 1) * gap) / cols
    body: list[str] = []
    y = 16.0

    for cat in taxonomy["categories"]:
        works = groups[cat["key"]]
        if cat["group"] != group_key or not works:
            continue
        subs = cat["subcategories"]
        blocks = [(s, [w for w in works if w["subcategory"] == s["key"]]) for s in subs]
        blocks = [(s, ws) for s, ws in blocks if ws]
        height = pad
        for _s, ws in blocks:
            height += 22 + math.ceil(len(ws) / cols) * (chip_h + gap)
        height += pad - gap

        body.append(f'<rect x="{panel_x:.1f}" y="{y:.1f}" width="{panel_w:.1f}" height="{height:.1f}" rx="14" fill="{theme.surface}" stroke="{theme.line}" stroke-width="1.2"/>')
        center = y + min(height / 2, 48.0)
        body.append(f'<rect x="20" y="{center - 44:.1f}" width="{label_w:.1f}" height="88" rx="14" fill="{theme.row}"/>')
        body.append(tile(32, center - 22, 44, f"url(#{prefix}-{cat['group']})", cat["glyph"]))
        cat_name = cat["short_zh"] if zh else cat["short"]
        lines = wrap(cat_name, label_w - 88, 14.5, True, lines=2)
        shift = 8 if len(lines) == 2 else 0
        for k, ln in enumerate(lines):
            body.append(text(86, center - 2 - shift + k * 17, ln, 14.5, theme.text, 700))
        yrs = sorted(w["year"] for w in works)
        yr_span = f"{yrs[0]}–{yrs[-1]}" if yrs[0] != yrs[-1] else str(yrs[0])
        cnt_lbl = f"{len(works)} 项 · {yr_span}" if zh else f"{len(works)} works · {yr_span}"
        body.append(text(86, center + 20 + shift / 2, cnt_lbl, 11.5, theme.muted, 500))
        body.append(f'<path d="M{20 + label_w:.1f},{center:.1f} H{panel_x:.1f}" stroke="{theme.line}" stroke-width="1.5"/>')

        cy = y + pad
        for sub, ws in blocks:
            sub_hdr = sub["title_zh"] if zh else sub["title"]
            body.append(text(panel_x + pad + 2, cy + 14, fit(sub_hdr, panel_w - 2 * pad - 8, 11.5, True), 11.5, theme.muted, 700))
            cy += 22
            for i, w in enumerate(ws):
                cx = panel_x + pad + (i % cols) * (chip_w + gap)
                ry = cy + (i // cols) * (chip_h + gap)
                b_txt, b_col = SOURCE_BADGES[w["source_tag"]]
                body.append(f'<rect x="{cx:.1f}" y="{ry:.1f}" width="{chip_w:.1f}" height="{chip_h:.1f}" rx="9" fill="{theme.row}"/>')
                body.append(f'<g><title>{esc(w["name"])} · {esc(w["institution"])} ({w["year"]})</title>')
                body.append(tile(cx + 7, ry + 7, 22, b_col, label=b_txt))
                disp = w["name"]
                body.append(text(cx + 35, ry + 22.5, fit(disp, chip_w - 35 - 32, 12.5, True), 12.5, theme.text, 600))
                body.append(text(cx + chip_w - 8, ry + 22.5, f"’{str(w['year'])[2:]}", 11, theme.muted, 500, "end"))
                body.append("</g>")
            cy += math.ceil(len(ws) / cols) * (chip_h + gap)
        y += height + 14

    # Legend bar at bottom
    leg_items = [
        ("R", "#dc2626", "真机/实验" if zh else "Real Robot/Lab"),
        ("3D", "#0284c7", "3D扫描/RGB-D" if zh else "3D Scan/RGB-D"),
        ("S", "#7c3aed", "物理仿真" if zh else "Physics Sim"),
        ("C", "#0d9488", "CAD/仿真代码" if zh else "CAD/Sim Code"),
        ("V", "#d97706", "第一视角/视频" if zh else "Ego/Web Video"),
        ("UI", "#2563eb", "GUI/工具沙盒" if zh else "GUI/OS/Tool"),
    ]
    lx = 24.0
    for code, col, lbl in leg_items:
        body.append(tile(lx, y + 2, 18, col, label=code))
        body.append(text(lx + 24, y + 15, lbl, 11.5, theme.muted, 600))
        lx += 168.0
    return svg(width, y + 28, "".join(body), gradient_defs(prefix))


# --------------------------------------------------------------------------- 6. Sources & Landscape Matrices


def render_sources_matrix(taxonomy: dict[str, Any], groups: dict[str, list[dict[str, Any]]],
                          theme: Theme, zh: bool = False) -> str:
    prefix = f"sr{theme.name}{'z' if zh else 'e'}"
    cats = taxonomy["categories"]
    sources = taxonomy["source_tags"]
    left, top, col, row = 288.0, 86.0, 134.0, 44.0
    width = left + col * len(sources) + 20.0
    height = top + row * len(cats) + 42.0
    body = [f'<rect x="0" y="0" width="{width}" height="{height}" rx="14" fill="{theme.surface}"/>']

    for i, s in enumerate(sources):
        x = left + i * col + col / 2
        lbl = s["label_zh"] if zh else s["label"]
        for k, ln in enumerate(wrap(lbl, col - 14, 12.5, True, lines=2)):
            body.append(text(x, top - 38 + k * 16, ln, 12.5, theme.text, 700, "middle"))

    counts = Counter((w["category"], w["source_tag"]) for c in cats for w in groups[c["key"]])
    biggest = max(counts.values()) if counts else 1

    for r, cat in enumerate(cats):
        y = top + r * row
        if r % 2 == 0:
            body.append(f'<rect x="12" y="{y:.1f}" width="{width - 24:.1f}" height="{row:.1f}" rx="9" fill="{theme.row}"/>')
        if r == 11:
            body.append(f'<line x1="12" y1="{y - 1:.1f}" x2="{width - 12:.1f}" y2="{y - 1:.1f}" stroke="{theme.accent}" stroke-width="1.4" stroke-dasharray="5 4"/>')
        body.append(tile(20, y + 7, 30, f"url(#{prefix}-{cat['group']})", cat["glyph"]))
        sh = cat["short_zh"] if zh else cat["short"]
        body.append(text(60, y + 27, fit(sh, left - 74, 13, True), 13, theme.text, 700))
        for i, s in enumerate(sources):
            n = counts.get((cat["key"], s["key"]), 0)
            cx, cy = left + i * col + col / 2, y + row / 2
            if n == 0:
                body.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.3" fill="{theme.muted}" fill-opacity="0.45"/>')
            else:
                rad = 8.5 + 10.5 * math.sqrt(n / biggest)
                body.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad:.1f}" fill="url(#{prefix}-{cat["group"]})"/>')
                body.append(text(cx, cy + 4.5, str(n), 12.5, "#ffffff", 700, "middle"))

    foot = ("每个圆内数字代表该类目（行）使用对应原始数据获取方式（列）的基准/数据集数量。"
            if zh else "Number of benchmarks & datasets per domain category (rows) and primary raw data provenance (columns).")
    body.append(text(20, height - 14, foot, 12, theme.muted))
    return svg(width, height, "".join(body), gradient_defs(prefix))


def render_evaluation(taxonomy: dict[str, Any], groups: dict[str, list[dict[str, Any]]],
                      theme: Theme, zh: bool = False) -> str:
    prefix = f"ev{theme.name}{'z' if zh else 'e'}"
    dims = taxonomy["eval_dims"]
    cats = taxonomy["categories"]
    left, top, col, row = 290.0, 132.0, 114.0, 44.0
    width = left + col * len(dims) + 24.0
    height = top + row * len(cats) + 42.0
    body = [f'<rect x="0" y="0" width="{width}" height="{height}" rx="14" fill="{theme.surface}"/>']

    for i, d in enumerate(dims):
        x = left + i * col + col / 2 - 4
        lbl = d["label_zh"] if zh else d["label"]
        body.append(
            f'<text transform="translate({x:.1f},{top - 14:.1f}) rotate(-32)" font-family="{FONT}" '
            f'font-size="12.5" font-weight="600" fill="{theme.text}">{esc(lbl)}</text>'
        )

    for r, cat in enumerate(cats):
        ws = groups[cat["key"]]
        y = top + r * row
        if r % 2 == 0:
            body.append(f'<rect x="12" y="{y:.1f}" width="{width - 24:.1f}" height="{row:.1f}" rx="9" fill="{theme.row}"/>')
        if r == 11:
            body.append(f'<line x1="12" y1="{y - 1:.1f}" x2="{width - 12:.1f}" y2="{y - 1:.1f}" stroke="{theme.accent}" stroke-width="1.4" stroke-dasharray="5 4"/>')
        body.append(tile(20, y + 7, 30, f"url(#{prefix}-{cat['group']})", cat["glyph"]))
        sh = cat["short_zh"] if zh else cat["short"]
        body.append(text(60, y + 27, fit(sh, left - 104, 13, True), 13, theme.text, 700))
        body.append(text(left - 14, y + 27, str(len(ws)), 12, theme.muted, 600, "end"))
        seen = Counter(t for w in ws for t in w["eval_dims"])
        for i, d in enumerate(dims):
            cx, cy = left + i * col + col / 2, y + row / 2
            share = seen.get(d["key"], 0) / len(ws)
            if share == 0:
                body.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.2" fill="{theme.muted}" fill-opacity="0.45"/>')
            else:
                body.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{3.5 + 13.5 * math.sqrt(share):.1f}" '
                            f'fill="url(#{prefix}-{cat["group"]})" fill-opacity="0.9"/>')

    foot = ("圆面积代表该大类内评测或监督对应能力维度的工作占比。"
            if zh else "Circle area indicates the share of works in each category covering that capability or supervision dimension.")
    body.append(text(20, height - 14, foot, 12, theme.muted))
    return svg(width, height, "".join(body), gradient_defs(prefix))


# --------------------------------------------------------------------------- Markdown README compilers


def cell(value: Any) -> str:
    return str(value or "").replace("|", "\\|").replace("\n", " ").strip()


def badge(label: str, color: str, url: str, logo: str, height: int = 24, logo_color: str = "white") -> str:
    return (
        f'<a href="{esc(url)}"><img src="https://img.shields.io/badge/-{label}-{color}?logo={logo}'
        f'&logoColor={logo_color}" height="{height}" alt="{label}"></a>'
    )


def links_column(work: dict[str, Any], height: int = 24) -> str:
    out = []
    if work.get("paper"):
        logo = "arxiv" if "arxiv.org" in work["paper"] else "readthedocs"
        out.append(badge("paper", "b31b1b", work["paper"], logo, height))
    if work.get("code"):
        out.append(badge("code", "181717", work["code"], "github", height))
    if work.get("data"):
        out.append(badge("data", "ffcc4d", work["data"], "huggingface", height, "black"))
    if work.get("project"):
        out.append(badge("page", "4f46e5", work["project"], "googlechrome", height))
    if work.get("case_image"):
        out.append(badge("case", "0d9488", work["case_image"], "icloud", height))
    return "<br>".join(out)


def primary_url(work: dict[str, Any]) -> str:
    return work.get("data") or work.get("project") or work.get("code") or work["paper"]


def badges_header(taxonomy: dict[str, Any], works: list[dict[str, Any]]) -> str:
    n_bench = sum(w["kind"] == "benchmark" for w in works)
    n_data = sum(w["kind"] == "dataset" for w in works)
    n_subs = sum(len(c["subcategories"]) for c in taxonomy["categories"])
    upd = taxonomy["updated"].replace("-", "--")
    items = [
        ("benchmarks", str(n_bench), "ea580c", "speedtest"),
        ("training_datasets", str(n_data), "0284c7", "databricks"),
        ("sub--categories", str(n_subs), "4f46e5", "bookstack"),
        ("case_previews", str(len(works)), "0d9488", "googlephotos"),
        ("updated", upd, "1f2328", "github"),
        ("license", "CC--BY--4.0", "475569", "creativecommons"),
    ]
    return "\n".join(
        f"![{k}](https://img.shields.io/badge/{k}-{v}-{c}?logo={logo}&logoColor=white)"
        for k, v, c, logo in items
    )


def milestone_table(taxonomy: dict[str, Any], milestones: list[dict[str, Any]], zh: bool = False) -> str:
    cats = {c["key"]: c for c in taxonomy["categories"]}
    if zh:
        lines = ["| 年份 | 名称 | 所属类目 | 里程碑贡献 | 链接 |", "|:-:|---|---|---|:-:|"]
    else:
        lines = ["| Year | Work | Category | Why it matters | Links |", "|:-:|---|---|---|:-:|"]
    for w in milestones:
        target = primary_url(w)
        nm = w["name_zh"] if zh else w["name"]
        cat_lbl = cats[w["category"]]["short_zh" if zh else "short"]
        kw = w["keyword_zh"] if zh else w["keyword"]
        meta = f"**{cell(w['venue']).replace(' ', '&nbsp;')}** · {cell(w['institution'])}"
        lines.append(f"| {w['year']} | [**{cell(nm)}**]({target}) <sub>{meta}</sub> | "
                     f"{cell(cat_lbl)} | {cell(kw)} | {links_column(w, height=22)} |")
    return "\n".join(lines)


def platforms_table(resources: dict[str, Any], works: list[dict[str, Any]], zh: bool = False) -> str:
    if zh:
        lines = ["| 平台 / 扫描集 / 仿真引擎 | 涉及条目数 | 核心能力与定位 |", "|---|:-:|---|"]
    else:
        lines = ["| Platform / Scanner / Engine | Works | Role in physical & generalist agent data |", "|---|:-:|---|"]
    rows = []
    for p in resources["platforms"]:
        cnt = sum(1 for w in works if p["key"] in w.get("simulators", []))
        rows.append((cnt, p))
    rows.sort(key=lambda x: -x[0])
    for cnt, p in rows:
        nm = p["name_zh"] if zh else p["name"]
        nt = p["note_zh"] if zh else p["note"]
        lines.append(f"| [**{cell(nm)}**]({p['url']}) | {cnt} | {cell(nt)} |")
    return "\n".join(lines)


def toc_block(taxonomy: dict[str, Any], groups: dict[str, list[dict[str, Any]]], zh: bool = False) -> str:
    lines = []
    for g in taxonomy["groups"]:
        g_anchor = "benchmarks" if g["key"] == "benchmark" else "datasets"
        g_title = f"{g['emoji']} {g['title_zh' if zh else 'title']}"
        lines.append(f"- [{g_title}](#{g_anchor})")
        for c in taxonomy["categories"]:
            if c["group"] != g["key"] or not groups[c["key"]]:
                continue
            ct = c["title_zh" if zh else "title"]
            lines.append(f"  - [{ct}](#cat-{c['key']}) <sub>{len(groups[c['key']])}</sub>")
    return "\n".join(lines)


def taxonomy_table(taxonomy: dict[str, Any], groups: dict[str, list[dict[str, Any]]], zh: bool = False) -> str:
    if zh:
        lines = ["| 大类名称 | 类型 | 交付与评测/监督核心 | 条目数 |", "|---|:-:|---|:-:|"]
    else:
        lines = ["| Category | Type | What it evaluates or delivers | Works |", "|---|:-:|---|:-:|"]
    for c in taxonomy["categories"]:
        ws = groups[c["key"]]
        if not ws:
            continue
        tp = ("基准" if c["group"] == "benchmark" else "训练集") if zh else ("Benchmark" if c["group"] == "benchmark" else "Dataset")
        ct = c["title_zh" if zh else "title"]
        dl = c["delivers_zh" if zh else "delivers"]
        lines.append(f"| [{cell(ct)}](#cat-{c['key']}) | {tp} | {cell(dl)} | {len(ws)} |")
    return "\n".join(lines)


def retention_pill(work: dict[str, Any], zh: bool = False) -> str:
    rb = work.get("retention_badge", "core")
    if zh:
        if rb == "core" and work["category"] != "d07-sim":
            return ""
        lbl = RETENTION_ZH.get(rb, "")
        return f" `[{lbl}]`" if lbl else ""
    lbl = RETENTION_EN.get(rb, "")
    return f" <code>[{lbl}]</code>" if lbl else ""


def entries_table_en(works: list[dict[str, Any]], group_key: str) -> str:
    col1 = "Benchmark" if group_key == "benchmark" else "Dataset"
    col2 = "Input → Output & Metric" if group_key == "benchmark" else "Scale · Input → Supervision Target"
    lines = [
        "<table>",
        f'<thead><tr><th width="31%">{col1}</th><th width="53%">{col2}</th><th width="16%">Links</th></tr></thead>',
        "<tbody>",
    ]
    for w in works:
        target = primary_url(w)
        pill = retention_pill(w, zh=False)
        meta = f"{w['venue']} · {w['institution']}"
        if group_key == "benchmark":
            desc = (f"<b>Scale:</b> {esc(w['scale_en'])}<br>"
                    f"<b>I/O:</b> {esc(w['io_en'])}<br>"
                    f"<b>Metric:</b> {esc(w['metric_en'])}")
        else:
            desc = (f"<b>Scale:</b> {esc(w['scale_en'])}<br>"
                    f"<b>I/O:</b> {esc(w['io_en'])}<br>"
                    f"<b>Focus:</b> {esc(w['metric_en'])}")
        lines.append(
            f'<tr><td><a href="{esc(target)}"><b>{esc(w["name"])}</b></a>{pill}'
            f'<br><sub>{esc(meta)}</sub></td>'
            f'<td>{desc}</td>'
            f'<td align="center">{links_column(w, height=24)}</td></tr>'
        )
    lines.extend(["</tbody>", "</table>"])
    return "\n".join(lines)


def entries_table_zh(works: list[dict[str, Any]], group_key: str) -> str:
    col1 = "评测基准" if group_key == "benchmark" else "训练数据集"
    col2 = "规模核验 · 输入 → 输出 · 评测指标" if group_key == "benchmark" else "规模核验 · 输入 → 输出 · 核心任务"
    lines = [
        "<table>",
        f'<thead><tr><th width="30%">{col1}</th><th width="54%">{col2}</th><th width="16%">直达链接</th></tr></thead>',
        "<tbody>",
    ]
    for w in works:
        target = primary_url(w)
        rb = w.get("retention_badge", "core")
        pill = f" <code>[{RETENTION_ZH[rb]}]</code>" if (rb != "core" or w["category"] == "d07-sim") else ""
        meta = f"{w['venue']} · {w['institution']}"
        scale_first = w["scale_zh"].splitlines()[0].lstrip("• ").strip()
        if group_key == "benchmark":
            desc = (f"{esc(scale_first)}<br>"
                    f"<b>输入→输出：</b>{esc(w['io_in_zh'])} → {esc(w['io_out_zh'])}<br>"
                    f"<b>🎯 指标：</b>{esc(w['metric_zh'])}")
        else:
            feat_first = w["feature_zh"].splitlines()[0].strip()
            desc = (f"{esc(scale_first)}<br>"
                    f"<b>输入→输出：</b>{esc(w['io_in_zh'])} → {esc(w['io_out_zh'])}<br>"
                    f"{esc(feat_first)}")
        lines.append(
            f'<tr><td><a href="{esc(target)}"><b>{esc(w["name_zh"])}</b></a>{pill}'
            f'<br><sub>{esc(meta)}</sub></td>'
            f'<td>{desc}</td>'
            f'<td align="center">{links_column(w, height=24)}</td></tr>'
        )
    lines.extend(["</tbody>", "</table>"])
    return "\n".join(lines)


def details_en(works: list[dict[str, Any]], taxonomy: dict[str, Any]) -> str:
    src_labels = {s["key"]: s["label"] for s in taxonomy["source_tags"]}
    items = [
        f"- **{w['name']}** (`{src_labels[w['source_tag']]}`) — {w['how_en']} "
        f"*([Case figure]({w['case_image']}))*"
        for w in works
    ]
    return (
        "<details>\n<summary><b>Data provenance, annotation &amp; key highlights</b></summary>\n\n"
        + "\n".join(items)
        + "\n\n</details>"
    )


def details_zh(works: list[dict[str, Any]], group_key: str) -> str:
    doc_link = "docs/benchmarks_zh.md" if group_key == "benchmark" else "docs/datasets_zh.md"
    blocks = []
    for w in works:
        src_line = " ； ".join(ln.lstrip("• ").strip() for ln in w["source_zh"].splitlines())
        ann_line = " ； ".join(ln.lstrip("• ").strip() for ln in w["annotation_zh"].splitlines())
        extra_scale = w["scale_zh"].splitlines()[1].lstrip("• ").strip() if len(w["scale_zh"].splitlines()) > 1 else ""
        hf_note = f"（{extra_scale}）" if extra_scale else ""
        blocks.append(
            f"- **{w['name_zh']}** `{w['code_id']}`{hf_note} — "
            f"**数据源：** {src_line} ｜ **标注：** {ann_line} ｜ "
            f"**图例：** {w['case_fig_zh']} *([Case 图]({w['case_image']}) · [完整卡片]({doc_link}#{w['id']}))*"
        )
    return (
        "<details>\n<summary><b>展开查看本类全部条目的：HF 分片实测 · 原始传感器/数据源 · 标注方法 · 图例说明</b></summary>\n\n"
        + "\n".join(blocks)
        + "\n\n</details>"
    )


def render_full_cards_zh(taxonomy: dict[str, Any], groups: dict[str, list[dict[str, Any]]], group_key: str) -> str:
    is_b = group_key == "benchmark"
    hdr = "📊 评测基准完整调研卡片手册（46 项）" if is_b else "📦 训练数据集完整调研卡片手册（92 项）"
    lines = [
        "<!-- Generated by scripts/build.py from data/. Do not edit by hand. -->",
        f"# {hdr}",
        "",
        "> 返回主页：[English Map (`README.md`)](../README.md) · [简体中文全景图谱 (`README_zh.md`)](../README_zh.md) · [交互检索站 (`site/index.html`)](../site/index.html)",
        "",
    ]
    for cat in taxonomy["categories"]:
        ws = groups[cat["key"]]
        if cat["group"] != group_key or not ws:
            continue
        lines.append(f"## {cat['title_zh']}")
        lines.append("")
        for sub in cat["subcategories"]:
            sws = [w for w in ws if w["subcategory"] == sub["key"]]
            if not sws:
                continue
            lines.append(f"### {sub['title_zh']}")
            lines.append("")
            for w in sws:
                lines.append(f'<a id="{w["id"]}"></a>')
                lines.append(f"#### [{w['code_id']}] {w['name_zh']} ({w['venue']} · {w['institution']})")
                lines.append("")
                lks = []
                if w["paper"]: lks.append(f"[Paper]({w['paper']})")
                if w["code"]: lks.append(f"[GitHub]({w['code']})")
                if w["data"]: lks.append(f"[HuggingFace]({w['data']})")
                if w["project"]: lks.append(f"[Website]({w['project']})")
                lines.append(f"**直达链接：** {' · '.join(lks)}")
                lines.append("")
                lines.append(f'<img src="../{w["case_image"]}" alt="{esc(w["name"])}" width="480">')
                lines.append("")
                lines.append(f"- **图例说明：** {w['case_fig_zh']}")
                lines.append(f"- **输入 → 输出：** `{w['io_in_zh']}` → `{w['io_out_zh']}`")
                for sl in w["scale_zh"].splitlines():
                    lines.append(f"- {sl.lstrip('• ').strip()}")
                for sr in w["source_zh"].splitlines():
                    lines.append(f"- {sr.lstrip('• ').strip()}")
                for an in w["annotation_zh"].splitlines():
                    lines.append(f"- {an.lstrip('• ').strip()}")
                for ft in w["feature_zh"].splitlines():
                    lines.append(f"- {ft.strip()}")
                if w["metric_zh"]:
                    lines.append(f"- **🎯 评测指标：** {w['metric_zh']}")
                lines.append("")
    return "\n".join(lines)


def render_sections(taxonomy: dict[str, Any], groups: dict[str, list[dict[str, Any]]],
                    group_key: str, zh: bool = False) -> str:
    blocks = []
    for cat in taxonomy["categories"]:
        ws = groups[cat["key"]]
        if cat["group"] != group_key or not ws:
            continue
        title = cat["title_zh" if zh else "title"]
        deliv = cat["delivers_zh" if zh else "delivers"]
        desc = cat["description_zh" if zh else "description"]
        lead = "评测/交付核心：" if zh else "Evaluates / Delivers:"
        parts = [
            f'<a id="cat-{cat["key"]}"></a>\n### {title}',
            f"> **{lead}** {deliv}.<br>\n> {desc}",
        ]
        for sub in cat["subcategories"]:
            sws = [w for w in ws if w["subcategory"] == sub["key"]]
            if not sws:
                continue
            parts.append(f"#### {sub['title_zh' if zh else 'title']}")
            parts.append(entries_table_zh(sws, group_key) if zh else entries_table_en(sws, group_key))
        parts.append(details_zh(ws, group_key) if zh else details_en(ws, taxonomy))
        back = "返回目录 ↑" if zh else "back to contents ↑"
        parts.append(f'<p align="right"><a href="#contents">{back}</a></p>')
        blocks.append("\n\n".join(parts))
    return "\n\n".join(blocks)


def render_readme_en(taxonomy: dict[str, Any], works: list[dict[str, Any]],
                     milestones: list[dict[str, Any]], resources: dict[str, Any]) -> str:
    groups = by_category(taxonomy, works)
    replacements = {
        "BADGES": badges_header(taxonomy, works),
        "N_WORKS": str(len(works)),
        "N_BENCH": str(sum(w["kind"] == "benchmark" for w in works)),
        "N_TRAIN": str(sum(w["kind"] == "dataset" for w in works)),
        "NEWS": "\n".join(f"- **{n['date']}** — {n['text']}" for n in resources["news"]),
        "MILESTONES": milestone_table(taxonomy, milestones, zh=False),
        "TOC": toc_block(taxonomy, groups, zh=False),
        "TAXONOMY_TABLE": taxonomy_table(taxonomy, groups, zh=False),
        "SOURCES_LIST": "\n".join(f"- **{s['label']}**: {s['description']}." for s in taxonomy["source_tags"]),
        "PLATFORMS": platforms_table(resources, works, zh=False),
        "BENCHMARKS": render_sections(taxonomy, groups, "benchmark", zh=False),
        "DATASETS": render_sections(taxonomy, groups, "dataset", zh=False),
    }
    tpl = TEMPLATE_EN.read_text(encoding="utf-8")
    for k, v in replacements.items():
        tpl = tpl.replace("{{" + k + "}}", v)
    leftover = re.findall(r"\{\{[A-Z_]+\}\}", tpl)
    if leftover:
        raise DataError(f"Unreplaced placeholders in readme_template.md: {leftover}")
    return tpl


def render_readme_zh(taxonomy: dict[str, Any], works: list[dict[str, Any]],
                     milestones: list[dict[str, Any]], resources: dict[str, Any]) -> str:
    groups = by_category(taxonomy, works)
    replacements = {
        "BADGES": badges_header(taxonomy, works),
        "N_WORKS": str(len(works)),
        "N_BENCH": str(sum(w["kind"] == "benchmark" for w in works)),
        "N_TRAIN": str(sum(w["kind"] == "dataset" for w in works)),
        "NEWS_ZH": "\n".join(f"- **{n['date']}** — {n['text_zh']}" for n in resources["news"]),
        "MILESTONES_ZH": milestone_table(taxonomy, milestones, zh=True),
        "TOC_ZH": toc_block(taxonomy, groups, zh=True),
        "TAXONOMY_TABLE_ZH": taxonomy_table(taxonomy, groups, zh=True),
        "SOURCES_LIST_ZH": "\n".join(f"- **{s['label_zh']}**：{s['description_zh']}。" for s in taxonomy["source_tags"]),
        "PLATFORMS_ZH": platforms_table(resources, works, zh=True),
        "BENCHMARKS_ZH": render_sections(taxonomy, groups, "benchmark", zh=True),
        "DATASETS_ZH": render_sections(taxonomy, groups, "dataset", zh=True),
    }
    tpl = TEMPLATE_ZH.read_text(encoding="utf-8")
    for k, v in replacements.items():
        tpl = tpl.replace("{{" + k + "}}", v)
    leftover = re.findall(r"\{\{[A-Z_]+\}\}", tpl)
    if leftover:
        raise DataError(f"Unreplaced placeholders in readme_zh_template.md: {leftover}")
    return tpl


# --------------------------------------------------------------------------- 7. Interactive Bilingual Web Explorer


def render_site(taxonomy: dict[str, Any], works: list[dict[str, Any]]) -> str:
    payload = json.dumps(
        {
            "updated": taxonomy["updated"],
            "groups": taxonomy["groups"],
            "categories": [
                {k: c[k] for k in ("key", "group", "short", "short_zh", "title", "title_zh", "subcategories")}
                for c in taxonomy["categories"]
            ],
            "sources": [{k: s[k] for k in ("key", "label", "label_zh")} for s in taxonomy["source_tags"]],
            "dims": [{k: d[k] for k in ("key", "label", "label_zh")} for d in taxonomy["eval_dims"]],
            "works": works,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ).replace("</", "<\\/")
    return SITE_TEMPLATE.replace("__DATA__", payload)


SITE_TEMPLATE = r"""<!doctype html>
<!-- Generated by scripts/build.py from data/. Do not edit by hand. -->
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Awesome-Physical-Agent-Data · Interactive Explorer</title>
<style>
:root{--ink:#1f2328;--muted:#59636e;--line:#d0d7de;--row:#f6f8fa;--bg:#ffffff;--acc:#4f46e5;--soft:#eef2ff;--b1:#f59e0b;--b2:#ea580c;--d1:#06b6d4;--d2:#2563eb}
@media (prefers-color-scheme:dark){:root{--ink:#e6edf3;--muted:#9198a1;--line:#30363d;--row:#161b22;--bg:#0d1117;--acc:#818cf8;--soft:#1e1b4b}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14.5px/1.5 -apple-system,BlinkMacSystemFont,"PingFang SC","Segoe UI",Helvetica,Arial,sans-serif}
header{padding:24px 18px 10px;max-width:1280px;margin:0 auto;display:flex;justify-content:space-between;align-items:flex-start;gap:16px;flex-wrap:wrap}
h1{margin:0;font-size:25px;letter-spacing:-.3px}h1 b{background:linear-gradient(90deg,#f97316,#ec4899,#6366f1);-webkit-background-clip:text;background-clip:text;color:transparent}
.sub{color:var(--muted);margin:4px 0 0;font-size:13.5px}
.lang-btn{border:1px solid var(--acc);background:var(--soft);color:var(--acc);border-radius:999px;padding:6px 14px;font-size:13px;font-weight:700;cursor:pointer}
.bar{position:sticky;top:0;z-index:10;background:var(--bg);border-bottom:1px solid var(--line);backdrop-filter:blur(8px)}
.bar>div{max-width:1280px;margin:0 auto;padding:12px 18px;display:flex;flex-direction:column;gap:7px}
input[type=search]{width:100%;padding:9px 13px;border:1px solid var(--line);border-radius:10px;background:var(--bg);color:var(--ink);font-size:14.5px}
.row{display:flex;flex-wrap:wrap;gap:5px;align-items:center}.lab{font-size:12px;font-weight:700;color:var(--muted);min-width:78px}
.chip{border:1px solid var(--line);background:var(--bg);color:var(--ink);border-radius:999px;padding:2.5px 10px;font-size:12.5px;cursor:pointer;transition:.12s}
.chip.on{background:var(--soft);border-color:var(--acc);color:var(--acc);font-weight:600}
main{max-width:1280px;margin:0 auto;padding:14px 18px 48px}.count{color:var(--muted);font-size:13px;margin:2px 0 12px;display:flex;justify-content:space-between;align-items:center}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(335px,1fr));gap:14px}
.card{border:1px solid var(--line);border-radius:13px;overflow:hidden;display:flex;flex-direction:column;background:var(--bg);cursor:pointer;transition:transform .12s,border-color .12s}
.card:hover{transform:translateY(-2px);border-color:var(--acc)}
.thumb{width:100%;height:156px;object-fit:cover;background:var(--row);border-bottom:1px solid var(--line)}
.cbody{padding:12px 14px;display:flex;flex-direction:column;gap:6px;flex:1}
.top{display:flex;justify-content:space-between;gap:8px;align-items:baseline}.n{font-weight:700;font-size:15.5px}
.v{font-size:11.5px;color:var(--muted);white-space:nowrap}
.t{font-size:12.5px;color:var(--muted);display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden}
.tag{display:inline-block;font-size:11px;border-radius:6px;padding:1.5px 7px;margin:0 4px 2px 0;background:var(--row);color:var(--muted);font-weight:600}
.tag.benchmark{color:#fff;background:linear-gradient(90deg,var(--b1),var(--b2))}
.tag.dataset{color:#fff;background:linear-gradient(90deg,var(--d1),var(--d2))}
.links{margin-top:auto;padding-top:4px;display:flex;flex-wrap:wrap;gap:10px}.links a{font-size:12px;font-weight:600;color:var(--acc);text-decoration:none}.links a:hover{text-decoration:underline}
.modal-bg{position:fixed;inset:0;background:rgba(0,0,0,.62);z-index:50;display:none;align-items:center;justify-content:center;padding:18px}
.modal-bg.open{display:flex}
.modal{background:var(--bg);color:var(--ink);border:1px solid var(--line);border-radius:16px;max-width:960px;width:100%;max-height:90vh;overflow-y:auto;padding:22px;position:relative}
.modal img{width:100%;max-height:420px;object-fit:contain;background:var(--row);border-radius:10px;border:1px solid var(--line);margin:12px 0}
.close-btn{position:sticky;top:0;float:right;border:1px solid var(--line);background:var(--row);color:var(--ink);border-radius:8px;padding:4px 10px;cursor:pointer;font-weight:700}
.kv{margin:8px 0;padding:10px 12px;border-radius:10px;background:var(--row);font-size:13px;white-space:pre-line}
.kv b{color:var(--ink)}
</style></head><body>
<header>
  <div>
    <h1><b>Awesome-</b>Physical-Agent-Data</h1>
    <p class="sub" id="subtitle"></p>
  </div>
  <div style="display:flex;gap:8px;align-items:center">
    <button class="lang-btn" id="langBtn">🌐 中文 / EN</button>
  </div>
</header>
<div class="bar"><div>
  <input id="q" type="search">
  <div class="row"><span class="lab" id="lGroup"></span><span id="groups" class="row"></span></div>
  <div class="row"><span class="lab" id="lCat"></span><span id="cats" class="row"></span></div>
  <div class="row"><span class="lab" id="lSrc"></span><span id="srcs" class="row"></span></div>
  <div class="row"><span class="lab" id="lDim"></span><span id="dims" class="row"></span></div>
  <div class="row">
    <span class="lab" id="lYear"></span><input id="year" type="range" style="width:150px"><span id="yearv" style="font-size:12.5px;font-weight:600"></span>
    <label style="margin-left:14px;font-size:12.5px"><input id="hasData" type="checkbox"> <span id="lHasData"></span></label>
    <label style="margin-left:10px;font-size:12.5px"><input id="hasCode" type="checkbox"> <span id="lHasCode"></span></label>
  </div>
</div></div>
<main><div class="count"><span id="count"></span><span id="hint"></span></div><div class="grid" id="grid"></div></main>
<div class="modal-bg" id="modalBg"><div class="modal" id="modalBox"></div></div>
<script>
const D=__DATA__;
const cats=Object.fromEntries(D.categories.map(c=>[c.key,c]));
const srcs=Object.fromEntries(D.sources.map(s=>[s.key,s]));
const st={zh:true,q:"",groups:new Set(),cats:new Set(),srcs:new Set(),dims:new Set(),year:2015,hasData:false,hasCode:false};
const ys=D.works.map(w=>w.year),yr=document.getElementById("year");
yr.min=Math.min(...ys);yr.max=Math.max(...ys);yr.value=yr.min;st.year=+yr.min;
const esc=s=>String(s??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));

function buildChips(){
  const zh=st.zh;
  document.getElementById("subtitle").textContent=zh
    ?`共收录 ${D.works.length} 项具身、物理仿真与通用智能体评测基准与训练数据集 · 点击卡片查看高清 Case 图例与完整调研卡片（更新于 ${D.updated}）`
    :`Filter & inspect all ${D.works.length} benchmarks and training datasets · Click any card for full Case preview & provenance notes (Updated ${D.updated})`;
  document.getElementById("q").placeholder=zh?"搜索数据集名称、机构、传感器来源、标注方式、评测指标…":"Search name, institution, sensor source, simulator, metric…";
  document.getElementById("lGroup").textContent=zh?"大类划分":"Split";
  document.getElementById("lCat").textContent=zh?"18 类目":"Category";
  document.getElementById("lSrc").textContent=zh?"数据来源":"Provenance";
  document.getElementById("lDim").textContent=zh?"能力维度":"Capability";
  document.getElementById("lYear").textContent=zh?"起始年份":"Since";
  document.getElementById("lHasData").textContent=zh?"含 HF 数据仓":"has HF data";
  document.getElementById("lHasCode").textContent=zh?"含 GitHub 代码":"has GitHub code";
  document.getElementById("hint").textContent=zh?"💡 点击任意卡片查看完整调研详情与论文大图":"💡 Click any card for full details & Case figure";

  const mount=(id,items,set)=>{
    const el=document.getElementById(id);el.innerHTML="";
    for(const [k,label] of items){
      const b=document.createElement("button");b.className="chip"+(set.has(k)?" on":"");b.textContent=label;
      b.onclick=()=>{set.has(k)?set.delete(k):set.add(k);b.classList.toggle("on");render()};
      el.appendChild(b);
    }
  };
  mount("groups",D.groups.map(g=>[g.key,zh?g.title_zh:g.title]),st.groups);
  mount("cats",D.categories.map(c=>[c.key,zh?c.short_zh:c.short]),st.cats);
  mount("srcs",D.sources.map(s=>[s.key,zh?s.label_zh:s.label]),st.srcs);
  mount("dims",D.dims.map(d=>[d.key,zh?d.label_zh:d.label]),st.dims);
}

function ok(w){
  const c=cats[w.category];
  if(st.groups.size&&!st.groups.has(c.group))return false;
  if(st.cats.size&&!st.cats.has(w.category))return false;
  if(st.srcs.size&&!st.srcs.has(w.source_tag))return false;
  if(st.dims.size&&!w.eval_dims.some(d=>st.dims.has(d)))return false;
  if(w.year<st.year)return false;
  if(st.hasData&&!w.data)return false;
  if(st.hasCode&&!w.code)return false;
  if(st.q){
    const blob=[w.name,w.name_zh,w.institution,w.venue,w.scale_en,w.io_en,w.how_en,w.scale_zh,w.source_zh,w.feature_zh,w.simulators.join(" ")].join(" ").toLowerCase();
    if(!blob.includes(st.q))return false;
  }
  return true;
}

function openModal(w){
  const zh=st.zh,c=cats[w.category],s=srcs[w.source_tag];
  const links=[];
  if(w.paper)links.push(`<a href="${esc(w.paper)}" target="_blank">📄 Paper</a>`);
  if(w.code)links.push(`<a href="${esc(w.code)}" target="_blank">💻 GitHub</a>`);
  if(w.data)links.push(`<a href="${esc(w.data)}" target="_blank">🤗 HuggingFace</a>`);
  if(w.project)links.push(`<a href="${esc(w.project)}" target="_blank">🌐 Project Page</a>`);
  const box=document.getElementById("modalBox");
  box.innerHTML=`
    <button class="close-btn" onclick="document.getElementById('modalBg').classList.remove('open')">✕</button>
    <div style="margin-bottom:6px"><span class="tag ${c.group}">${esc(zh?c.title_zh:c.title)} · ${esc(w.subcategory)}</span>
    <span class="tag">${esc(zh?s.label_zh:s.label)}</span><span class="tag">${esc(w.code_id)}</span></div>
    <h2 style="margin:4px 0">${esc(zh?w.name_zh:w.name)}</h2>
    <div style="font-size:13px;color:var(--muted);margin-bottom:8px">${esc(w.venue)} · ${esc(w.institution)} · ${w.year}</div>
    <div class="links" style="margin-bottom:8px">${links.join(" &nbsp;·&nbsp; ")}</div>
    <img src="../${esc(w.case_image)}" alt="${esc(w.name)}">
    <div style="font-size:12.5px;color:var(--muted);margin-bottom:10px">🖼️ ${esc(zh?w.case_fig_zh:w.how_en)}</div>
    ${zh?`
      <div class="kv"><b>📊 规模与 HF 核验</b>\n${esc(w.scale_zh)}</div>
      <div class="kv"><b>📡 原始数据源</b>\n${esc(w.source_zh)}</div>
      <div class="kv"><b>✍️ 标注方式</b>\n${esc(w.annotation_zh)}</div>
      <div class="kv"><b>💡 核心特色与治理口径</b>\n${esc(w.feature_zh)}${w.metric_zh?"\n🎯 评测指标："+esc(w.metric_zh):""}</div>
      <div class="kv"><b>📥 输入 → 📤 输出</b>\n输入：${esc(w.io_in_zh)}\n输出：${esc(w.io_out_zh)}</div>
    `:`
      <div class="kv"><b>📊 Verified Scale:</b> ${esc(w.scale_en)}</div>
      <div class="kv"><b>🔄 Input → Output:</b> ${esc(w.io_en)}</div>
      <div class="kv"><b>🎯 Metric / Supervision Focus:</b> ${esc(w.metric_en)}</div>
      <div class="kv"><b>🔬 Provenance & Highlights:</b> ${esc(w.how_en)}</div>
    `}
  `;
  document.getElementById("modalBg").classList.add("open");
}

function render(){
  const zh=st.zh,ws=D.works.filter(ok);
  document.getElementById("yearv").textContent=st.year;
  document.getElementById("count").textContent=zh?`当前匹配 ${ws.length} / ${D.works.length} 项`:`Showing ${ws.length} of ${D.works.length} works`;
  const grid=document.getElementById("grid");
  grid.innerHTML="";
  for(const w of ws){
    const c=cats[w.category],s=srcs[w.source_tag];
    const card=document.createElement("div");card.className="card";
    const l=[];
    if(w.paper)l.push(`<a href="${esc(w.paper)}" target="_blank" onclick="event.stopPropagation()">paper</a>`);
    if(w.code)l.push(`<a href="${esc(w.code)}" target="_blank" onclick="event.stopPropagation()">code</a>`);
    if(w.data)l.push(`<a href="${esc(w.data)}" target="_blank" onclick="event.stopPropagation()">data</a>`);
    if(w.project)l.push(`<a href="${esc(w.project)}" target="_blank" onclick="event.stopPropagation()">page</a>`);
    const summary=zh?(w.scale_zh.split("\n")[0].replace(/^•\s*/,"")+" — "+w.io_in_zh+" → "+w.io_out_zh):(w.scale_en+" · "+w.io_en);
    card.innerHTML=`
      <img class="thumb" loading="lazy" src="../${esc(w.case_image)}" alt="${esc(w.name)}">
      <div class="cbody">
        <div class="top"><span class="n">${esc(zh?w.name_zh:w.name)}</span><span class="v">${esc(w.code_id)} · ${w.year}</span></div>
        <div><span class="tag ${c.group}">${esc(zh?c.short_zh:c.short)}</span><span class="tag">${esc(zh?s.label_zh:s.label)}</span></div>
        <div class="t">${esc(summary)}</div>
        <div style="font-size:11.5px;color:var(--muted)">${esc(w.venue)} · ${esc(w.institution)}</div>
        <div class="links">${l.join("")}</div>
      </div>`;
    card.onclick=()=>openModal(w);
    grid.appendChild(card);
  }
}

document.getElementById("langBtn").onclick=()=>{st.zh=!st.zh;buildChips();render()};
document.getElementById("q").oninput=e=>{st.q=e.target.value.trim().toLowerCase();render()};
yr.oninput=()=>{st.year=+yr.value;render()};
document.getElementById("hasData").onchange=e=>{st.hasData=e.target.checked;render()};
document.getElementById("hasCode").onchange=e=>{st.hasCode=e.target.checked;render()};
document.getElementById("modalBg").onclick=e=>{if(e.target.id==="modalBg")e.target.classList.remove("open")};
document.addEventListener("keydown",e=>{if(e.key==="Escape")document.getElementById("modalBg").classList.remove("open")});
buildChips();render();
</script></body></html>
"""


# --------------------------------------------------------------------------- Asset & Anchor Verification


def check_markdown_integrity(md_text: str, label: str, generated_files: dict[Path, str], stale: list[Path]) -> list[str]:
    errors: list[str] = []
    # 1. Local image/file links
    links = re.findall(r'(?:src|srcset|href)="([^"]+)"|!\[[^\]]*\]\(([^)\s]+)|\[[^\]]+\]\(([^)\s]+)\)', md_text)
    defined_ids = set(re.findall(r'<a id="([^"]+)"></a>', md_text))
    for tup in links:
        target = next((x for x in tup if x), "")
        if not target or re.match(r"^[a-z][a-z0-9+.-]*:", target):
            continue
        if target.startswith("#"):
            anchor = target[1:]
            if anchor not in defined_ids:
                errors.append(f"{label}: broken internal anchor #{anchor}")
            continue
        rel = target.split("#", 1)[0]
        path = ROOT / rel
        if path not in generated_files and (not path.is_file() or path in stale):
            errors.append(f"{label}: missing local file {rel}")
    return sorted(set(errors))


def build_all() -> dict[Path, str]:
    taxonomy, works, milestones, resources = load()
    groups = by_category(taxonomy, works)
    files: dict[Path, str] = {}
    for zh in (False, True):
        mid = "-zh" if zh else ""
        for theme in (LIGHT, DARK):
            files[FIGURES / f"overview{mid}-{theme.name}.svg"] = render_overview(taxonomy, groups, theme, works, zh=zh)
            files[FIGURES / f"roadmap{mid}-{theme.name}.svg"] = render_roadmap(milestones, theme, zh=zh)
            files[FIGURES / f"pillars{mid}-{theme.name}.svg"] = render_pillars(theme, zh=zh)
            files[FIGURES / f"taxonomy{mid}-{theme.name}.svg"] = render_taxonomy(taxonomy, groups, theme, zh=zh)
            files[FIGURES / f"sources{mid}-{theme.name}.svg"] = render_sources_matrix(taxonomy, groups, theme, zh=zh)
            files[FIGURES / f"map-benchmarks{mid}-{theme.name}.svg"] = render_map(taxonomy, groups, theme, "benchmark", zh=zh)
            files[FIGURES / f"map-datasets{mid}-{theme.name}.svg"] = render_map(taxonomy, groups, theme, "dataset", zh=zh)
            files[FIGURES / f"evaluation{mid}-{theme.name}.svg"] = render_evaluation(taxonomy, groups, theme, zh=zh)
    files[README_EN] = render_readme_en(taxonomy, works, milestones, resources)
    files[README_ZH] = render_readme_zh(taxonomy, works, milestones, resources)
    files[DOC_BENCH_ZH] = render_full_cards_zh(taxonomy, groups, "benchmark")
    files[DOC_DATA_ZH] = render_full_cards_zh(taxonomy, groups, "dataset")
    files[SITE] = render_site(taxonomy, works)
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="exit 1 if any generated file is out of date")
    args = parser.parse_args()
    try:
        files = build_all()
    except DataError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2

    themed = {p for theme in (LIGHT, DARK) for p in FIGURES.glob(f"*-{theme.name}.svg")}
    stale = sorted(themed - set(files))

    errs = (
        check_markdown_integrity(files[README_EN], "README.md", files, stale)
        + check_markdown_integrity(files[README_ZH], "README_zh.md", files, stale)
    )
    if errs:
        for e in errs:
            print(f"error: {e}", file=sys.stderr)
        return 2

    changed = [p for p, content in files.items() if not p.exists() or p.read_text(encoding="utf-8") != content]
    if args.check:
        for p in changed + stale:
            print(f"out of date: {p.relative_to(ROOT)}")
        return 1 if changed or stale else 0

    for p in changed:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(files[p], encoding="utf-8")
    for p in stale:
        p.unlink()
    print(f"wrote {len(changed)} files ({len(files)} total managed), removed {len(stale)} stale files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
