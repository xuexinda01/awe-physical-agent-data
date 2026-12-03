#!/usr/bin/env python3
"""Build README.md, README_zh.md, docs/*_zh.md, light/dark SVG figures, and site/index.html from data/.

    python3 scripts/build.py          # generate all outputs
    python3 scripts/build.py --check  # exit 1 if any generated file or asset/anchor link is out of date

Inputs:  data/taxonomy.json, data/works.json, data/milestones.json, data/resources.json,
         scripts/readme_template.md, scripts/readme_zh_template.md, scripts/site_template.html,
         assets/logo-{light,dark}.svg.
Outputs: README.md, README_zh.md, docs/{models,benchmarks,datasets}_zh.md,
         assets/figures/*-{light,dark}.svg, and site/index.html.
Uses only the Python 3 standard library.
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
TEMPLATE_SITE = ROOT / "scripts" / "site_template.html"
README_EN = ROOT / "README.md"
README_ZH = ROOT / "README_zh.md"
DOC_MODEL_ZH = ROOT / "docs" / "models_zh.md"
DOC_BENCH_ZH = ROOT / "docs" / "benchmarks_zh.md"
DOC_DATA_ZH = ROOT / "docs" / "datasets_zh.md"
SITE = ROOT / "site" / "index.html"

FONT = "-apple-system, BlinkMacSystemFont, 'PingFang SC', 'Segoe UI', Helvetica, Arial, sans-serif"

GRADIENTS = {
    "model": ("#4f46e5", "#7c3aed"),
    "benchmark": ("#f59e0b", "#ea580c"),
    "dataset": ("#06b6d4", "#2563eb"),
    "adjacent": ("#0d9488", "#475569"),
    "accent": ("#4f46e5", "#7c3aed"),
}

GROUP_ANCHORS = {
    "model": "models",
    "benchmark": "benchmarks",
    "dataset": "datasets",
    "adjacent": "adjacent",
}

GROUP_LABELS_EN = {
    "model": "Model Recipe",
    "benchmark": "Benchmark",
    "dataset": "Dataset",
    "adjacent": "Adjacent",
}

GROUP_LABELS_ZH = {
    "model": "模型配方",
    "benchmark": "评测基准",
    "dataset": "训练集",
    "adjacent": "相邻方向",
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
    "core": "Core",
    "scoped": "Scoped",
    "trimmed": "Trimmed",
    "pipeline": "Pipeline",
    "framework": "Harness",
}

RETENTION_ZH = {
    "core": "核心底座",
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


LIGHT = Theme("light", "#0f172a", "#475569", "#ffffff", "#f8fafc", "#cbd5e1", "#4f46e5", "#eef2ff")
DARK = Theme("dark", "#e6edf3", "#94a3b8", "#0d1117", "#161b22", "#30363d", "#818cf8", "#1e1b4b")


# --------------------------------------------------------------------------- Data Loading & Validation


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
                  "subcategory", "source_tag", "eval_dims", "scale_en", "io_en", "metric_en",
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
        # Qwen-RobotManip is an internal engineering spec from Sheet 3; allow either URL or engineering spec
        if w["kind"] != "model" and not any(w.get(k) for k in ("paper", "code", "data", "project")):
            raise DataError(f"{where}: must provide at least one of paper, code, data, project")
        if w.get("case_image") and not (ROOT / w["case_image"]).is_file():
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
    grouped: dict[str, list[dict[str, Any]]] = {c["key"]: [] for c in taxonomy["categories"]}
    for w in works:
        grouped[w["category"]].append(w)
    return grouped


# --------------------------------------------------------------------------- SVG Primitives


def esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def text(x: float, y: float, value: str, size: float, fill: str, weight: int = 400,
         anchor: str = "start", extra: str = "") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-family="{FONT}" '
        f'font-size="{size}" font-weight="{weight}" fill="{fill}"{extra}>{esc(value)}</text>'
    )


def text_width(value: str, size: float, bold: bool = False) -> float:
    units = 0.0
    for ch in value:
        if ord(ch) > 127:
            units += 1.02 if ch not in "·—–→" else 0.68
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
    width, panel_w, row_h, pitch = 1280.0, 398.0, 42.0, 47.0
    left_x, card_x, card_w, right_x = 18.0, 464.0, 352.0, 864.0
    curve_col = "#818cf8" if theme is DARK else "#6366f1"
    cats = taxonomy["categories"]
    left = [c for c in cats if c["group"] in ("model", "benchmark")]
    right = [c for c in cats if c["group"] in ("dataset", "adjacent")]
    top = 8.0
    left_h = 54.0 + len(left) * pitch
    right_h = 54.0 + len(right) * pitch
    total_h = max(left_h, right_h)
    left_top = top + (total_h - left_h) / 2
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
        body.append(text(x + 16, y0 + 28, hdr, 12.5, theme.muted, 700))
        prev_grp = items[0]["group"]
        for i, cat in enumerate(items):
            ry = y0 + 44 + i * pitch
            if cat["group"] != prev_grp:
                body.append(f'<line x1="{x + 16}" y1="{ry - 2.5:.1f}" x2="{x + panel_w - 16}" y2="{ry - 2.5:.1f}" stroke="{theme.accent}" stroke-width="1" stroke-dasharray="4 3"/>')
                prev_grp = cat["group"]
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
            cnt_txt = f"{len(groups[cat['key']])}"
            body.append(text(x + 58, ry + 18, fit(short, panel_w - 108, 13.5, True), 13.5, theme.text, 700))
            body.append(text(x + 58, ry + 34, fit(tag, panel_w - 108, 11), 11, theme.muted))
            body.append(text(x + panel_w - 18, ry + 26, cnt_txt, 13, theme.accent, 700, "end"))

    draw_panel(left_x, left_top, left_h,
               "模型论文配方 (41) · 评测基准 (46)" if zh else "MODEL RECIPES (41) · BENCHMARKS (46)", left, "left")
    draw_panel(right_x, right_top, right_h,
               "物理/具身训练集 (74) · 相邻方向 (27)" if zh else "TRAINING DATASETS (74) · ADJACENT (27)", right, "right")

    card_h = 318.0
    cy0 = mid_y - card_h / 2
    c_bg = "#1e2550" if theme is DARK else "#eef2ff"
    c_edge = "#a5b4fc" if theme is DARK else "#4f46e5"
    body.append(f'<rect x="{card_x}" y="{cy0:.1f}" width="{card_w}" height="{card_h}" rx="15" fill="{c_bg}" stroke="{c_edge}" stroke-width="1.7"/>')
    body.append(logo_svg(theme, card_x + card_w / 2, cy0 + 36, 310))
    sub_line = f"{len(works)} 项精校工作 · 先模型配方 · 后数据底座" if zh else f"{len(works)} curated works · Models first → Data papers"
    body.append(text(card_x + card_w / 2, cy0 + 74, sub_line, 12, theme.muted, 600, "middle"))

    rows = (
        [
            ("robot", "模型配方", "41 篇 · VLM / VLA / WAM / UMI"),
            ("map", "高频上游榜", "原始时长 vs. 清洗后有效时长核对"),
            ("podium", "评测基准", "46 项 · 空间/操控/验证/世界代码"),
            ("cube-scan", "具身训练集", "74 项 · 真机 / 3D / 人手 / 仿真"),
            ("code", "相邻方向", "27 项 · 工具沙盒与千万级 GUI"),
        ]
        if zh else
        [
            ("robot", "Model Papers", "41 recipes · 335 VLM subsets"),
            ("map", "Upstreams", "Raw vs. cleaned hrs & LeRobot"),
            ("podium", "Benchmarks", "46 suites · 6 capability domains"),
            ("cube-scan", "Datasets", "74 real, 3D, ego & sim corpora"),
            ("code", "Adjacent", "27 tool-calling & CUA corpora"),
        ]
    )
    for i, (ic, lab, note) in enumerate(rows):
        ry = cy0 + 94 + i * 42
        g_key = ("model", "accent", "benchmark", "dataset", "adjacent")[i]
        body.append(
            f'<svg x="{card_x + 18}" y="{ry:.1f}" width="30" height="30" viewBox="0 0 48 48">'
            f'<rect width="48" height="48" rx="11" fill="url(#{prefix}-{g_key})"/>'
            f'<g fill="#ffffff" transform="translate(10 10) scale(1.1667)"><path d="{MDI[ic]}"/></g></svg>'
        )
        body.append(text(card_x + 58, ry + 20, lab, 13.5, theme.text, 700))
        body.append(text(card_x + 146, ry + 20, fit(note, card_w - 160, 11.5), 11.5, theme.muted))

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
    hdr = ("物理智能体模型配方、评测基准与核心数据演进路线图（2015–2026）"
           if zh else "Physical Agent Model Recipes, Benchmarks & Core Datasets Roadmap (2015–2026)")
    legend = ("● 靛紫 = 模型论文   ● 橙色 = 评测基准   ● 青蓝 = 训练数据集"
              if zh else "● Indigo = Model Paper   ● Amber = Benchmark   ● Cyan-Blue = Dataset")
    body.append(text(pad_x, 32, hdr, 13.5, theme.text, 700))
    body.append(text(width - pad_x, 32, legend, 11.5, theme.muted, 600, "end"))

    centers_y = [top_y + r * (card_h + gy) + card_h / 2 for r in range(rows_n)]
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
    body.append(f'<path d="{" ".join(path_cmds)}" fill="none" stroke="{road_stroke}" stroke-width="4" stroke-opacity="0.30" stroke-linecap="round"/>')

    for idx, m in enumerate(milestones[: cols * rows_n]):
        r = idx // cols
        c = (idx % cols) if r % 2 == 0 else (cols - 1 - (idx % cols))
        x = pad_x + c * (card_w + gx)
        y = top_y + r * (card_h + gy)
        kind = m["kind"]
        if kind == "model":
            edge = "#818cf8" if theme is DARK else "#4f46e5"
            pill_bg = "#4f46e5"
            kind_lbl = "模型" if zh else "MODEL"
        elif kind == "benchmark":
            edge = "#ea580c"
            pill_bg = "#ea580c"
            kind_lbl = "基准" if zh else "BENCH"
        else:
            edge = "#38bdf8" if theme is DARK else "#0284c7"
            pill_bg = "#0284c7"
            kind_lbl = "数据" if zh else "DATA"

        kw = m["keyword_zh"] if zh else m["keyword"]
        body.append(f'<g><title>{esc(m["name"])} · {esc(m["month"])}</title>')
        body.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{card_w:.1f}" height="{card_h:.1f}" rx="11" fill="{theme.row}" stroke="{edge}" stroke-width="1.6"/>')
        body.append(f'<rect x="{x + 10:.1f}" y="{y + 10:.1f}" width="58" height="19" rx="9.5" fill="{theme.surface}" stroke="{theme.line}"/>')
        body.append(text(x + 39, y + 23, m["month"], 10.5, theme.muted, 700, "middle"))
        body.append(f'<rect x="{x + card_w - 56:.1f}" y="{y + 10:.1f}" width="46" height="19" rx="9.5" fill="{pill_bg}"/>')
        body.append(text(x + card_w - 33, y + 23, kind_lbl, 9.8, "#ffffff", 700, "middle"))
        body.append(text(x + 11, y + 47, fit(m["name"], card_w - 22, 13, True), 13, theme.text, 700))
        body.append(text(x + 11, y + 63, fit(m["institution"], card_w - 22, 10.5), 10.5, theme.muted, 500))
        for kl_i, line in enumerate(wrap(kw, card_w - 22, 11, lines=2)):
            body.append(text(x + 11, y + 80 + kl_i * 14, line, 11, theme.text if kl_i == 0 else theme.muted, 500))
        body.append("</g>")

    return svg(width, height, "".join(body), defs)


# --------------------------------------------------------------------------- 3. Upstream Adoption Bar Chart SVG


def render_upstream(resources: dict[str, Any], theme: Theme, zh: bool = False) -> str:
    prefix = f"up{theme.name}{'z' if zh else 'e'}"
    items = resources["upstream_leaderboard"][:14]
    width = 1120.0
    top, row_h = 62.0, 34.0
    height = top + len(items) * row_h + 24.0
    max_cnt = max((it["model_count"] for it in items), default=1)

    defs = gradient_defs(prefix)
    body = [f'<rect x="0" y="0" width="{width}" height="{height}" rx="14" fill="{theme.surface}"/>']
    hdr = ("上游数据集模型采用频次榜（统计自本库 41 篇 VLM / VLA / WAM / UMI 模型论文）"
           if zh else "Most-Adopted Upstream Datasets Across 41 Embodied VLM, VLA, WAM & UMI Model Papers")
    sub = ("右侧附原始时长 vs. 清洗后有效时长及 LeRobot 转换状态"
           if zh else "Right column shows Raw → Cleaned effective hours & LeRobot format status")
    body.append(text(22, 28, hdr, 13.5, theme.text, 700))
    body.append(text(22, 46, sub, 11.5, theme.muted, 500))

    bar_x, bar_max_w, note_x = 248.0, 440.0, 760.0
    for i, it in enumerate(items):
        y = top + i * row_h
        if i % 2 == 0:
            body.append(f'<rect x="14" y="{y:.1f}" width="{width - 28:.1f}" height="{row_h - 3:.1f}" rx="8" fill="{theme.row}"/>')
        cy = y + (row_h - 3) / 2
        body.append(text(26, cy + 4.5, f"#{i + 1}", 11.5, theme.muted, 700))
        body.append(text(58, cy + 4.5, fit(it["name"], 180, 13, True), 13, theme.text, 700))

        bw = max(24.0, bar_max_w * (it["model_count"] / max_cnt))
        grad = "dataset" if "Sim" not in it["type_en"] else "model"
        if "Ego" in it["type_en"] or "Hand" in it["type_en"]:
            grad = "benchmark"
        body.append(f'<rect x="{bar_x}" y="{y + 6.5:.1f}" width="{bw:.1f}" height="18" rx="6" fill="url(#{prefix}-{grad})"/>')
        cnt_lbl = f"{it['model_count']} 篇模型" if zh else f"{it['model_count']} models"
        body.append(text(bar_x + bw + 8, cy + 4.5, cnt_lbl, 12, theme.text, 700))

        spec_str = f"{it['type_zh' if zh else 'type_en']} · {it['hours_note']} · {it['format']}"
        body.append(text(note_x, cy + 4.5, fit(spec_str, width - note_x - 20, 11.2), 11.2, theme.muted, 500))

    return svg(width, height, "".join(body), defs)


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
    q_x, q_w, q_h, pitch = 44.0, 508.0, 44.0, 78.0
    card_x, card_h = q_x + q_w + 80.0, 66.0
    card_w = width - 20.0 - card_x

    defs = gradient_defs(prefix) + (
        f'<marker id="{prefix}-arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{theme.muted}"/></marker>'
    )
    body = [
        f'<rect x="0" y="0" width="{width}" height="9999" fill="{theme.surface}" opacity="0"/>',
        text(20, 26, "分类路由" if zh else "ROUTING", 12, theme.accent, 700),
        text(104, 26,
             "按顺序回答问题即可将任意模型论文、评测基准或训练数据集归入唯一槽位。"
             if zh else "Follow the decision steps in order to place any model paper, benchmark, or dataset into its canonical home.",
             12.5, theme.muted, 500),
    ]
    start_y = 42.0
    body.append(f'<rect x="{q_x + q_w / 2 - 68:.1f}" y="{start_y}" width="136" height="28" rx="14" fill="url(#{prefix}-accent)"/>')
    body.append(text(q_x + q_w / 2, start_y + 18.5, "任意论文 / 数据" if zh else "Any paper / data", 12.5, "#ffffff", 700, "middle"))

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
        body.append(text(q_x + 42, cy + 4.5, fit(q_txt, q_w - 54, 12.8, True), 12.8, theme.text, 600))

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

    body.append(text(20, y, "19 大类全景索引" if zh else "ALL 19 CANONICAL CATEGORIES", 12, theme.accent, 700))
    body.append(text(225 if not zh else 135, y,
                     "靛紫 = 模型论文(41) · 橙色 = 评测基准(46) · 青蓝 = 训练集(74) · 青灰 = 相邻方向(27)"
                     if zh else "Indigo = Models (41) · Amber = Benchmarks (46) · Cyan-blue = Datasets (74) · Teal = Adjacent (27)",
                     11.8, theme.muted, 500))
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


# --------------------------------------------------------------------------- 5. Visual Chip Map SVGs


def render_map(taxonomy: dict[str, Any], groups: dict[str, list[dict[str, Any]]],
               theme: Theme, group_keys: tuple[str, ...], zh: bool = False) -> str:
    prefix = f"mp{theme.name}{group_keys[0][:2]}{'z' if zh else 'e'}"
    width, label_w, cols, chip_h, gap, pad = 1120.0, 236.0, 4, 36.0, 8.0, 12.0
    panel_x = 20.0 + label_w + 22.0
    panel_w = width - panel_x - 20.0
    chip_w = (panel_w - 2 * pad - (cols - 1) * gap) / cols
    body: list[str] = []
    y = 16.0
    prev_group = None

    for cat in taxonomy["categories"]:
        works = groups[cat["key"]]
        if cat["group"] not in group_keys or not works:
            continue
        if prev_group and cat["group"] != prev_group:
            body.append(f'<line x1="20" y1="{y - 5:.1f}" x2="{width - 20:.1f}" y2="{y - 5:.1f}" stroke="{theme.accent}" stroke-width="1.5" stroke-dasharray="6 4"/>')
            y += 6
        prev_group = cat["group"]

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
        lines = wrap(cat_name, label_w - 88, 14.0, True, lines=2)
        shift = 8 if len(lines) == 2 else 0
        for k, ln in enumerate(lines):
            body.append(text(86, center - 2 - shift + k * 17, ln, 14.0, theme.text, 700))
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
                body.append(text(cx + 35, ry + 22.5, fit(w["name"], chip_w - 35 - 32, 12.2, True), 12.2, theme.text, 600))
                body.append(text(cx + chip_w - 8, ry + 22.5, f"’{str(w['year'])[2:]}", 11, theme.muted, 500, "end"))
                body.append("</g>")
            cy += math.ceil(len(ws) / cols) * (chip_h + gap)
        y += height + 14

    leg_items = [
        ("R", "#dc2626", "真机/UMI" if zh else "Real Robot/UMI"),
        ("3D", "#0284c7", "3D扫描/RGB-D" if zh else "3D Scan/RGB-D"),
        ("S", "#7c3aed", "物理仿真" if zh else "Physics Sim"),
        ("C", "#0d9488", "CAD/仿真代码" if zh else "CAD/Sim Code"),
        ("V", "#d97706", "第一视角人类视频" if zh else "Ego/Human Video"),
        ("UI", "#2563eb", "GUI/工具沙盒" if zh else "GUI/OS/Tool"),
    ]
    lx = 24.0
    for code, col, lbl in leg_items:
        body.append(tile(lx, y + 2, 18, col, label=code))
        body.append(text(lx + 24, y + 15, lbl, 11.5, theme.muted, 600))
        lx += 172.0
    return svg(width, y + 28, "".join(body), gradient_defs(prefix))


# --------------------------------------------------------------------------- 6. Sources & Landscape Matrices


def render_sources_matrix(taxonomy: dict[str, Any], groups: dict[str, list[dict[str, Any]]],
                          theme: Theme, zh: bool = False) -> str:
    prefix = f"sr{theme.name}{'z' if zh else 'e'}"
    cats = taxonomy["categories"]
    sources = taxonomy["source_tags"]
    left, top, col, row = 290.0, 86.0, 134.0, 44.0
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

    prev_grp = cats[0]["group"]
    for r, cat in enumerate(cats):
        y = top + r * row
        if r % 2 == 0:
            body.append(f'<rect x="12" y="{y:.1f}" width="{width - 24:.1f}" height="{row:.1f}" rx="9" fill="{theme.row}"/>')
        if cat["group"] != prev_grp:
            body.append(f'<line x1="12" y1="{y - 1:.1f}" x2="{width - 12:.1f}" y2="{y - 1:.1f}" stroke="{theme.accent}" stroke-width="1.4" stroke-dasharray="5 4"/>')
            prev_grp = cat["group"]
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

    foot = ("每个圆内数字代表该类目（行）使用对应主要数据获取模态（列）的模型论文/基准/数据集数量。"
            if zh else "Count of model recipes, benchmarks & datasets per category (rows) and primary raw provenance (columns).")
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

    prev_grp = cats[0]["group"]
    for r, cat in enumerate(cats):
        ws = groups[cat["key"]]
        y = top + r * row
        if r % 2 == 0:
            body.append(f'<rect x="12" y="{y:.1f}" width="{width - 24:.1f}" height="{row:.1f}" rx="9" fill="{theme.row}"/>')
        if cat["group"] != prev_grp:
            body.append(f'<line x1="12" y1="{y - 1:.1f}" x2="{width - 12:.1f}" y2="{y - 1:.1f}" stroke="{theme.accent}" stroke-width="1.4" stroke-dasharray="5 4"/>')
            prev_grp = cat["group"]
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

    foot = ("圆面积代表该大类内涉及对应感知、控制或仿真能力维度的工作占比。"
            if zh else "Circle area indicates the share of works in each category covering that capability or supervision dimension.")
    body.append(text(20, height - 14, foot, 12, theme.muted))
    return svg(width, height, "".join(body), gradient_defs(prefix))


# --------------------------------------------------------------------------- Markdown Compilers


def cell(value: Any) -> str:
    return str(value or "").replace("|", "\\|").replace("\n", " ").strip()


def badge(label: str, color: str, url: str, logo: str, height: int = 23, logo_color: str = "white") -> str:
    return (
        f'<a href="{esc(url)}"><img src="https://img.shields.io/badge/-{label}-{color}?logo={logo}'
        f'&logoColor={logo_color}" height="{height}" alt="{label}"></a>'
    )


def links_column(work: dict[str, Any], height: int = 23) -> str:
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
    return "<br>".join(out) if out else "<sub>spec</sub>"


def primary_url(work: dict[str, Any]) -> str:
    return work.get("data") or work.get("project") or work.get("code") or work.get("paper") or f"#w-{work['id']}"


def badges_header(taxonomy: dict[str, Any], works: list[dict[str, Any]]) -> str:
    n_model = sum(w["kind"] == "model" for w in works)
    n_bench = sum(w["kind"] == "benchmark" for w in works)
    n_data = sum(w["kind"] == "dataset" for w in works)
    n_adj = sum(w["kind"] == "adjacent" for w in works)
    upd = taxonomy["updated"].replace("-", "--")
    items = [
        ("model_recipes", str(n_model), "4f46e5", "pytorch"),
        ("benchmarks", str(n_bench), "ea580c", "speedtest"),
        ("physical_datasets", str(n_data), "0284c7", "databricks"),
        ("adjacent_tool_&_CUA", str(n_adj), "0d9488", "gnometerminal"),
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
                     f"{cell(cat_lbl)} | {cell(kw)} | {links_column(w, height=21)} |")
    return "\n".join(lines)


def upstream_table(resources: dict[str, Any], zh: bool = False) -> str:
    if zh:
        lines = [
            "| 排名 | 上游数据集 | 模态类型 | 模型采用频次 | 原始时长 → 清洗后有效时长 | LeRobot 格式 | 代表性采用模型 |",
            "|:-:|---|---|:-:|---|---|---|",
        ]
    else:
        lines = [
            "| # | Upstream Dataset | Modality | Adopted By | Raw → Post-Cleaning Effective Hours | Format | Example Adopting Models |",
            "|:-:|---|---|:-:|---|---|---|",
        ]
    for idx, it in enumerate(resources["upstream_leaderboard"], 1):
        nm = f"[**{cell(it['name'])}**](#w-{it['work_id']})" if it.get("work_id") else f"**{cell(it['name'])}**"
        tp = it["type_zh"] if zh else it["type_en"]
        cnt = f"**{it['model_count']}**"
        mods = ", ".join(it["models"][:5]) + (f" (+{len(it['models']) - 5})" if len(it["models"]) > 5 else "")
        lines.append(f"| {idx} | {nm} | {cell(tp)} | {cnt} | {cell(it['hours_note'])} | `{cell(it['format'])}` | <sub>{cell(mods)}</sub> |")
    return "\n".join(lines)


def vlm_freq_table(resources: dict[str, Any], zh: bool = False) -> str:
    if zh:
        lines = [
            "| 任务大类 | 组内排名 | 上游数据集 / 家族 | 子集出现行数 | 独立模型数 | 采用该上游的具身 VLM |",
            "|---|:-:|---|:-:|:-:|---|",
        ]
    else:
        lines = [
            "| Task Pillar | Rank | Upstream Dataset / Family | Subset Rows | Distinct VLMs | Adopting Embodied Brain VLMs |",
            "|---|:-:|---|:-:|:-:|---|",
        ]
    for it in resources["vlm_freq_leaderboard"]:
        t_lbl = it["task_zh"] if zh else it["task_en"]
        nm = f"[**{cell(it['upstream'])}**](#w-{it['work_id']})" if it.get("work_id") else f"**{cell(it['upstream'])}**"
        mods = ", ".join(it["models"])
        lines.append(f"| {cell(t_lbl)} | {it['rank']} | {nm} | {it['subset_rows']} | {it['model_count']} | <sub>{cell(mods)}</sub> |")
    return "\n".join(lines)


def preproc_table(resources: dict[str, Any], zh: bool = False) -> str:
    if zh:
        lines = [
            "| 工程实施维度 | Qwen-RobotManip | Hunyuan-VLA 0.5 | FastWAM | Motubrain |",
            "|---|---|---|---|---|",
        ]
    else:
        lines = [
            "| Engineering Dimension | Qwen-RobotManip | Hunyuan-VLA 0.5 | FastWAM | Motubrain |",
            "|---|---|---|---|---|",
        ]
    sfx = "_zh" if zh else ""
    for row in resources["preprocessing_matrix"]:
        lines.append(
            f"| **{cell(row['aspect' + sfx])}** | {cell(row['qwen' + sfx])} | "
            f"{cell(row['hunyuan' + sfx])} | {cell(row['fastwam' + sfx])} | {cell(row['motubrain' + sfx])} |"
        )
    return "\n".join(lines)


def platforms_table(resources: dict[str, Any], works: list[dict[str, Any]], zh: bool = False) -> str:
    if zh:
        lines = ["| 平台 / 扫描集 / 仿真引擎 | 涉及工作数 | 核心能力与定位 |", "|---|:-:|---|"]
    else:
        lines = ["| Platform / Scanner / Engine | Works | Role across models, benchmarks & datasets |", "|---|:-:|---|"]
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
        g_anchor = GROUP_ANCHORS[g["key"]]
        g_cnt = sum(len(groups[c["key"]]) for c in taxonomy["categories"] if c["group"] == g["key"])
        g_title = f"{g['emoji']} {g['title_zh' if zh else 'title']}"
        lines.append(f"- [{g_title}](#{g_anchor}) <sub>{g_cnt}</sub>")
        for c in taxonomy["categories"]:
            if c["group"] != g["key"] or not groups[c["key"]]:
                continue
            ct = c["title_zh" if zh else "title"]
            lines.append(f"  - [{ct}](#cat-{c['key']}) <sub>{len(groups[c['key']])}</sub>")
    return "\n".join(lines)


def taxonomy_table(taxonomy: dict[str, Any], groups: dict[str, list[dict[str, Any]]], zh: bool = False) -> str:
    if zh:
        lines = ["| 大类名称 | 所属板块 | 核心配方 / 评测 / 监督信号 | 数量 |", "|---|:-:|---|:-:|"]
    else:
        lines = ["| Category | Pillar | What it discloses, evaluates, or delivers | Works |", "|---|:-:|---|:-:|"]
    for c in taxonomy["categories"]:
        ws = groups[c["key"]]
        if not ws:
            continue
        tp = GROUP_LABELS_ZH[c["group"]] if zh else GROUP_LABELS_EN[c["group"]]
        ct = c["title_zh" if zh else "title"]
        dl = c["delivers_zh" if zh else "delivers"]
        lines.append(f"| [{cell(ct)}](#cat-{c['key']}) | {tp} | {cell(dl)} | {len(ws)} |")
    return "\n".join(lines)


def upstream_pills_html(work: dict[str, Any]) -> str:
    links = work.get("upstream_links", [])
    if not links:
        return ""
    pills = []
    for item in links[:8]:
        nm = esc(item["name"])
        if item.get("id"):
            pills.append(f'<a href="#w-{esc(item["id"])}"><code>{nm}</code></a>')
        else:
            pills.append(f"<code>{nm}</code>")
    if len(links) > 8:
        pills.append(f"<sub>+{len(links) - 8}</sub>")
    return " ".join(pills)


def used_by_html(work: dict[str, Any], zh: bool = False) -> str:
    used = work.get("used_by_models", [])
    if not used:
        return ""
    lead = f"🔥 <b>被 {len(used)} 篇模型采用：</b>" if zh else f"🔥 <b>Adopted by {len(used)} models:</b> "
    links = [f'<a href="#w-{esc(m["id"])}">{esc(m["name"])}</a>' for m in used[:6]]
    extra = f" (+{len(used) - 6})" if len(used) > 6 else ""
    return f"<br><sub>{lead}{', '.join(links)}{extra}</sub>"


def entries_table_en(works: list[dict[str, Any]], group_key: str) -> str:
    col1 = {"model": "Model Paper", "benchmark": "Benchmark", "dataset": "Dataset", "adjacent": "Corpus"}[group_key]
    col2 = {
        "model": "Pretraining Scale · Upstream Recipe & Sampling Weights · Openness",
        "benchmark": "Verified Scale · Input → Output · Primary Metric",
        "dataset": "Verified Scale · Input → Supervision Target · Curation Focus",
        "adjacent": "Verified Scale · Input → Supervision Target · Curation Focus",
    }[group_key]
    lines = [
        "<table>",
        f'<thead><tr><th width="30%">{col1}</th><th width="54%">{col2}</th><th width="16%">Links</th></tr></thead>',
        "<tbody>",
    ]
    for w in works:
        target = primary_url(w)
        rb = w.get("retention_badge", "core")
        pill = f" <code>[{RETENTION_EN[rb]}]</code>" if (group_key in ("dataset", "adjacent") and rb != "core") else ""
        meta = f"{w['venue']} · {w['institution']}"
        if group_key == "model":
            up_html = upstream_pills_html(w)
            up_line = f"<br><b>Upstreams:</b> {up_html}" if up_html else ""
            desc = (f"<b>Scale:</b> {esc(w['scale_en'])}<br>"
                    f"<b>Recipe:</b> {esc(w['io_en'])}{up_line}<br>"
                    f"<b>Status:</b> {esc(w['metric_en'])}")
        elif group_key == "benchmark":
            desc = (f"<b>Scale:</b> {esc(w['scale_en'])}<br>"
                    f"<b>I/O:</b> {esc(w['io_en'])}<br>"
                    f"<b>Metric:</b> {esc(w['metric_en'])}{used_by_html(w, zh=False)}")
        else:
            desc = (f"<b>Scale:</b> {esc(w['scale_en'])}<br>"
                    f"<b>I/O:</b> {esc(w['io_en'])}<br>"
                    f"<b>Focus:</b> {esc(w['metric_en'])}{used_by_html(w, zh=False)}")
        lines.append(
            f'<tr><td><a id="w-{esc(w["id"])}"></a><a href="{esc(target)}"><b>{esc(w["name"])}</b></a>{pill}'
            f'<br><sub>{esc(meta)}</sub></td>'
            f'<td>{desc}</td>'
            f'<td align="center">{links_column(w)}</td></tr>'
        )
    lines.extend(["</tbody>", "</table>"])
    return "\n".join(lines)


def entries_table_zh(works: list[dict[str, Any]], group_key: str) -> str:
    col1 = {"model": "模型论文", "benchmark": "评测基准", "dataset": "训练数据集", "adjacent": "相邻语料"}[group_key]
    col2 = {
        "model": "训练规模 · 上游数据配方与采样权重 · 开放状态",
        "benchmark": "规模核验 · 输入 → 输出 · 评测指标",
        "dataset": "规模核验 · 输入 → 输出 · 入训定位与反向引用",
        "adjacent": "规模核验 · 输入 → 输出 · 核心定位",
    }[group_key]
    lines = [
        "<table>",
        f'<thead><tr><th width="30%">{col1}</th><th width="54%">{col2}</th><th width="16%">直达链接</th></tr></thead>',
        "<tbody>",
    ]
    for w in works:
        target = primary_url(w)
        rb = w.get("retention_badge", "core")
        show_rb = group_key in ("dataset", "adjacent") and (rb != "core" or w["category"] in ("d1-pretrain-teleop", "d6-sim-twins"))
        pill = f" <code>[{RETENTION_ZH[rb]}]</code>" if show_rb else ""
        meta = f"{w['venue']} · {w['institution']}"
        scale_first = w["scale_zh"].splitlines()[0].lstrip("• ").strip()
        if group_key == "model":
            up_html = upstream_pills_html(w)
            up_line = f"<br><b>核心上游：</b>{up_html}" if up_html else ""
            feat_first = w["feature_zh"].splitlines()[0].strip()
            desc = (f"<b>规模：</b>{esc(scale_first)}{up_line}<br>"
                    f"<b>配方：</b>{esc(w['source_zh'])}<br>"
                    f"{esc(feat_first)}")
        elif group_key == "benchmark":
            desc = (f"{esc(scale_first)}<br>"
                    f"<b>输入→输出：</b>{esc(w['io_in_zh'])} → {esc(w['io_out_zh'])}<br>"
                    f"<b>🎯 指标：</b>{esc(w['metric_zh'])}{used_by_html(w, zh=True)}")
        else:
            feat_first = w["feature_zh"].splitlines()[0].strip()
            desc = (f"{esc(scale_first)}<br>"
                    f"<b>输入→输出：</b>{esc(w['io_in_zh'])} → {esc(w['io_out_zh'])}"
                    f"<br>{esc(feat_first)}{used_by_html(w, zh=True)}")
        lines.append(
            f'<tr><td><a id="w-{esc(w["id"])}"></a><a href="{esc(target)}"><b>{esc(w["name_zh"])}</b></a>{pill}'
            f'<br><sub>{esc(meta)}</sub></td>'
            f'<td>{desc}</td>'
            f'<td align="center">{links_column(w)}</td></tr>'
        )
    lines.extend(["</tbody>", "</table>"])
    return "\n".join(lines)


def details_en(works: list[dict[str, Any]], taxonomy: dict[str, Any], group_key: str) -> str:
    src_labels = {s["key"]: s["label"] for s in taxonomy["source_tags"]}
    items = []
    for w in works:
        case_str = f" *([Case figure]({w['case_image']}))*" if w.get("case_image") else ""
        vlm_str = f" `[335-survey: {w['vlm_recipe']['total']} task subsets]`" if w.get("vlm_recipe") else ""
        items.append(f"- **{w['name']}** (`{src_labels[w['source_tag']]}`){vlm_str} — {w['how_en']}{case_str}")
    hdr = "Recipe engineering & curation notes" if group_key == "model" else "Data provenance, annotation & key highlights"
    return f"<details>\n<summary><b>{hdr}</b></summary>\n\n" + "\n".join(items) + "\n\n</details>"


def details_zh(works: list[dict[str, Any]], group_key: str) -> str:
    doc_link = {
        "model": "docs/models_zh.md",
        "benchmark": "docs/benchmarks_zh.md",
        "dataset": "docs/datasets_zh.md",
        "adjacent": "docs/datasets_zh.md",
    }[group_key]
    blocks = []
    for w in works:
        ann_line = " ； ".join(ln.lstrip("• ").strip() for ln in w["annotation_zh"].splitlines())
        extra_scale = w["scale_zh"].splitlines()[1].lstrip("• ").strip() if len(w["scale_zh"].splitlines()) > 1 else ""
        hf_note = f"（{extra_scale}）" if extra_scale else ""
        tail_links = []
        if w.get("case_image"):
            tail_links.append(f"[Case 图]({w['case_image']})")
        tail_links.append(f"[完整卡片]({doc_link}#{w['id']})")
        if group_key == "model":
            blocks.append(
                f"- **{w['name_zh']}** `{w['code_id']}` — **数据处理与策略：** {ann_line} ｜ "
                f"**开放状态：** {w.get('metric_zh', '')} *({' · '.join(tail_links)})*"
            )
        else:
            src_line = " ； ".join(ln.lstrip("• ").strip() for ln in w["source_zh"].splitlines())
            blocks.append(
                f"- **{w['name_zh']}** `{w['code_id']}`{hf_note} — **数据源：** {src_line} ｜ "
                f"**标注：** {ann_line} *({' · '.join(tail_links)})*"
            )
    hdr = ("展开查看本类模型的：数据处理策略 · 采样归一化细节 · 335 子集手册链接"
           if group_key == "model"
           else "展开查看本类全部条目的：HF 分片实测 · 原始传感器/数据源 · 标注方法 · 完整卡片")
    return f"<details>\n<summary><b>{hdr}</b></summary>\n\n" + "\n".join(blocks) + "\n\n</details>"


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
        lead = "核心配方 / 交付：" if zh else "Discloses / Delivers:"
        parts = [
            f'<a id="cat-{cat["key"]}"></a>\n### {title} <sub>({len(ws)})</sub>',
            f"> **{lead}** {deliv}.<br>\n> {desc}",
        ]
        subs = cat["subcategories"]
        for sub in subs:
            sws = [w for w in ws if w["subcategory"] == sub["key"]]
            if not sws:
                continue
            if len(subs) > 1:
                parts.append(f"#### {sub['title_zh' if zh else 'title']}")
            parts.append(entries_table_zh(sws, group_key) if zh else entries_table_en(sws, group_key))
        parts.append(details_zh(ws, group_key) if zh else details_en(ws, taxonomy, group_key))
        back = "返回目录 ↑" if zh else "back to contents ↑"
        parts.append(f'<p align="right"><a href="#contents">{back}</a></p>')
        blocks.append("\n\n".join(parts))
    return "\n\n".join(blocks)


def render_full_cards_zh(taxonomy: dict[str, Any], groups: dict[str, list[dict[str, Any]]],
                         group_keys: tuple[str, ...], hdr: str) -> str:
    lines = [
        "<!-- Generated by scripts/build.py from data/. Do not edit by hand. -->",
        f"# {hdr}",
        "",
        "> 返回主页：[English Map (`README.md`)](../README.md) · [简体中文全景图谱 (`README_zh.md`)](../README_zh.md) · [交互检索站 (`site/index.html`)](../site/index.html)",
        "",
    ]
    for cat in taxonomy["categories"]:
        ws = groups[cat["key"]]
        if cat["group"] not in group_keys or not ws:
            continue
        lines.append(f"## {cat['title_zh']} ({len(ws)})")
        lines.append("")
        for sub in cat["subcategories"]:
            sws = [w for w in ws if w["subcategory"] == sub["key"]]
            if not sws:
                continue
            if len(cat["subcategories"]) > 1:
                lines.append(f"### {sub['title_zh']}")
                lines.append("")
            for w in sws:
                lines.append(f'<a id="{w["id"]}"></a>')
                lines.append(f"#### [{w['code_id']}] {w['name_zh']} ({w['venue']} · {w['institution']})")
                lines.append("")
                lks = []
                if w.get("paper"): lks.append(f"[Paper]({w['paper']})")
                if w.get("code"): lks.append(f"[GitHub]({w['code']})")
                if w.get("data"): lks.append(f"[HuggingFace]({w['data']})")
                if w.get("project"): lks.append(f"[Website]({w['project']})")
                if lks:
                    lines.append(f"**直达链接：** {' · '.join(lks)}")
                    lines.append("")
                if w.get("case_image"):
                    lines.append(f'<img src="../{w["case_image"]}" alt="{esc(w["name"])}" width="520">')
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
                if w.get("metric_zh"):
                    lbl = "开放状态" if w["kind"] == "model" else "🎯 评测指标"
                    lines.append(f"- **{lbl}：** {w['metric_zh']}")
                if w.get("vlm_recipe"):
                    vr = w["vlm_recipe"]
                    lines.append("")
                    lines.append(f"<details><summary><b>展开查看 {w['name_zh']} 全部 {vr['total']} 个训练任务子集明细（来自 335 条 VLM 溯源表）</b></summary>")
                    lines.append("")
                    lines.append("| 任务类别 | 数据集 / 子集名称 | 关联具名上游 | 原始数据开放 | 处理流程说明 |")
                    lines.append("|---|---|---|---|---|")
                    for s_item in vr["subsets"]:
                        ups = ", ".join(s_item["upstreams"]) if s_item["upstreams"] else "—"
                        lines.append(f"| {cell(s_item['cat'])} | {cell(s_item['subset'])} | {cell(ups)} | {cell(s_item['open'])} | {cell(s_item['proc'])} |")
                    lines.append("")
                    lines.append("</details>")
                lines.append("")
    return "\n".join(lines)


def common_counts(works: list[dict[str, Any]]) -> dict[str, str]:
    n_model = sum(w["kind"] == "model" for w in works)
    n_bench = sum(w["kind"] == "benchmark" for w in works)
    n_data = sum(w["kind"] == "dataset" for w in works)
    n_adj = sum(w["kind"] == "adjacent" for w in works)
    return {
        "N_WORKS": str(len(works)),
        "N_MODEL": str(n_model),
        "N_BENCH": str(n_bench),
        "N_DATA": str(n_data),
        "N_ADJ": str(n_adj),
        "N_DATA_ALL": str(n_data + n_adj),
    }


def render_readme_en(taxonomy: dict[str, Any], works: list[dict[str, Any]],
                     milestones: list[dict[str, Any]], resources: dict[str, Any]) -> str:
    groups = by_category(taxonomy, works)
    replacements = {
        **common_counts(works),
        "BADGES": badges_header(taxonomy, works),
        "NEWS": "\n".join(f"- **{n['date']}** — {n['text']}" for n in resources["news"]),
        "MILESTONES": milestone_table(taxonomy, milestones, zh=False),
        "TOC": toc_block(taxonomy, groups, zh=False),
        "TAXONOMY_TABLE": taxonomy_table(taxonomy, groups, zh=False),
        "SOURCES_LIST": "\n".join(f"- **{s['label']}**: {s['description']}." for s in taxonomy["source_tags"]),
        "UPSTREAM_TABLE": upstream_table(resources, zh=False),
        "VLM_FREQ_TABLE": vlm_freq_table(resources, zh=False),
        "PREPROC_TABLE": preproc_table(resources, zh=False),
        "PLATFORMS": platforms_table(resources, works, zh=False),
        "MODELS": render_sections(taxonomy, groups, "model", zh=False),
        "BENCHMARKS": render_sections(taxonomy, groups, "benchmark", zh=False),
        "DATASETS": render_sections(taxonomy, groups, "dataset", zh=False),
        "ADJACENT": render_sections(taxonomy, groups, "adjacent", zh=False),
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
        **common_counts(works),
        "BADGES": badges_header(taxonomy, works),
        "NEWS_ZH": "\n".join(f"- **{n['date']}** — {n['text_zh']}" for n in resources["news"]),
        "MILESTONES_ZH": milestone_table(taxonomy, milestones, zh=True),
        "TOC_ZH": toc_block(taxonomy, groups, zh=True),
        "TAXONOMY_TABLE_ZH": taxonomy_table(taxonomy, groups, zh=True),
        "SOURCES_LIST_ZH": "\n".join(f"- **{s['label_zh']}**：{s['description_zh']}。" for s in taxonomy["source_tags"]),
        "UPSTREAM_TABLE_ZH": upstream_table(resources, zh=True),
        "VLM_FREQ_TABLE_ZH": vlm_freq_table(resources, zh=True),
        "PREPROC_TABLE_ZH": preproc_table(resources, zh=True),
        "PLATFORMS_ZH": platforms_table(resources, works, zh=True),
        "MODELS_ZH": render_sections(taxonomy, groups, "model", zh=True),
        "BENCHMARKS_ZH": render_sections(taxonomy, groups, "benchmark", zh=True),
        "DATASETS_ZH": render_sections(taxonomy, groups, "dataset", zh=True),
        "ADJACENT_ZH": render_sections(taxonomy, groups, "adjacent", zh=True),
    }
    tpl = TEMPLATE_ZH.read_text(encoding="utf-8")
    for k, v in replacements.items():
        tpl = tpl.replace("{{" + k + "}}", v)
    leftover = re.findall(r"\{\{[A-Z_]+\}\}", tpl)
    if leftover:
        raise DataError(f"Unreplaced placeholders in readme_zh_template.md: {leftover}")
    return tpl


# --------------------------------------------------------------------------- 7. Interactive Editorial Web Explorer


def render_site(taxonomy: dict[str, Any], works: list[dict[str, Any]],
                milestones: list[dict[str, Any]], resources: dict[str, Any]) -> str:
    payload = json.dumps(
        {
            "updated": taxonomy["updated"],
            "groups": taxonomy["groups"],
            "categories": taxonomy["categories"],
            "sources": taxonomy["source_tags"],
            "dims": taxonomy["eval_dims"],
            "upstream_leaderboard": resources["upstream_leaderboard"],
            "vlm_freq_leaderboard": resources["vlm_freq_leaderboard"],
            "preprocessing_matrix": resources["preprocessing_matrix"],
            "platforms": resources["platforms"],
            "milestones": [
                {"id": m["id"], "month": m["month"], "name": m["name"], "name_zh": m["name_zh"],
                 "kind": m["kind"], "institution": m["institution"], "keyword": m["keyword"], "keyword_zh": m["keyword_zh"]}
                for m in milestones
            ],
            "works": works,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ).replace("</", "<\\/")
    tpl = TEMPLATE_SITE.read_text(encoding="utf-8")
    if "__DATA__" not in tpl:
        raise DataError("scripts/site_template.html missing __DATA__ token")
    return tpl.replace("__DATA__", payload)


# --------------------------------------------------------------------------- Asset & Anchor Verification


def check_markdown_integrity(md_text: str, label: str, generated_files: dict[Path, str], stale: list[Path]) -> list[str]:
    errors: list[str] = []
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
            files[FIGURES / f"upstream{mid}-{theme.name}.svg"] = render_upstream(resources, theme, zh=zh)
            files[FIGURES / f"taxonomy{mid}-{theme.name}.svg"] = render_taxonomy(taxonomy, groups, theme, zh=zh)
            files[FIGURES / f"sources{mid}-{theme.name}.svg"] = render_sources_matrix(taxonomy, groups, theme, zh=zh)
            files[FIGURES / f"map-models{mid}-{theme.name}.svg"] = render_map(taxonomy, groups, theme, ("model",), zh=zh)
            files[FIGURES / f"map-benchmarks{mid}-{theme.name}.svg"] = render_map(taxonomy, groups, theme, ("benchmark",), zh=zh)
            files[FIGURES / f"map-datasets{mid}-{theme.name}.svg"] = render_map(taxonomy, groups, theme, ("dataset", "adjacent"), zh=zh)
            files[FIGURES / f"evaluation{mid}-{theme.name}.svg"] = render_evaluation(taxonomy, groups, theme, zh=zh)

    cnts = common_counts(works)
    files[README_EN] = render_readme_en(taxonomy, works, milestones, resources)
    files[README_ZH] = render_readme_zh(taxonomy, works, milestones, resources)
    files[DOC_MODEL_ZH] = render_full_cards_zh(taxonomy, groups, ("model",), f"🧪 模型论文与数据配方完整手册（{cnts['N_MODEL']} 篇 · 含 335 条 VLM 子集明细）")
    files[DOC_BENCH_ZH] = render_full_cards_zh(taxonomy, groups, ("benchmark",), f"📊 评测基准完整调研卡片手册（{cnts['N_BENCH']} 项）")
    files[DOC_DATA_ZH] = render_full_cards_zh(taxonomy, groups, ("dataset", "adjacent"), f"📦 训练数据集与相邻方向完整卡片手册（{cnts['N_DATA_ALL']} 项）")
    files[SITE] = render_site(taxonomy, works, milestones, resources)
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
