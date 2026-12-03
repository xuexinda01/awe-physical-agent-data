# Contributing to Awesome-Physical-Agent-Data

Thank you for helping keep **Awesome-Physical-Agent-Data** accurate, clean, and up to date!

Everything in `README.md`, `README_zh.md`, `assets/figures/`, and `site/index.html` is **generated deterministically from `data/`** using only the Python 3 standard library. Please **do not hand-edit `README.md` or `README_zh.md`**.

---

## Scope & Curation Standards

We welcome **Model Papers (disclosing data recipes)** as well as **Data Papers (benchmarks, training datasets, digital-twin asset banks, and RL sandboxes)** across four pillars:
1. **`🧪 Model Papers & Data Recipes` (`kind: "model"`)** — Embodied Brain VLMs, Cross-Embodiment VLAs, World-Action Models (WAMs), and UMI/Tactile policies that document upstream dataset mixtures, post-cleaning effective hours, sampling weights, or coordinate/action preprocessing.
2. **`📊 Benchmarks` (`kind: "benchmark"`)** — Held-out evaluation suites across 3D spatial geometry, closed-loop manipulation, active perception/memory, process verification/safety, physical intuition, and executable simulation.
3. **`📦 Training Datasets` (`kind: "dataset"`)** — Real-robot teleoperation factories, 2D/3D spatial grounding & CoT mixtures, egocentric 3D hand-tracked videos, articulated URDF/MJCF/USD twins, and contact SysID corpora.
4. **`🔭 Adjacent Directions` (`kind: "adjacent"`)** — Executable Python/API tool sandboxes, general multimodal anti-hallucination sets, 10M-scale GUI grounding, and cross-OS CUA trajectories.

### Audit Rules (Required for Every Entry)
- **Sensor & Depth Honesty**: Explicitly state whether depth/3D/pose labels come from hardware sensors (RGB-D / LiDAR / mocap / 6-axis wrench), offline SfM/SLAM reconstruction, monocular estimation, or synthetic simulation rendering.
- **HuggingFace Split & Row Hygiene**: Distinguish paper-reported totals from actual public HuggingFace Parquet rows or raw tar/zip archives, and explicitly isolate evaluation/test splits from training splits.
- **Canonical Placement**: Each benchmark or dataset belongs to **one primary category and sub-category**, ordered left-to-right / top-to-bottom by recommended evaluation or training priority.

---

## Two Ways to Contribute

### 1. Open an Issue
Use the [**Add a Benchmark / Dataset**](.github/ISSUE_TEMPLATE/add-dataset.yml) issue form with links to the paper, code, HuggingFace dataset, and a one-sentence description of its input, output, and raw data source.

### 2. Submit a Pull Request
1. Add a compressed Case preview image (`max_dim <= 880px`, JPEG, `< 150 KB`) under `assets/cases/<slug>.jpg`.
2. Add your entry to `data/works.json` (copy a neighboring entry in the same `category` and `subcategory` for all required English and Chinese fields).
3. Regenerate and verify all outputs locally:

```bash
python3 scripts/build.py          # regenerates README.md, README_zh.md, docs/*_zh.md, 36 SVGs, and site/index.html
python3 scripts/build.py --check  # CI check: exits 0 only when all generated files and anchors/links are valid
```

4. Commit `data/works.json`, optional `assets/cases/<slug>.jpg`, and the regenerated files together.

---

## `data/works.json` Field Reference

| Field | Description |
|---|---|
| `id`, `code_id` | Unique lowercase slug (`m01-robobrain-2`, `b01-anywhere3d-bench`, `d01-...`) and catalog ID (`M01` / `B01` / `D01` / `T01`) |
| `name`, `name_zh` | English and Chinese display titles |
| `year`, `venue`, `institution` | Publication/release year (`int`), venue (`CVPR 2025`, `ICLR 2026`, `arXiv 2026`), and lead affiliation |
| `kind`, `category`, `subcategory` | `"model"`, `"benchmark"`, `"dataset"`, or `"adjacent"`, plus `category` and `subcategory` from `data/taxonomy.json` |
| `source_tag` | Primary raw data provenance (`real-robot`, `scan-rgbd`, `physics-sim`, `cad-code`, `ego-video`, `gui-tool`) |
| `eval_dims` | List of capability keys from `data/taxonomy.json` (`geometry-3d`, `closed-loop-action`, etc.) |
| `upstreams` | *(For `kind: "model"`)* List of canonical upstream dataset names adopted by the model |
| `paper`, `code`, `data`, `project` | URLs (`data` points to HuggingFace or official dataset host) |
| `case_image` | Optional relative path to compressed figure (`assets/cases/<slug>.jpg`, or `""` if none) |
| `scale_en`, `io_en`, `metric_en`, `how_en` | Concise English summary fields for `README.md` and English web view |
| `scale_zh`, `source_zh`, `annotation_zh`, `feature_zh`, `io_in_zh`, `io_out_zh`, `case_fig_zh` | Detailed curated Chinese fields for `README_zh.md` and Chinese web view |
