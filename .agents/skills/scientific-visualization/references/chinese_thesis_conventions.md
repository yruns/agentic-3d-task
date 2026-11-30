# Chinese Academic Thesis & Paper Conventions (Repository Supplement)

When generating Chinese academic figures (e.g., master's thesis chapters, Feishu Docx
reports, or bilingual manuscripts) in this repository, apply these verified rules on top
of the core `scientific-visualization` workflow:

1. **Mandatory Mixed Typography (Chinese Songti + English Times New Roman)**:
   - Import `chinese_academic_context` and `save_publication_figure` from
     `assets.plotting.chinese_academic_style`.
   - Pass an ordered concrete family list directly to `rcParams["font.family"]`
     (`["Times New Roman", "Liberation Serif", "SimSun", "Noto Serif CJK SC"]` resolved
     to installed faces), **never** `font.family = "serif"` (which locks onto the first
     Latin font and drops CJK glyphs) and **never** `FontProperties(fname="...NotoSerifCJK-Regular.ttc").get_name()`
     (which selects TTC index 0 `Noto Serif CJK JP` Japanese Kanji variants).
   - Keep `mathtext.fontset = "stix"` for pure math formulas, and **never** mix `$...$`
     mathtext delimiters inside strings containing CJK characters (use plain Unicode
     `k`, `≤`, `↑`, `↓` in mixed Chinese labels to prevent `Font 'default' does not have a glyph`
     warnings).

2. **Portrait Page-Width Two-Row Multi-Panel Layouts (`figsize` width `~7.6–8.0 in`)**:
   - On portrait A4 thesis pages (`~155–160 mm` text column) or Feishu Docx (`820 px`),
     squeezing 3–4 panels into a single wide `13.6 in` row shrinks every sub-panel and
     font by >50%. Prefer **two-row layouts**:
     * **4-panel qualitative figures (e.g., Fig 3-4)**: `2 × 2` grid (`(a, b)` top,
       `(c, d)` bottom). Crop an isotropic (`1 m : 1 m`, zero distortion) world window
       satisfying `span_x = span_y * (W_im / H_im)` around the active room rows/columns
       so the BEV map has the exact same `4:3` rectangle dimensions as the RGB frames.
     * **3-panel quantitative figures (e.g., Fig 3-5)**: 2-row hierarchical `GridSpec`
       with full-width parameter curve `(a)` on Row 1 and paired categorical bar charts
       `(b)` + `(c)` side-by-side on Row 2, keeping all four outer edges flush.
   - Cull ceiling mesh triangles (~82nd Z-percentile) and blend vertex colors 15% toward
     paper white so vector frustums, trajectories, and thin white-pill callouts remain
     crisp and legible.

3. **Terminology & Single-Source Data Guardrails**:
   - Never include internal fold nicknames (`pilot50`, `pilot300`, `strat150`,
     `strat600`, `flip41`, `prefix5`), "freeze/no-finetuning" phrasing (`免微调`,
     `无需微调`, `不微调参数`), or literal `"图像预算"` (`image budget` -> use
     `返回关键帧数量 k` / `输入图像数量` / `少帧输入区间`).
   - Drive plots from frozen JSON summaries under `assets/<topic>/data/` and archive
     final `400 DPI` `.png` + `Type 42` `.pdf` outputs + `manifest.json` under
     `assets/<topic>/figures/` rather than leaving deliverables in `tmp/`.

Full reference: `docs/chinese_academic_figure_guide.md`.
