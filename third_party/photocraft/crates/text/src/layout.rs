//! Shaping and layout of a text layer's model into positioned glyphs (text-space pixels, y down,
//! first baseline of point text at y = 0).
//!
//! Each paragraph is shaped and line-broken by parley (HarfRust shaping, Unicode bidi and line
//! breaking); paragraphs are then stacked with Photoshop's rules: baseline-to-baseline distance =
//! the largest leading on the line (auto leading = paragraph factor × size), space before/after,
//! indents, and point-text alignment around the anchor.
//!
//! **Vertical type** (tategaki) is laid out in the same *line space* and then turned 90° clockwise
//! into text space: a line becomes a column running top to bottom, and successive columns advance
//! right to left. Within a column, CJK characters stay upright (centred on the column, placed with
//! the font's vertical metrics: `VORG`, `vhea`/`vmtx`, else the ideographic em box) and use the
//! font's vertical alternates (`vert`) for punctuation, brackets and the long-vowel mark. Roman
//! and punctuation runs follow comic groups and explicit orientation overrides. Lines, clusters, carets
//! and hit tests stay in line space; [`TextLayout::to_text`] / [`TextLayout::to_line`] convert.

use icu_properties::{
    CodePointMapData,
    props::{GeneralCategory, LineBreak},
};
use std::borrow::Cow;
use std::collections::HashMap;
use std::ops::Range;

use crate::mojikumi;
use parley::{FontData, FontFamily, FontFeatures, FontStyle, FontVariations, FontWeight, Layout, LayoutContext, PositionedLayoutItem, StyleProperty};
use photocraft_doc::TextLayer;
use photocraft_doc::text::{BlockAlign, Caps, CharStyle, FontBaseline, Kerning, Orientation, ParagraphStyle, TextShape};
use skrifa::{GlyphId, raw::types::Tag};

use crate::fonts::FontDb;

mod area;
mod lines;
mod navigate;
mod paragraphs;
mod shaping;
mod style;
pub(crate) mod vertical;

#[cfg(test)]
pub(crate) use area::AREA_PASSES;
pub use navigate::{byte_index, char_index, hit_char, line_edge, line_index, line_step, text_point_inside, word_boundary};
use paragraphs::next_tab_stop;
pub use paragraphs::{DEFAULT_TAB_STOP_PT, split_paragraphs};
use shaping::{Para, resolve_run_styles, running_starts, small_caps_modes};
#[cfg(test)]
use style::{SMCP_PROBES, feature_list, variation_list};
use style::{SmallCapsMode, probe_smcp, small_caps_mode, style_props};
#[cfg(test)]
pub(crate) use style::{hangul_runs, synthetic_bold};
pub(crate) use style::{nominal_ascent, variation_axes};
use vertical::VerticalForm;

/// Index of the run containing byte offset `off`, given each run's start offset (non-decreasing):
/// the last run starting at or before `off`, or 0 when none does. Binary search, so a layer with
/// many runs doesn't make per-character lookups quadratic.
fn run_index_at(run_starts: &[usize], off: usize) -> usize {
    run_starts.partition_point(|&s| s <= off).saturating_sub(1)
}

/// Character style index and the orientation of the characters shaped with it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct RunBrush(u32, VerticalForm);

pub(crate) fn glyph_scale(scale: f32) -> f32 {
    if scale.is_finite() && scale > 0.0 { scale } else { 1.0 }
}

pub(crate) fn shaping_scale(style: &CharStyle, vertical: bool) -> f32 {
    glyph_scale(if vertical { style.vertical_scale } else { style.horizontal_scale })
}

fn cross_scale(style: &CharStyle, vertical: bool) -> f32 {
    glyph_scale(if vertical { style.horizontal_scale } else { style.vertical_scale })
}

// East Asian line composition keeps inseparable marks together and treats directional
// quotes as opening and closing punctuation next to ideographs. Other boundaries use ICU.
fn cjk_line_break(cx: parley::LineBreakContext, vertical: bool) -> Option<bool> {
    use LineBreak as Break;

    let breaks = CodePointMapData::<Break>::new();
    let categories = CodePointMapData::<GeneralCategory>::new();
    let before = breaks.get(cx.before);
    // Keep the preceding glyph in the current column when only the full stop overflows.
    if vertical && cx.after == '。' && !matches!(before, Break::OpenPunctuation | Break::WordJoiner | Break::Glue | Break::ZWJ) {
        return Some(true);
    }
    match (before, breaks.get(cx.after)) {
        (Break::Ideographic, Break::Inseparable) => Some(true),
        (Break::Ideographic, Break::Quotation) if categories.get(cx.after) == GeneralCategory::InitialPunctuation => Some(true),
        (Break::Quotation, Break::Ideographic) if categories.get(cx.before) == GeneralCategory::FinalPunctuation => Some(true),
        _ => None,
    }
}

/// How a placed glyph's outline is oriented in text space.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GlyphOrient {
    /// Horizontal type: origin on the baseline, outline upright.
    #[default]
    Horizontal,
    /// Vertical type, upright: the origin is the glyph's horizontal origin (left end of its
    /// advance, on its baseline); baseline shift moves it right.
    Upright,
    /// Vertical type, rotated 90° clockwise about its origin (the baseline runs downwards).
    Rotated,
}

/// A font instance used by some glyphs.
#[derive(Clone, Debug)]
pub struct GlyphFace {
    pub font: FontData,
    /// Normalised variation coordinates (F2Dot14 bits).
    pub coords: Vec<i16>,
    pub size_px: f32,
    /// Synthetic bold requested by font matching (face lacks the weight).
    pub embolden: bool,
    /// Synthetic oblique angle in degrees (face lacks italics).
    pub skew_deg: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlacedGlyph {
    pub(crate) scale_x: f32,
    pub face: u32,
    pub id: u32,
    /// Pen position (text space px): x along the baseline, y = baseline (before baseline shift).
    pub x: f32,
    pub y: f32,
    /// Character run index (into [`TextLayout::styles`]).
    pub style: u32,
    /// Orientation of the outline (vertical type).
    pub orient: GlyphOrient,
    /// Optional line-space glyph center before rotation into text space.
    pub line_center: Option<f32>,
}

/// Underline/strikethrough rectangle (text space px).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecorationRect {
    pub round: bool,
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub style: u32,
}

/// A line (a column in vertical type) in line space: `x` runs along the line and `baseline` is the
/// cross-line position. In vertical type `baseline` is the column's centre line and
/// `ascent`/`descent` are the column's half widths on either side.
#[derive(Clone, Debug, PartialEq)]
pub struct LineInfo {
    /// Unscaled type metrics used when projecting the baseline spacing into editable PSD text.
    pub(crate) nominal_size: f32,
    pub(crate) nominal_leading: f32,
    /// The distance from the preceding baseline, before paragraph spacing.
    pub(crate) baseline_step: f32,

    /// Byte range in the layer text (without the paragraph break).
    pub range: Range<usize>,
    pub baseline: f32,
    /// Visual extent along the baseline.
    pub x0: f32,
    pub x1: f32,
    pub ascent: f32,
    pub descent: f32,
    pub paragraph: usize,
}

/// A grapheme cluster (caret stops, hit testing, selection), in line space.
#[derive(Clone, Debug, PartialEq)]
pub struct ClusterInfo {
    pub combined: Option<[f32; 4]>,
    pub range: Range<usize>,
    pub x: f32,
    pub advance: f32,
    pub line: usize,
    pub rtl: bool,
}

/// Result of laying out a text layer.
#[derive(Clone, Debug, Default)]
pub struct TextLayout {
    pub faces: Vec<GlyphFace>,
    pub glyphs: Vec<PlacedGlyph>,
    /// Layer-text byte range represented by each glyph, in the same order as `glyphs`.
    pub glyph_ranges: Vec<Range<usize>>,
    pub decorations: Vec<DecorationRect>,
    pub lines: Vec<LineInfo>,
    pub clusters: Vec<ClusterInfo>,
    /// Resolved character styles (one per run of the layer).
    pub styles: std::sync::Arc<[CharStyle]>,
    pub(crate) japanese_styles: Vec<bool>,
    /// Comic groups in source coordinates, also used when writing editable PSD text.
    pub(crate) comic_groups: crate::comic::Groups,
    pub(crate) comic_cells: HashMap<usize, crate::comic::CellAdjustment>,
    pub(crate) inline_offset: f32,
    pub block_offset: f32,
    /// Byte offset in the layer text where each run of [`Self::styles`] starts.
    pub run_starts: Vec<usize>,
    /// Pixels per point used (dpi / 72).
    pub px_per_pt: f32,
    /// Vertical type: line space is turned 90° clockwise into text space.
    pub vertical: bool,
}

impl TextLayout {
    /// Line space → text space: the identity for horizontal type; for vertical type the line
    /// direction points down and the cross-line direction (towards the next line) points left.
    pub fn to_text(&self, x: f32, y: f32) -> (f32, f32) {
        if self.vertical { (-y, x) } else { (x, y) }
    }

    /// Text space → line space (inverse of [`Self::to_text`]).
    pub fn to_line(&self, x: f32, y: f32) -> (f32, f32) {
        if self.vertical { (y, -x) } else { (x, y) }
    }

    /// Anchor the shaped block once in line space. Keep the requested alignment
    /// between the two edge anchors, even for an exact fit or oversized type.
    pub(crate) fn align_box(&mut self, layer: &TextLayer) {
        let TextShape::Box { x, y, width, height } = layer.shape else { return };
        let align = layer.block_align;
        let use_ink = comic_frame(layer);
        if !use_ink && align == BlockAlign::Start {
            return;
        }
        let Some(bounds) = self.line_bounds() else { return };
        let (u, v, span, depth) = if self.vertical { (y, -(x + width), height, width) } else { (x, y, width, height) };
        let grid = align.grid_index();
        let ink = if use_ink || align == BlockAlign::Center || grid.is_some() {
            crate::render::ink_bounds(self).map(|b| {
                let [l, t, r, b] = b.map(|f| f as f32);
                if self.vertical { [t, -r, b, -l] } else { [l, t, r, b] }
            })
        } else {
            None
        };
        let [l, t, r, b] = ink.unwrap_or(bounds);
        let (inline, block) = if let Some(cell) = grid {
            // Lines already have their relative paragraph alignment. Position the
            // entire ink rectangle once, in the same coordinates as the carets.
            let (fx, fy) = ((cell % 3) as f32 * 0.5, (cell / 3) as f32 * 0.5);
            let (along, across) = if self.vertical { (fy, 1.0 - fx) } else { (fx, fy) };
            (u - l + (span - (r - l)) * along, v - t + (depth - (b - t)) * across)
        } else {
            // Preserve the original logical anchors and edge bearings of old pages.
            let anchor = match align {
                BlockAlign::Center => v + (depth - t - b) * 0.5,
                BlockAlign::End => v + (depth - (bounds[3] - bounds[1])).max(0.0) - bounds[1],
                _ => 0.0,
            };
            if use_ink && ink.is_some() {
                let position = |preferred: f32, start: f32, end: f32| preferred.clamp(start.min(end), start.max(end));
                (position(0.0, u - l, u + span - r), position(anchor, v - t, v + depth - b))
            } else {
                (0.0, anchor)
            }
        };
        if inline == 0.0 && block == 0.0 {
            return;
        }
        self.inline_offset = inline;
        self.block_offset = block;
        let (dx, dy) = self.to_text(inline, block);
        for glyph in &mut self.glyphs {
            glyph.x += dx;
            glyph.y += dy;
            if let Some(center) = &mut glyph.line_center {
                *center += inline;
            }
        }
        for decoration in &mut self.decorations {
            decoration.x0 += dx;
            decoration.y0 += dy;
            decoration.x1 += dx;
            decoration.y1 += dy;
        }
        for cluster in &mut self.clusters {
            cluster.x += inline;
            if let Some(b) = &mut cluster.combined {
                b[0] += dx;
                b[1] += dy;
                b[2] += dx;
                b[3] += dy;
            }
        }
        for line in &mut self.lines {
            line.x0 += inline;
            line.x1 += inline;
            line.baseline += block;
        }
    }

    /// Logical bounds (x0, y0, x1, y1) of all lines, text space.
    pub fn bounds(&self) -> Option<[f32; 4]> {
        let b = self.line_bounds()?;
        Some(if self.vertical { [-b[3], b[0], -b[1], b[2]] } else { b })
    }

    /// Logical bounds of all lines in line space (equal to [`Self::bounds`] for horizontal type).
    pub fn line_bounds(&self) -> Option<[f32; 4]> {
        self.lines.iter().fold(None, |acc, l| {
            let r = [l.x0, l.baseline - l.ascent, l.x1, l.baseline + l.descent];
            Some(match acc {
                None => r,
                Some(a) => [a[0].min(r[0]), a[1].min(r[1]), a[2].max(r[2]), a[3].max(r[3])],
            })
        })
    }

    /// Whether boxed text doesn't all fit its shape: a box's layout drops the lines that
    /// overflow (`layout` breaks out of the line loop), so any character the laid-out lines
    /// don't cover — the last line's range ends short of the whole text — points at dropped
    /// content. Text that fits completely covers its end: paragraph breaks are inside their
    /// lines, and a trailing empty paragraph that fits gains its own (empty) line. Empty text
    /// has nothing to drop. Callers gate this on the shape being a box; point text has no box
    /// to overflow.
    pub fn overflows(&self, text: &str) -> bool {
        !text.is_empty() && self.lines.last().is_none_or(|ln| ln.range.end < text.len())
    }

    /// Byte offset of the caret nearest to a text-space point.
    pub fn hit_test(&self, x: f32, y: f32) -> usize {
        let (x, y) = self.to_line(x, y);
        self.hit_test_line(x, y)
    }

    /// The visual line nearest to a line-space ordinate, including its ascent and descent.
    /// Pointer hit testing uses this even where adjacent lines share a caret byte offset.
    fn closest_line(&self, y: f32) -> Option<(usize, &LineInfo)> {
        self.lines.iter().enumerate().min_by(|a, b| {
            let d = |l: &LineInfo| {
                if y < l.baseline - l.ascent {
                    l.baseline - l.ascent - y
                } else if y > l.baseline + l.descent {
                    y - l.baseline - l.descent
                } else {
                    0.0
                }
            };
            d(a.1).total_cmp(&d(b.1))
        })
    }

    /// Byte offset of the caret nearest to a line-space point.
    pub fn hit_test_line(&self, x: f32, y: f32) -> usize {
        let Some((li, _)) = self.closest_line(y) else {
            return 0;
        };
        let (tx, ty) = self.to_text(x, y);
        if let Some((cluster, bounds)) =
            self.clusters.iter().filter(|c| c.line == li).filter_map(|c| c.combined.filter(|b| ty >= b[1] && ty < b[3]).map(|b| (c, b))).min_by(
                |(_, a), (_, b)| {
                    let distance = |r: &[f32; 4]| (r[0] - tx).max(0.0).max(tx - r[2]);
                    distance(a).total_cmp(&distance(b))
                },
            )
        {
            return if tx < (bounds[0] + bounds[2]) * 0.5 { cluster.range.start } else { cluster.range.end };
        }
        self.hit_test_x_on_line(li, x)
    }

    fn hit_test_x_on_line(&self, line_index: usize, x: f32) -> usize {
        let Some(line) = self.lines.get(line_index) else { return 0 };
        let mut best = (f32::MAX, line.range.end);
        for c in self.clusters.iter().filter(|c| c.line == line_index) {
            let mid = c.x + c.advance / 2.0;
            let (before, after) = if c.rtl { (c.range.end, c.range.start) } else { (c.range.start, c.range.end) };
            let (dist, off) = if x < mid { ((x - c.x).abs(), before) } else { ((x - c.x - c.advance).abs(), after) };
            if dist < best.0 {
                best = (dist, off);
            }
        }
        best.1
    }

    /// The caret for a byte offset as a text-space segment (its two end points).
    pub fn caret_segment(&self, offset: usize) -> [(f32, f32); 2] {
        if let Some(segment) = self.combined_caret(offset) {
            return segment;
        }
        let (x, top, bottom) = self.caret(offset);
        [self.to_text(x, top), self.to_text(x, bottom)]
    }

    /// A horizontal group within a column has vertical caret strokes in text space.
    pub fn combined_caret(&self, offset: usize) -> Option<[(f32, f32); 2]> {
        if !self.vertical {
            return None;
        }
        let next = self.clusters.iter().find(|c| c.range.start == offset);
        if let Some(b) = next.and_then(|c| c.combined) {
            return Some([(b[0], b[1]), (b[0], b[3])]);
        }
        if next.is_none()
            && let Some(b) = self.clusters.iter().find(|c| c.range.end == offset && c.combined.is_some()).and_then(|c| c.combined)
        {
            return Some([(b[2], b[1]), (b[2], b[3])]);
        }
        None
    }

    /// Caret geometry for a byte offset: (x, top, bottom) in line space (the same as text space
    /// for horizontal type; see [`Self::caret_segment`]). It is moved by [`Self::caret_shift`].
    pub fn caret(&self, offset: usize) -> (f32, f32, f32) {
        self.caret_with_shift(offset, self.caret_shift(offset))
    }

    /// Caret geometry with the typing style's baseline shift in line-space pixels.
    pub fn caret_with_shift(&self, offset: usize, shift: f32) -> (f32, f32, f32) {
        let span = |l: &LineInfo| (l.baseline - shift - l.ascent, l.baseline - shift + l.descent);
        for c in &self.clusters {
            if c.range.start == offset
                && let Some(l) = self.lines.get(c.line)
            {
                let x = if c.rtl { c.x + c.advance } else { c.x };
                let (top, bottom) = span(l);
                return (x, top, bottom);
            }
        }
        // End of a line (or empty line): after the last cluster of the line containing it.
        let li = self.lines.iter().position(|l| offset >= l.range.start && offset <= l.range.end).unwrap_or(self.lines.len().saturating_sub(1));
        match self.lines.get(li) {
            Some(l) => {
                let x = self
                    .clusters
                    .iter()
                    .filter(|c| c.line == li && c.range.end == offset)
                    .map(|c| if c.rtl { c.x } else { c.x + c.advance })
                    .next()
                    .unwrap_or(l.x1);
                let (top, bottom) = span(l);
                (x, top, bottom)
            }
            None => (0.0, 0.0, 0.0),
        }
    }

    /// How far baseline shift moves the glyphs of run `run` off their line (line space px; up in
    /// horizontal type and right in vertical type, so it is subtracted from a line's baseline).
    fn run_shift(&self, run: usize) -> f32 {
        let px = self.styles.get(run).map_or(0.0, |st| st.baseline_shift_pt * self.px_per_pt);
        if px.is_finite() { px } else { 0.0 }
    }

    /// The baseline shift of the caret at byte `offset`: that of the character before it, whose
    /// style text typed there takes (of the first character at the start).
    pub fn caret_shift(&self, offset: usize) -> f32 {
        self.run_shift(run_index_at(&self.run_starts, offset.saturating_sub(1)))
    }

    /// Shift of the next typed character when the caret has an explicit shift and optionally a new type size.
    /// Superscript and subscript come from the character the new text inherits from.
    pub fn typing_shift(&self, offset: usize, shift_pt: f32, size_pt: Option<f32>) -> f32 {
        let run = run_index_at(&self.run_starts, offset.saturating_sub(1));
        let script = self.styles.get(run).map_or(0.0, |st| {
            // Layout styles already have their superscript or subscript size reduction.
            style::script_shift(st.baseline, size_pt.unwrap_or(st.size_pt / style::SCRIPT_SIZE))
        });
        let px = (shift_pt + script) * self.px_per_pt;
        if px.is_finite() { px } else { 0.0 }
    }

    /// The baseline shift every character of `range` is drawn with, or 0.0 when they differ: where
    /// a mark on their line (a highlight, an underline) goes. An empty range takes the caret's.
    pub fn range_shift(&self, range: Range<usize>) -> f32 {
        if range.is_empty() {
            return self.caret_shift(range.start);
        }
        let starts = &self.run_starts;
        let (first, last) = (run_index_at(starts, range.start), run_index_at(starts, range.end - 1));
        let shift = self.run_shift(first);
        // An empty run starts where the next one does and styles no character.
        let same = (first + 1..=last).filter(|&r| starts.get(r) != starts.get(r + 1)).all(|r| self.run_shift(r) == shift);
        if same { shift } else { 0.0 }
    }
}

const LRM: &str = "\u{200E}";
const RLM: &str = "\u{200F}";
/// A line break inside a paragraph (Shift+Return), stored as U+0003 in PSD type.
pub(crate) const FORCED_LINE_BREAK: char = '\u{3}';

pub(crate) struct Layouter {
    lcx: LayoutContext<RunBrush>,
    optical: crate::optical::Cache,
}

#[derive(Clone)]
struct CompositionFace {
    japanese: bool,
    font: Option<FontData>,
}

struct EmphasisCluster {
    range: Range<usize>,
    advance: f32,
    em: f32,
}

impl Layouter {
    fn shape_sideways(&mut self, fonts: &mut FontDb, style: &CharStyle, text: &str) -> Layout<RunBrush> {
        let caps = small_caps_mode(style.caps, style.caps == Caps::SmallCaps && probe_smcp(fonts, style));
        let mut builder = self.lcx.ranged_builder(&mut fonts.fcx, text, 1.0, false);
        for property in style_props(style, 1.0, &[], 0, caps, true) {
            builder.push_default(property);
        }
        let mut layout = builder.build(text);
        layout.break_all_lines(None);
        layout
    }

    /// Resolve a glyph on the horizontal shaping path used by rotated vertical runs.
    pub(crate) fn sideways_glyph(&mut self, fonts: &mut FontDb, face: &FontData, style: &CharStyle, ch: char) -> Option<GlyphId> {
        let mut buffer = [0; 4];
        let layout = self.shape_sideways(fonts, style, ch.encode_utf8(&mut buffer));
        let line = layout.lines().next()?;
        let run = line.runs().next()?;
        if run.font() != face {
            return None;
        }
        let cluster = run.clusters().next()?;
        let mut glyphs = cluster.glyphs();
        let glyph = GlyphId::new(glyphs.next()?.id);
        (glyph != GlyphId::NOTDEF && glyphs.next().is_none()).then_some(glyph)
    }

    pub(crate) fn sideways_ligature_continuations(&mut self, fonts: &mut FontDb, style: &CharStyle, text: &str) -> Vec<usize> {
        let layout = self.shape_sideways(fonts, style, text);
        let mut offsets = Vec::new();
        for line in layout.lines() {
            for run in line.runs() {
                offsets.extend(run.clusters().filter(|cluster| cluster.is_ligature_continuation()).map(|cluster| cluster.text_range().start));
            }
        }
        offsets.sort_unstable();
        offsets
    }

    fn shape_emphasis(&mut self, fonts: &mut FontDb, style: &CharStyle, marks: &str, start: usize, clusters: &mut Vec<EmphasisCluster>) {
        let layout = self.shape_sideways(fonts, style, marks);
        let scale = glyph_scale(style.horizontal_scale);
        for line in layout.lines() {
            for run in line.runs() {
                for cluster in run.clusters() {
                    let span = cluster.text_range();
                    let range = start + span.start..start + span.end;
                    let advance = cluster.advance() * scale;
                    if cluster.is_ligature_continuation()
                        && let Some(prior) = clusters.last_mut()
                    {
                        prior.range.end = range.end;
                        prior.advance += advance;
                    } else {
                        clusters.push(EmphasisCluster { range, advance, em: run.font_size() * scale });
                    }
                }
            }
        }
    }

    pub fn new() -> Self {
        Self { lcx: LayoutContext::new(), optical: crate::optical::Cache::default() }
    }

    /// Lays out text runs into positioned glyphs, shaped lines, and decoration rectangles at target DPI.
    pub fn layout_lines(&mut self, fonts: &mut FontDb, t: &TextLayer, dpi: f32) -> TextLayout {
        let k = if dpi.is_finite() && dpi > 0.0 { dpi / 72.0 } else { 1.0 };
        let runs = t.char_runs();
        let paras = t.paragraph_runs();
        let vertical = t.orientation == Orientation::Vertical;
        let mut out = TextLayout { px_per_pt: k, vertical, ..Default::default() };
        out.styles = resolve_run_styles(fonts, &runs).into();
        let styles = out.styles.clone();
        let run_starts = running_starts(runs.iter().map(|r| r.len));
        let para_starts = running_starts(paras.iter().map(|r| r.len));
        let (box_rect, is_box) = match t.shape {
            TextShape::Box { x, y, width, height } => ((x, y, width, height), true),
            // Path text is laid out as one point-text line, then bent onto the path. Area text
            // places its own lines (`area` below).
            TextShape::Point | TextShape::Path { .. } | TextShape::Area { .. } => ((0.0, 0.0, 0.0, 0.0), false),
        };
        // Area type: the shape its lines wrap inside. A path that encloses nothing (only from a
        // hostile file; `type.fillPath` refuses one) lays out as point text.
        let area = match &t.shape {
            TextShape::Area { path } => crate::area::AreaShape::new(path, vertical),
            _ => None,
        };
        let small_caps = small_caps_modes(fonts, &styles);
        let style_at = |off| run_index_at(&run_starts, off);
        let text = &t.text;
        let comic_groups = crate::comic::Groups::with_emphasis_cells(text, vertical, &runs, |marks, start| {
            let mut clusters = Vec::new();
            let end = start + marks.len();
            let mut at = start;
            while at < end {
                let si = style_at(at);
                let stop = run_starts.get(si + 1).copied().unwrap_or(end).min(end);
                self.shape_emphasis(fonts, &styles[si], &text[at..stop], at, &mut clusters);
                at = stop;
            }
            let mut ends = Vec::new();
            let (mut width, mut em) = (0.0f32, 0.0f32);
            for cluster in clusters {
                // Plain marks can share the traditional half-em slots. A font ligature
                // keeps its measured advance and its entire source range.
                let advance = if text[cluster.range.clone()].chars().nth(1).is_none() { cluster.advance.min(cluster.em * 0.5) } else { cluster.advance };
                if width > 0.0 && width + advance > em.max(cluster.em) + 0.001 {
                    ends.push(cluster.range.start);
                    (width, em) = (0.0, 0.0);
                }
                width += advance;
                em = em.max(cluster.em);
            }
            ends.push(end);
            ends
        });
        let east_asian_text = !text.is_ascii();
        let composition: Vec<CompositionFace> = if !vertical && !east_asian_text {
            Vec::new()
        } else {
            let mut by_face = HashMap::new();
            styles
                .iter()
                .map(|st| {
                    let mut face = by_face
                        .entry((st.font_family.as_str(), st.weight, st.italic))
                        .or_insert_with(|| {
                            let data = fonts.selected_face(&st.font_family, st.weight, st.italic);
                            CompositionFace { japanese: mojikumi::uses_japanese_spacing(None, data.as_ref()), font: data }
                        })
                        .clone();
                    if st.language.is_some() {
                        face.japanese = mojikumi::uses_japanese_spacing(st.language.as_deref(), None);
                    }
                    face
                })
                .collect()
        };
        if east_asian_text {
            out.japanese_styles = composition.iter().map(|face| face.japanese).collect();
        }
        let env = Env {
            groups: &comic_groups,
            composition: &composition,
            compose_japanese: out.japanese_styles.iter().any(|&enabled| enabled),
            overflow_visible: t.overflow_visible,
            comic_frame: comic_frame(t),
            text: &t.text,
            runs: &runs,
            styles: &styles,
            run_starts: &run_starts,
            small_caps: &small_caps,
            k,
            vertical,
            is_box,
            // Box and area text wrap, align within their lines and hide what doesn't fit.
            wraps: is_box || area.is_some(),
            box_rect,
            path_range: crate::warp::path_range_length(&t.shape).map(|n| n.min(f32::MAX as f64) as f32),
            area,
        };
        let mut flow = Flow::default();
        for (pi, prange) in split_paragraphs(&t.text).into_iter().enumerate() {
            if flow.stop {
                break;
            }
            let ps = paras[run_index_at(&para_starts, prange.start)].style.clone();
            self.layout_paragraph(fonts, &mut out, &mut flow, Para::new(&env, fonts, pi, prange, ps));
        }
        out.run_starts = run_starts;
        out.comic_groups = comic_groups;
        out
    }

    /// Breaks one paragraph and stacks its lines below the previous paragraph's.
    fn layout_paragraph(&mut self, fonts: &mut FontDb, out: &mut TextLayout, flow: &mut Flow, mut para: Para<'_>) {
        let env = para.env;
        let (mut layout, area_slots, area_full) = para.break_paragraph(&mut self.lcx, &mut fonts.fcx, flow);
        layout.align(para.alignment(), para.align_options());
        if flow.prev_baseline.is_some() {
            flow.pending_space += para.ps.space_before_pt * env.k;
        }
        let nlines = layout.len();
        for (li, line) in layout.lines().enumerate() {
            // Area type: the slot the breaker gave this line.
            let slot = area_slots.get(li).copied();
            if env.area.is_some() && slot.is_none() {
                flow.stop = true;
                break;
            }
            let Some(frame) = para.frame_line(&line, li, nlines, slot, flow) else {
                flow.stop = true;
                break;
            };
            para.place_line(&mut self.optical, fonts, out, &line, &frame);
        }
        if area_full {
            // The shape is full: later paragraphs are hidden too.
            flow.stop = true;
        }
        flow.pending_space += para.ps.space_after_pt * env.k;
    }
}

// A PSD template is export metadata, not a different set of layout metrics.
// Warped artwork keeps the frame used to calculate the deformation.
fn comic_frame(layer: &TextLayer) -> bool {
    layer.overflow_visible && layer.warp.is_none() && matches!(layer.shape, TextShape::Box { .. })
}

/// What a layout run shares between its paragraphs.
struct Env<'a> {
    groups: &'a crate::comic::Groups,
    composition: &'a [CompositionFace],
    compose_japanese: bool,
    overflow_visible: bool,
    comic_frame: bool,
    text: &'a str,
    runs: &'a [photocraft_doc::text::TextRun],
    styles: &'a [CharStyle],
    /// Start offset of each run.
    run_starts: &'a [usize],
    small_caps: &'a [SmallCapsMode],
    k: f32,
    vertical: bool,
    is_box: bool,
    /// Box and area text wrap, align within their lines and hide what doesn't fit.
    wraps: bool,
    box_rect: (f32, f32, f32, f32),
    /// Available explicit path span in text-space pixels, capped by the curve's capacity.
    /// `None` keeps legacy alignment around the start anchor (an alignment span of zero).
    path_range: Option<f32>,
    area: Option<crate::area::AreaShape>,
}

impl Env<'_> {
    /// Index of the run (and style) containing byte offset `off`.
    fn style_at(&self, off: usize) -> usize {
        run_index_at(self.run_starts, off)
    }
}

/// Where the previous paragraph left off.
#[derive(Default)]
struct Flow {
    prev_auto_column: Option<f32>,
    prev_baseline: Option<f32>,
    pending_space: f32,
    stop: bool,
}

/// Where one line of area type goes: its baseline, the left edge of its span, and the width
/// it may fill (the span less the paragraph's indents), plus the row and span it came from.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Slot {
    baseline: f32,
    x: f32,
    width: f32,
    row: usize,
    span: usize,
}

#[cfg(test)]
mod tests {
    use super::{SmallCapsMode, feature_list, small_caps_mode, variation_list};
    use photocraft_doc::TextLayer;
    use photocraft_doc::text::{Caps, CharStyle, FontVariation, TextRun};

    /// Reference: the lookup the layout used before it became a binary search.
    fn run_index_reference(starts: &[usize], off: usize) -> usize {
        starts.iter().rposition(|&s| s <= off).unwrap_or(0)
    }

    #[test]
    fn run_lookup_matches_the_linear_reference() {
        // Deterministic pseudo-random run layouts with empty runs, equal adjacent styles and
        // offsets past the end.
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move |m: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % m) as usize
        };
        for _ in 0..300 {
            let n = next(12);
            let mut acc = 0;
            let starts: Vec<usize> = (0..n)
                .map(|_| {
                    let s = acc;
                    acc += next(4); // 0 = empty run
                    s
                })
                .collect();
            for off in 0..acc + 4 {
                assert_eq!(super::run_index_at(&starts, off), run_index_reference(&starts, off), "{starts:?} @ {off}");
            }
        }
        assert_eq!(super::run_index_at(&[], 5), 0);
    }

    /// Many runs and paragraphs: the font is probed once per small-caps style per layout, not
    /// once per style per paragraph, and styles that don't use small caps are never probed.
    #[test]
    fn small_caps_probe_runs_once_per_small_caps_style() {
        let plain = CharStyle { font_family: "Inter".into(), ..Default::default() };
        let small = CharStyle { caps: Caps::SmallCaps, ..plain.clone() };
        let text: String = "a\n".repeat(300);
        let runs = |small_every: usize| -> Vec<TextRun> {
            (0..text.len()).map(|i| TextRun { len: 1, style: if small_every > 0 && i % small_every == 0 { small.clone() } else { plain.clone() } }).collect()
        };
        let mut engine = crate::TextEngine::new();
        let mut probes = |small_every: usize| {
            super::SMCP_PROBES.with(|c| c.set(0));
            let layer = TextLayer { text: text.clone(), runs: runs(small_every), ..Default::default() };
            let _ = engine.layout(&layer, 72.0);
            super::SMCP_PROBES.with(|c| c.get())
        };
        assert_eq!(probes(0), 0);
        let styles = text.len().div_ceil(2); // every other index is a small-caps run
        assert_eq!(probes(2), styles);
    }

    /// A variable font's optical size follows the type size unless the style sets `opsz` (#2985).
    #[test]
    fn optical_size_follows_the_type_size_unless_set() {
        let style = CharStyle { size_pt: 36.0, variations: vec![FontVariation { axis: "wght".into(), value: 650.0 }], ..Default::default() };
        assert_eq!(variation_list(&style), ["\"wght\" 650", "\"opsz\" 36"]);
        let set = CharStyle { size_pt: 36.0, variations: vec![FontVariation { axis: "opsz".into(), value: 12.0 }], ..Default::default() };
        assert_eq!(variation_list(&set), ["\"opsz\" 12"]);
    }

    #[test]
    fn uses_real_small_caps_only_when_the_selected_face_supports_smcp() {
        let style = CharStyle { caps: Caps::SmallCaps, ..Default::default() };
        let real = small_caps_mode(style.caps, true);
        let synthetic = small_caps_mode(style.caps, false);

        assert_eq!(real, SmallCapsMode::OpenType);
        assert!(feature_list(&style, real, None).iter().any(|feature| feature == "\"smcp\" 1"));
        assert_eq!(synthetic, SmallCapsMode::Synthetic);
        assert!(!feature_list(&style, synthetic, None).iter().any(|feature| feature == "\"smcp\" 1"));
    }
}
