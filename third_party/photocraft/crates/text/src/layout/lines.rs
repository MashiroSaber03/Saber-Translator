//! Placing one broken line of a paragraph: kerning and tab stops, glyph and cluster positions,
//! decorations, and the line's vertical-type and justification adjustments.

use parley::{PositionedLayoutItem, Run};
use photocraft_doc::text::{CharStyle, Kerning, TextAlign};
use skrifa::instance::NormalizedCoord;

use super::shaping::Para;
use super::style::{first_ascent, synthetic_bold};
use super::vertical::{VerticalForm, VerticalMetrics, sideways_baseline};
use super::{
    ClusterInfo, DecorationRect, Flow, GlyphFace, GlyphOrient, LineInfo, PlacedGlyph, RunBrush, Slot, TextLayout, cross_scale, glyph_scale, shaping_scale,
};
use crate::fonts::{DEFAULT_FAMILY, FontDb};

type Line<'a> = parley::Line<'a, RunBrush>;
/// Use a visible .notdef when the selected face's missing glyph has no outline.
fn visible_missing_face(fonts: &mut FontDb, original: &GlyphFace) -> Option<GlyphFace> {
    use skrifa::{
        FontRef, GlyphId, MetadataProvider,
        instance::{LocationRef, Size},
    };
    let has_ink = FontRef::from_index(original.font.data.as_ref(), original.font.index)
        .ok()
        .and_then(|font| font.glyph_metrics(Size::unscaled(), LocationRef::default()).bounds(GlyphId::new(0)))
        .is_some_and(|bounds| bounds.x_min < bounds.x_max && bounds.y_min < bounds.y_max);
    if has_ink {
        return None;
    }
    let font = fonts.selected_face(DEFAULT_FAMILY, 400, false)?;
    Some(GlyphFace { font, coords: Vec::new(), ..original.clone() })
}

/// A cluster of a line in visual order, for kerning.
struct KernSlot {
    /// Index of the run in the paragraph layout.
    run: usize,
    /// Byte offset in the paragraph text.
    start: usize,
    clusters: Option<std::ops::Range<usize>>,
    /// Paragraph-text byte range represented by this visual cluster.
    text_range: std::ops::Range<usize>,
    first: Option<u32>,
    last: Option<u32>,
    font: parley::FontData,
    coords: Vec<i16>,
    size: f32,
    rtl: bool,
    blank: bool,
    /// Advance along the line (px, horizontal scale included).
    advance: f32,
    /// A tab, shaped as a space; it advances to the next tab stop.
    tab: bool,
    /// Vertical type, upright glyph (its outline doesn't run along the column).
    upright: bool,
}

/// Where a line sits in its paragraph and on the page.
pub(super) struct LineFrame {
    pub(super) index: usize,
    pub(super) last: bool,
    /// The slot the area breaker gave this line.
    pub(super) slot: Option<Slot>,
    pub(super) baseline: f32,
    pub(super) ascent: f32,
    pub(super) descent: f32,
    nominal_size: f32,
    nominal_leading: f32,
    step: f32,
}

/// The clusters of one run, for applying kerning as glyphs are emitted.
struct KernCursor {
    run: usize,
    /// Slot of the cluster each glyph of the run belongs to.
    glyph_slot: Vec<usize>,
    /// Layer-text byte range represented by each glyph, parallel to `glyph_slot`.
    glyph_range: Vec<std::ops::Range<usize>>,
    /// Glyphs emitted so far.
    emitted: usize,
    /// First slot whose kerning isn't applied yet.
    applied: usize,
}

impl KernCursor {
    /// Kerning of the clusters before the next glyph's cluster.
    fn before_glyph(&mut self, kern_px: &[f32], extra: &mut f32) {
        if let Some(&slot) = self.glyph_slot.get(self.emitted) {
            while self.applied < slot {
                *extra += kern_px.get(self.applied).copied().unwrap_or(0.0);
                self.applied += 1;
            }
        }
        self.emitted += 1;
    }

    /// After the run's last glyph: its remaining clusters' kerning follows it.
    fn after_run(&mut self, slots: &[KernSlot], kern_px: &[f32], extra: &mut f32) {
        if self.emitted < self.glyph_slot.len() {
            return;
        }
        let end = slots.iter().rposition(|s| s.run == self.run).map_or(self.applied, |p| p + 1);
        while self.applied < end {
            *extra += kern_px.get(self.applied).copied().unwrap_or(0.0);
            self.applied += 1;
        }
    }
}

/// The clusters of `line` in visual order, per run.
fn collect_kern_slots(line: &Line<'_>, para: &Para<'_>) -> Vec<KernSlot> {
    let env = para.env;
    let mut slots: Vec<KernSlot> = Vec::new();
    let mut line_runs: Vec<usize> = Vec::new();
    for item in line.items() {
        let PositionedLayoutItem::GlyphRun(gr) = item else {
            continue;
        };
        let run = gr.run();
        if line_runs.contains(&run.index()) {
            continue;
        }
        line_runs.push(run.index());
        let st = &env.styles[gr.style().brush.0 as usize];
        for c in run.visual_clusters() {
            let mut gl = c.glyphs();
            let first = gl.next().map(|g| g.id);
            let last = gl.last().map(|g| g.id).or(first);
            slots.push(KernSlot {
                run: run.index(),
                start: c.text_range().start,
                text_range: c.text_range(),
                first,
                last,
                font: run.font().clone(),
                coords: run.normalized_coords().to_vec(),
                size: run.font_size() / shaping_scale(st, env.vertical),
                clusters: None,
                rtl: c.is_rtl(),
                blank: first.is_none() || c.is_space_or_nbsp() || c.text_range().end <= para.prefix.len(),
                upright: env.vertical
                    && (c.first_style().brush.1 == VerticalForm::Upright || crate::comic::range_at(&para.cells, c.text_range().start).is_some()),
                advance: c.advance(),
                tab: para.tabs.binary_search(&c.text_range().start).is_ok(),
            });
        }
    }
    slots
}

/// Both characters of a pair kern optically: a mode change splits shaping runs, which ends
/// automatic kerning, as with Metrics.
fn optical_pair(st: &CharStyle, next: &CharStyle, a: &KernSlot, b: &KernSlot) -> bool {
    st.kerning == Kerning::Optical
        && next.kerning == Kerning::Optical
        && st.kern == 0.0
        && next.kern == 0.0
        && !a.rtl
        && !b.rtl
        && !a.blank
        && !b.blank
        && !a.upright
        && !b.upright
        && a.font.data.id() == b.font.data.id()
        && a.font.index == b.font.index
        && a.coords == b.coords
        && (a.size - b.size).abs() < 1e-3
}

/// Optical kerning between two adjacent clusters (font units, with the size adjustment), if the
/// font has the pair.
fn optical_kern(optical: &mut crate::optical::Cache, st: &CharStyle, a: &KernSlot, b: &KernSlot) -> Option<f32> {
    let (l, r) = (a.last?, b.first?);
    let coords: Vec<NormalizedCoord> = a.coords.iter().map(|&c| NormalizedCoord::from_bits(c)).collect();
    let k = optical.pair(a.font.data.id(), a.font.data.as_ref(), a.font.index, &coords, l, r)?;
    Some(k + crate::optical::size_adjust(st.size_pt))
}

/// One kerning cursor per run on `line`.
fn kern_cursors(line: &Line<'_>, slots: &[KernSlot]) -> Vec<KernCursor> {
    let mut cursors: Vec<KernCursor> = Vec::new();
    for item in line.items() {
        let PositionedLayoutItem::GlyphRun(gr) = item else {
            continue;
        };
        let run = gr.run();
        if cursors.iter().any(|c| c.run == run.index()) {
            continue;
        }
        let base = slots.iter().position(|s| s.run == run.index()).unwrap_or(0);
        let (glyph_slot, glyph_range) = glyph_mapping(run, base, slots);
        cursors.push(KernCursor { run: run.index(), glyph_slot, glyph_range, emitted: 0, applied: base });
    }
    cursors
}

/// For each glyph of `run`, the slot of its cluster (the run's clusters start at slot `base`).
fn glyph_mapping(run: &Run<'_, RunBrush>, base: usize, slots: &[KernSlot]) -> (Vec<usize>, Vec<std::ops::Range<usize>>) {
    let mut g2s = Vec::new();
    let mut ranges = Vec::new();
    for (ci, c) in run.visual_clusters().enumerate() {
        let range = slots.get(base + ci).map(|s| s.text_range.clone()).unwrap_or_else(|| c.text_range());
        for _ in c.glyphs() {
            g2s.push(base + ci);
            ranges.push(range.clone());
        }
    }
    (g2s, ranges)
}
impl Para<'_> {
    /// Kerning after each cluster (px): manual kerning plus optical pair kerning. Applied after
    /// shaping (like horizontal scale) in line space, so it moves the following glyphs, carets and
    /// the line extent; in vertical type that is along the column. Optical kerning measures
    /// horizontal outlines, so it applies to rotated (Latin) glyphs only there.
    fn kerning(&self, optical: &mut crate::optical::Cache, slots: &[KernSlot], index: usize, end: usize) -> Vec<f32> {
        let env = self.env;
        let mut kern_px: Vec<f32> = vec![0.0; slots.len()];
        for j in 0..slots.len().saturating_sub(1) {
            let (a, b) = (&slots[j], &slots[j + 1]);
            if a.start < self.prefix.len() {
                continue;
            }
            let st = &env.styles[env.style_at(self.map_offset(a.start))];
            let next = &env.styles[env.style_at(self.map_offset(b.start))];
            let mut units = if st.kern.is_finite() { st.kern } else { 0.0 };
            if optical_pair(st, next, a, b) {
                units += optical_kern(optical, st, a, b).unwrap_or(0.0);
            }
            kern_px[j] = units / 1000.0 * a.size;
        }
        // A soft line break separates the neighbours, so their contextual space
        // does not contribute to the visible line extent or the end caret.
        let edges = &self.edges;
        let trim = self.compression.get(index).copied().unwrap_or_default();
        if trim.fraction > 0.0 {
            for (slot, adjustment) in slots.iter().zip(&mut kern_px) {
                if let Ok(i) = edges.binary_search_by_key(&slot.start, |edge| edge.range.start) {
                    let edge = &edges[i];
                    if edge.range.end < end {
                        *adjustment -= edge.reduction * trim.fraction;
                    }
                }
            }
        }
        if let Ok(i) = edges.binary_search_by_key(&end, |edge| edge.range.end)
            && let Some(edge) = edges.get(i)
            && let Some(j) = slots.iter().position(|slot| slot.start == edge.range.start)
        {
            kern_px[j] -= edge.gap + trim.edge;
        }
        kern_px
    }

    /// Tabs: the "kerning" after a tab takes the pen to the next stop, measured from the anchor or
    /// the box edge as if the line were left-aligned (alignment then moves the whole line).
    /// Returns the tab width in trailing whitespace, which is outside the line extent.
    fn apply_tab_stops(&self, slots: &[KernSlot], kern_px: &mut [f32], line_index: usize) -> f32 {
        let mut pos = self.indent_start + if line_index == 0 { self.first_indent } else { 0.0 };
        let mut trailing_tabs = 0.0f32;
        // Whether every slot after `j` is blank, from one reverse scan rather than one per slot.
        let last_inked = slots.iter().rposition(|n| !n.blank);
        for (j, s) in slots.iter().enumerate() {
            let rest_blank = last_inked.is_none_or(|k| k <= j);
            if s.tab {
                kern_px[j] = super::next_tab_stop(pos, self.tab_px) - pos - s.advance;
                if rest_blank {
                    trailing_tabs += kern_px[j];
                }
            }
            pos += s.advance + kern_px.get(j).copied().unwrap_or(0.0);
        }
        trailing_tabs
    }

    /// Where the line starts along its extent: box and area lines at their box or span edge,
    /// point and legacy unbounded path lines around the anchor. Explicit path ranges
    /// align center/right lines within their available span instead of around that anchor.
    fn line_start(&self, f: &LineFrame, offset: f32, adv: f32, line_kern: f32) -> f32 {
        if !self.env.wraps {
            let span = self.env.path_range.unwrap_or(0.0);
            let target = match self.ps.align {
                TextAlign::Center | TextAlign::JustifyCenter => (span - adv - line_kern) / 2.0,
                TextAlign::Right | TextAlign::JustifyRight => span - adv - line_kern,
                _ => self.indent_start,
            };
            return target - offset;
        }
        // Parley aligned box lines without the kerning.
        let kern_align = match self.ps.align {
            TextAlign::Center => line_kern / 2.0,
            TextAlign::Right => line_kern,
            _ => 0.0,
        };
        let origin = f.slot.map_or(self.line_origin, |s| s.x);
        let base = origin + self.indent_start - kern_align;
        // The line's own width takes the justify-last-line slack.
        let slack = self.line_avail(f).unwrap_or(0.0) - adv - line_kern;
        base + if f.last {
            match self.ps.align {
                TextAlign::JustifyCenter => slack * 0.5 - offset,
                TextAlign::JustifyRight => slack - offset,
                _ => 0.0,
            }
        } else {
            0.0
        }
    }

    /// The width the line may fill: its area slot's, else the box's.
    fn line_avail(&self, f: &LineFrame) -> Option<f32> {
        f.slot.map(|s| s.width).or(self.avail)
    }

    /// Where line `index` of `nlines` goes, advancing `flow` past it; `None` if a box clips it.
    pub(super) fn frame_line(&self, line: &Line<'_>, index: usize, nlines: usize, slot: Option<Slot>, flow: &mut Flow) -> Option<LineFrame> {
        let env = self.env;
        let (vertical, k, ps) = (env.vertical, env.k, &self.ps);
        let first_px = self.first_style().size_pt * k;
        // Automatic spacing follows the drawn cross-axis size.
        let mut leading = 0.0f32;
        let mut emphasis_leading = 0.0f32;
        let mut col_half = 0.0f32;
        let (mut nominal_size, mut nominal_leading) = (0.0f32, 0.0f32);
        let (mut line_ascent, mut line_descent) = (0.0f32, 0.0f32);
        let mut auto_column = vertical;
        for item in line.items() {
            if let PositionedLayoutItem::GlyphRun(gr) = item {
                let st = &env.styles[gr.style().brush.0 as usize];
                let run = gr.run();
                let font_scale = shaping_scale(st, vertical);
                let px = run.font_size() / font_scale;
                let cell = px * cross_scale(st, vertical);
                let nominal = st.size_pt * k;
                nominal_size = nominal_size.max(nominal);
                nominal_leading = nominal_leading.max(st.leading_pt.map_or(ps.auto_leading * nominal, |l| l * k));
                col_half = col_half.max(cell * 0.5);
                let cross = glyph_scale(st.vertical_scale) / font_scale;
                line_ascent = line_ascent.max(run.metrics().ascent * cross);
                line_descent = line_descent.max(run.metrics().descent * cross);
                leading = leading.max(st.leading_pt.map_or(ps.auto_leading * cell, |l| l * k));
                auto_column &= st.leading_pt.is_none();
                if st.emphasis {
                    let space = if vertical { cell * 1.3 } else { st.size_pt * k * 0.25 };
                    emphasis_leading = emphasis_leading.max(space);
                }
            }
        }
        if leading == 0.0 {
            let st = self.first_style();
            leading = st.leading_pt.map_or(ps.auto_leading * st.size_pt * k, |l| l * k);
            auto_column &= st.leading_pt.is_none();
        }
        if nominal_size == 0.0 {
            let st = self.first_style();
            nominal_size = st.size_pt * k;
            nominal_leading = st.leading_pt.map_or(ps.auto_leading * nominal_size, |l| l * k);
        }
        // Preserve the requested spacing whenever it already has room for the dots.
        if !vertical && emphasis_leading > 0.0 {
            emphasis_leading += line_ascent + line_descent;
        }
        leading = leading.max(emphasis_leading);
        let col_half = if col_half > 0.0 { col_half } else { first_px * 0.5 };
        let (ascent, descent) = if vertical {
            (col_half, col_half)
        } else if line_ascent > 0.0 || line_descent > 0.0 {
            (line_ascent, line_descent)
        } else {
            (first_px * 0.8, first_px * 0.2)
        };
        let step = if auto_column { flow.prev_auto_column.map_or(leading, |previous| (previous + leading) * 0.5) } else { leading };
        let (box_x, box_y, box_w, box_h) = env.box_rect;
        let baseline = match (slot, flow.prev_baseline) {
            (Some(s), _) => s.baseline,
            (None, None) if env.is_box && vertical => -(box_x + box_w) + first_ascent(line, 'H', env.styles, k).map(|h| h * 0.5).unwrap_or(col_half),
            (None, None) if env.is_box => box_y + first_ascent(line, 'd', env.styles, k).unwrap_or(ascent),
            (None, None) => 0.0,
            (None, Some(b)) => b + step + flow.pending_space,
        };
        flow.pending_space = 0.0;
        // 91.3 pt box, the last baseline at 88). Requiring the descent to fit dropped
        // that line.
        // Photoshop keeps a horizontal line whose baseline is inside the box and lets its
        // descenders hang below the bottom edge (#1317: three 35 pt lines in a 91.3 pt box, the
        // last baseline at 88). Requiring the descent to fit dropped that line.
        let overflow = if env.vertical { baseline + descent > -box_x + 0.5 } else { baseline > box_y + box_h + 0.5 };
        if env.is_box && !env.overflow_visible && overflow {
            return None;
        }
        flow.prev_baseline = Some(baseline);
        flow.prev_auto_column = auto_column.then_some(leading);
        Some(LineFrame { index, last: index + 1 == nlines, slot, baseline, ascent, descent, nominal_size, nominal_leading, step })
    }

    fn place_clusters(&self, out: &mut TextLayout, run: &Run<'_, RunBrush>, slots: &mut [KernSlot], kern_px: &[f32], mut cx: f32) {
        let line_index = out.lines.len();
        let clusters = &mut out.clusters;
        let base = slots.iter().position(|s| s.run == run.index()).unwrap_or(0);
        let mut head = base;
        for (ci, c) in run.visual_clusters().enumerate() {
            let a = c.advance() + kern_px.get(base + ci).copied().unwrap_or(0.0);
            let r = c.text_range();
            if r.end > self.prefix.len() || self.prefix.is_empty() {
                let source = self.map_offset(r.start)..self.map_end(r.end);
                let index = if let Some(previous) = clusters.last_mut().filter(|last| last.line == line_index && last.range == source) {
                    // The two glyphs of an encoded compound are one source character.
                    previous.advance += a;
                    clusters.len() - 1
                } else {
                    let index = clusters.len();
                    let original = self.env.text.get(source.clone()).unwrap_or_default();
                    let count = if self.ptext.get(r).is_some_and(|s| s.chars().nth(1).is_none()) { original.chars().count().max(1) } else { 1 };
                    let advance = a / count as f32;
                    let mut chars = original.char_indices();
                    for i in 0..count {
                        let range = if count == 1 {
                            source.clone()
                        } else {
                            let Some((at, ch)) = chars.next() else { break };
                            source.start + at..source.start + at + ch.len_utf8()
                        };
                        clusters.push(ClusterInfo { range, x: cx + i as f32 * advance, advance, line: line_index, rtl: c.is_rtl(), combined: None });
                    }
                    index
                };
                if let Some(slot) = slots.get_mut(base + ci) {
                    slot.clusters = Some(index..clusters.len());
                }
                if c.is_ligature_continuation() {
                    if let Some(slot) = slots.get_mut(head)
                        && crate::comic::range_at(&self.cells, slot.start).is_some()
                        && let Some(indices) = &mut slot.clusters
                    {
                        indices.end = clusters.len();
                    }
                } else {
                    head = base + ci;
                }
            }
            cx += a;
        }
    }

    /// Justify whole cells, keeping their glyphs and caret positions together.
    fn justify_line(&self, clusters: &mut [ClusterInfo], glyphs: &mut [PlacedGlyph], inline_positions: Vec<f32>, slack: f32) -> f32 {
        if clusters.len() < 2 || slack <= 0.0 {
            return 0.0;
        }
        let mut previous = None;
        let mut gaps = 0;
        let starts: Vec<_> = clusters
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let group = crate::comic::range_at(&self.unbroken, self.offsets.display(c.range.start.saturating_sub(self.start)));
                if i > 0 && (group.is_none() || group != previous) {
                    gaps += 1;
                }
                previous = group;
                (c.x, gaps)
            })
            .collect();
        let step = if gaps > 0 { slack / gaps as f32 } else { 0.0 };
        for (c, &(_, gap)) in clusters.iter_mut().zip(&starts) {
            c.x += step * gap as f32;
        }
        for (g, inline) in glyphs.iter_mut().zip(inline_positions) {
            let gap = starts.iter().rfind(|&&(x, _)| x <= inline + 1e-3).map_or(0, |&(_, gap)| gap);
            if self.env.vertical {
                g.y += step * gap as f32;
                g.line_center = g.line_center.map(|c| c + step * gap as f32);
            } else {
                g.x += step * gap as f32;
            }
        }
        step * gaps as f32
    }

    fn place_emphasis(&self, out: &mut TextLayout, c0: usize, f: &LineFrame) {
        let env = self.env;
        let (text, vertical, k, baseline) = (env.text, env.vertical, env.k, f.baseline);
        for cluster in &out.clusters[c0..] {
            let si = env.style_at(cluster.range.start);
            let st = &out.styles[si];
            if !st.emphasis {
                continue;
            }
            let count = text.get(cluster.range.clone()).map_or(0, |s| s.chars().filter(|c| c.is_alphanumeric()).count());
            if count == 0 {
                continue;
            }
            let size = st.size_pt * k;
            let radius = size * 0.075;
            let gap = size * 0.1;
            let shift = st.baseline_shift_pt * k;
            // A ligature may contain several letters but still needs one dot per letter.
            for i in 0..count {
                let middle = cluster.x + cluster.advance * (i as f32 + 0.5) / count as f32;
                let (x, y) = if vertical {
                    (-baseline + size * st.horizontal_scale.max(0.01) * 0.5 + gap + radius + shift, middle)
                } else {
                    (middle, baseline - f.ascent - gap - radius - shift)
                };
                out.decorations.push(DecorationRect { x0: x - radius, y0: y - radius, x1: x + radius, y1: y + radius, style: si as u32, round: true });
            }
        }
    }

    /// Appends one line's clusters, glyphs, decorations and `LineInfo` to `out`.
    pub(super) fn place_line(&self, optical: &mut crate::optical::Cache, fonts: &mut FontDb, out: &mut TextLayout, line: &Line<'_>, f: &LineFrame) {
        let env = self.env;
        let m = *line.metrics();
        let adv = m.advance - m.trailing_whitespace;
        let mut slots = collect_kern_slots(line, self);
        let lr = line.text_range();
        let mut kern_px = self.kerning(optical, &slots, f.index, lr.end);
        let trailing_tabs = self.apply_tab_stops(&slots, &mut kern_px, f.index);
        let line_kern: f32 = kern_px.iter().sum::<f32>() - trailing_tabs;
        let dx = self.line_start(f, m.offset, adv, line_kern);
        let mut cursors = kern_cursors(line, &slots);
        let (vertical, k, text) = (env.vertical, env.k, env.text);
        let (baseline, avail) = (f.baseline, self.line_avail(f));
        let (cells, linear) = (&self.cells, &self.linear);
        let (advances, ptext) = (&self.advances, &self.ptext);
        let justify_all = env.wraps && f.last && self.ps.align == TextAlign::JustifyAll;
        let g0 = out.glyphs.len();
        let c0 = out.clusters.len();
        let mut cell_members = Vec::new();
        let mut inline_positions = Vec::new();
        let mut extra = 0.0f32;
        let mut seen_runs: Vec<usize> = Vec::new();
        for item in line.items() {
            let PositionedLayoutItem::GlyphRun(gr) = item else {
                continue;
            };
            let run = gr.run();
            let run_x0 = dx + gr.offset() + extra;
            if !seen_runs.contains(&run.index()) {
                seen_runs.push(run.index());
                self.place_clusters(out, run, &mut slots, &kern_px, run_x0);
            }
            let si = gr.style().brush.0;
            let st = &out.styles[si as usize];
            let font_scale = shaping_scale(st, vertical);
            let metric_scale = cross_scale(st, vertical) / font_scale;
            let synth = run.synthesis();
            let face = out.faces.len() as u32;
            out.faces.push(GlyphFace {
                font: run.font().clone(),
                coords: run.normalized_coords().to_vec(),
                size_px: run.font_size() / font_scale,
                embolden: synthetic_bold(synth.embolden(), st.weight, run.font_attrs().weight.value()),
                skew_deg: synth.skew().unwrap_or(0.0),
            });
            let rm = run.metrics();
            let form = gr.style().brush.1;
            let vm =
                (vertical && form != VerticalForm::Sideways).then(|| VerticalMetrics::new(run.font(), run.normalized_coords(), run.font_size(), st)).flatten();
            let sideways = if vertical && vm.is_none() { sideways_baseline(run.font(), run.font_size(), (rm.ascent - rm.descent) * 0.5) } else { 0.0 };
            let mut pen = gr.offset();
            let mut cursor = cursors.iter_mut().find(|c| c.run == run.index());
            let mut missing_face = None;
            for g in gr.glyphs() {
                let slot_index = cursor.as_deref().and_then(|c| c.glyph_slot.get(c.emitted)).copied();
                let slot = slot_index.and_then(|i| slots.get(i));
                let range = cursor.as_ref().and_then(|c| c.glyph_range.get(c.emitted)).cloned().unwrap_or_default();
                if let Some(c) = cursor.as_deref_mut() {
                    c.before_glyph(&kern_px, &mut extra);
                }
                let inline = dx + pen + extra;
                let glyph = vm.as_ref().map_or(g.id, |metrics| {
                    let source = slot.and_then(|s| ptext.get(s.start..)).and_then(|s| s.chars().next());
                    metrics.glyph(g.id, source)
                });
                let (x, y, orient) = if !vertical {
                    (inline + g.x, baseline + g.y * metric_scale, GlyphOrient::Horizontal)
                } else if let Some(metrics) = vm.as_ref() {
                    let (across, down) = metrics.origin(glyph);
                    (-baseline + (across + g.x) * metric_scale, inline + down + g.y, GlyphOrient::Upright)
                } else {
                    (-baseline - (sideways + g.y) * metric_scale, inline + g.x, GlyphOrient::Rotated)
                };
                if justify_all {
                    inline_positions.push(inline + g.x);
                }
                let face = if g.id == 0
                    && fonts.missing_glyph_protection()
                    && slot.is_some_and(|s| {
                        use icu_properties::{CodePointSetData, props::DefaultIgnorableCodePoint};
                        !s.blank
                            && ptext[s.start..]
                                .chars()
                                .next()
                                .is_some_and(|c| !c.is_control() && !CodePointSetData::new::<DefaultIgnorableCodePoint>().contains(c))
                    }) {
                    *missing_face.get_or_insert_with(|| {
                        let Some(replacement) = visible_missing_face(fonts, &out.faces[face as usize]) else { return face };
                        let index = out.faces.len() as u32;
                        out.faces.push(replacement);
                        index
                    })
                } else {
                    face
                };
                let mut placed =
                    PlacedGlyph { face, id: glyph, x, y, style: si, orient, line_center: vertical.then_some(inline + g.advance * 0.5), scale_x: 1.0 };
                if let Some(slot) = slot {
                    if let Some(group) = crate::comic::range_at(cells, slot.start)
                        && let Some(clusters) = &slot.clusters
                    {
                        // Letter spacing on the last glyph in each cluster was set to
                        // measure the vertical cell. Recover the natural horizontal advance.
                        let last = cursor.as_deref().is_some_and(|c| c.glyph_slot.get(c.emitted).copied() != slot_index);
                        let (advance, spacing) = if last {
                            let tracking = st.tracking / 1000.0 * run.font_size();
                            let i = advances.partition_point(|(range, _)| range.end <= slot.start);
                            let measured = advances.get(i).filter(|(range, _)| range.contains(&slot.start)).map_or(tracking, |(_, spacing)| *spacing);
                            (g.advance - measured, tracking + st.kern / 1000.0 * run.font_size())
                        } else {
                            (g.advance, 0.0)
                        };
                        cell_members.push(crate::comic::Member {
                            group,
                            glyph: out.glyphs.len(),
                            clusters: clusters.clone(),
                            offset: g.x * metric_scale,
                            advance: advance * metric_scale,
                            spacing: if spacing.is_finite() { spacing * metric_scale } else { 0.0 },
                        });
                    } else if vertical {
                        let axis = orient == GlyphOrient::Rotated && crate::comic::range_at(linear, slot.start).is_some();
                        let source = self.map_offset(slot.start);
                        let mark = env.comic_frame && env.groups.at(source).is_some_and(|g| g.kind == crate::comic::GroupKind::Centered);
                        if (axis || mark)
                            && let Some([left, _, right, _]) = crate::render::local_glyph_bounds(out, &placed, orient)
                        {
                            placed.x = -baseline - (left + right) * 0.5;
                            if mark && placed.x != x {
                                out.comic_cells.insert(source, crate::comic::CellAdjustment { scale: 1.0, shift: placed.x - x });
                            }
                        }
                    }
                }
                out.glyph_ranges.push(self.map_offset(range.start)..self.map_end(range.end));
                out.glyphs.push(placed);
                pen += g.advance;
            }
            if let Some(c) = cursor {
                c.after_run(&slots, &kern_px, &mut extra);
            }
            let run_x1 = dx + gr.offset() + gr.advance() + extra;
            let shift = st.baseline_shift_pt * k;
            if vertical {
                // Underline to the right of the column, strikethrough through its centre
                // (stored directly in text space).
                let half = run.font_size() * metric_scale * 0.5;
                let mut push = |v0: f32, v1: f32| out.decorations.push(DecorationRect { x0: -v1, y0: run_x0, x1: -v0, y1: run_x1, style: si, round: false });
                if gr.style().underline.is_some() {
                    let v1 = baseline - half;
                    push(v1 - (rm.underline_size * metric_scale).max(1.0), v1);
                }
                if gr.style().strikethrough.is_some() {
                    let sz = (rm.strikethrough_size * metric_scale).max(1.0);
                    push(baseline - sz * 0.5, baseline + sz * 0.5);
                }
            } else if gr.style().underline.is_some() {
                let y0 = baseline - rm.underline_offset * metric_scale - shift;
                out.decorations.push(DecorationRect {
                    x0: run_x0,
                    y0,
                    x1: run_x1,
                    y1: y0 + (rm.underline_size * metric_scale).max(1.0),
                    style: si,
                    round: false,
                });
            }
            if !vertical && gr.style().strikethrough.is_some() {
                let y0 = baseline - rm.strikethrough_offset * metric_scale - shift;
                out.decorations.push(DecorationRect {
                    x0: run_x0,
                    y0,
                    x1: run_x1,
                    y1: y0 + (rm.strikethrough_size * metric_scale).max(1.0),
                    style: si,
                    round: false,
                });
            }
        }
        if justify_all {
            let slack = avail.unwrap_or(0.0) - (adv + extra);
            extra += self.justify_line(&mut out.clusters[c0..], &mut out.glyphs[g0..], inline_positions, slack);
        }
        crate::comic::place_cells(out, text, &cell_members, baseline, env.comic_frame);
        self.place_emphasis(out, c0, f);
        let x0 = dx + m.offset;
        out.lines.push(LineInfo {
            range: self.map_offset(lr.start)..self.map_end(lr.end).min(self.content_end),
            baseline,
            x0,
            x1: x0 + adv + extra - trailing_tabs,
            ascent: f.ascent,
            descent: f.descent,
            paragraph: self.index,
            nominal_size: f.nominal_size,
            nominal_leading: f.nominal_leading,
            baseline_step: f.step,
        });
    }
}
