//! Per-paragraph preparation of a text layer's layout: the paragraph's shaped text (prefix, case
//! mapping, tabs), the parley shaping pass over it, and its line breaking.

use std::borrow::Cow;
use std::cell::Cell;
use std::ops::Range;

use parley::{Alignment, AlignmentOptions, FontFeatures, Layout, LayoutContext, StyleProperty};
use photocraft_doc::text::{Caps, CharStyle, ParagraphStyle, TextAlign, TextDirection};

use super::area::{LineMetrics, MAX_AREA_PASSES, area_metrics, break_area};
use super::paragraphs::{strip_break, tab_widths};
use super::style::{SYNTHETIC_SMALL_CAPS_SCALE, SmallCapsMode, drawn_style, feature_list, hangul_runs, probe_smcp, small_caps_mode, style_props};
use super::vertical::{VerticalForm, VerticalMetrics};
use super::{Env, FORCED_LINE_BREAK, Flow, LRM, RLM, RunBrush, Slot};
use super::{cjk_line_break, glyph_scale, shaping_scale};
use crate::fonts::FontDb;
use crate::layout::DEFAULT_TAB_STOP_PT;
use crate::mojikumi::Cell as SpacingCell;
use unicode_segmentation::UnicodeSegmentation;

/// The character styles of `runs`, with families resolved (PostScript names from PSDs, unknown
/// families) and drawn the way they are laid out.
pub(super) fn resolve_run_styles(fonts: &mut FontDb, runs: &[photocraft_doc::text::TextRun]) -> Vec<CharStyle> {
    runs.iter()
        .map(|r| {
            let mut s = r.style.clone();
            adopt_postscript_face(fonts, &mut s);
            // Drawn with a fallback for now; a host that serves this family fetches it (`served`).
            if !fonts.has_family(&s.font_family) {
                crate::served::request(&s.font_family);
            }
            fonts.select_named_face(&mut s);
            drawn_style(&mut s);
            s
        })
        .collect()
}

/// A style naming a PostScript face the family doesn't carry takes the family the face resolves to.
fn adopt_postscript_face(fonts: &mut FontDb, s: &mut CharStyle) {
    let Some(ps) = s.postscript_name.clone() else {
        return;
    };
    if fonts.faces(&s.font_family).iter().any(|f| f.postscript_name.as_deref() == Some(&ps)) {
        return;
    }
    let f = fonts.resolve_postscript(&ps);
    // An exact face match wins; a guessed family only fills a missing family.
    if f.exact || (!fonts.has_family(&s.font_family) && fonts.has_family(&f.family)) {
        s.font_family = f.family;
        s.weight = f.weight;
        s.italic = f.italic;
    }
}

/// Start offset of each item, given the items' lengths.
pub(super) fn running_starts(lens: impl Iterator<Item = usize>) -> Vec<usize> {
    lens.scan(0, |a, len| {
        let s = *a;
        *a += len;
        Some(s)
    })
    .collect()
}

/// How each style sets small caps. Fixed for the whole layout, and the font probe only matters for
/// styles that use small caps. A real `smcp` substitution must receive lowercase source text; only
/// the fallback path uppercases it and scales it down.
pub(super) fn small_caps_modes(fonts: &mut FontDb, styles: &[CharStyle]) -> Vec<SmallCapsMode> {
    styles
        .iter()
        .map(|style| match style.caps {
            photocraft_doc::text::Caps::SmallCaps => small_caps_mode(style.caps, probe_smcp(fonts, style)),
            _ => SmallCapsMode::None,
        })
        .collect()
}

struct InlineCluster {
    range: Range<usize>,
    last_start: usize,
    components: usize,
    fixed_cell: Option<usize>,
    cell: SpacingCell,
    tracking: f32,
    base_advance: f32,
    metric_delta: f32,
}

pub(super) struct BoundarySpacing {
    pub(super) range: Range<usize>,
    pub(super) gap: f32,
    pub(super) reduction: f32,
    pub(super) closing_margin: f32,
}

#[derive(Clone, Copy, Default)]
pub(super) struct LineCompression {
    pub(super) edge: f32,
    pub(super) fraction: f32,
}
impl InlineCluster {
    fn append_spacing(self, next: Option<&Self>, advances: &mut Vec<(Range<usize>, f32)>, edges: &mut Vec<BoundarySpacing>) {
        let next = next.filter(|next| next.range.start == self.range.end);
        let gap = next.map_or(0.0, |next| next.cell.spacing_before(&self.cell).max(-self.base_advance));
        let closing_margin = self.cell.closing_margin();
        if gap.abs() > 0.001 || closing_margin > 0.001 {
            let reduction = next.map_or(0.0, |next| self.cell.spacing_reduction(&next.cell, gap));
            edges.push(BoundarySpacing { range: self.last_start..self.range.end, gap, reduction, closing_margin });
        }
        let delta = self.metric_delta + gap;
        if delta.abs() > 0.001 {
            advances.push((self.range, (self.tracking + delta) / self.components as f32));
        }
    }
}

/// Measure Parley's legal break segments using the final glyph advances. At a possible
/// line end, discard the gap to the next line and allow a closing mark's margin to fit.
fn break_contextual_lines(
    layout: &mut Layout<RunBrush>,
    width: f32,
    first_indent: f32,
    edges: &[BoundarySpacing],
    unbroken: &[Range<usize>],
) -> Vec<LineCompression> {
    struct Measure {
        end: usize,
        advance: f32,
        space: bool,
        legal: bool,
        ligature_continuation: bool,
        gap: f32,
        margin: f32,
        reduction: f32,
    }
    // OverflowWrap::Normal at zero width exposes the same legal breaks (including
    // the CJK override) that Parley would consider when filling the actual box.
    layout.break_all_lines(Some(0.0));
    let mut clusters = Vec::new();
    for line in layout.lines() {
        let line_end = line.text_range().end;
        for run in line.runs() {
            for c in run.clusters() {
                let end = c.text_range().end;
                let edge = edges.binary_search_by_key(&end, |edge| edge.range.end).ok().and_then(|i| edges.get(i));
                clusters.push(Measure {
                    end,
                    advance: c.advance(),
                    space: c.is_space_or_nbsp(),
                    legal: end == line_end,
                    ligature_continuation: c.is_ligature_continuation(),
                    gap: edge.map_or(0.0, |edge| edge.gap),
                    margin: edge.map_or(0.0, |edge| edge.closing_margin),
                    reduction: edge.map_or(0.0, |edge| edge.reduction),
                });
            }
        }
    }
    clusters.sort_by_key(|c| c.end);
    let max_saving = edges.iter().map(|e| e.gap + e.closing_margin).fold(0.0, f32::max);
    let mut builder = layout.break_lines();
    builder.state_mut().set_layout_max_advance(width);
    builder.state_mut().set_line_max_advance(width);
    let mut compression = Vec::new();
    let mut start = 0;
    while start < clusters.len() {
        let available = width - if start == 0 { first_indent } else { 0.0 };
        let mut width = 0.0;
        let mut whitespace = 0.0;
        let mut reduction = 0.0;
        let mut regular = None;
        let mut emergency = None;
        let mut first = None;
        for (i, c) in clusters.iter().enumerate().skip(start) {
            width += c.advance;
            whitespace = if c.space { whitespace + c.advance } else { 0.0 };
            reduction += c.reduction;
            let next = i + 1;
            if clusters.get(next).is_some_and(|n| n.ligature_continuation) || crate::comic::range_at(unbroken, c.end).is_some_and(|i| unbroken[i].start < c.end)
            {
                continue;
            }
            first.get_or_insert(next);
            let excess = width - whitespace - c.gap - available;
            let interior = reduction - c.reduction;
            if excess <= c.margin + interior + 0.001 {
                let edge = excess.clamp(0.0, c.margin);
                let fraction = if interior > 0.0 { ((excess - edge) / interior).clamp(0.0, 1.0) } else { 0.0 };
                let fit = (next, LineCompression { edge, fraction });
                emergency = Some(fit);
                if c.legal {
                    regular = Some(fit);
                }
            } else if width - whitespace - reduction > available + max_saving {
                break;
            }
        }
        let (end, trim) = regular.or(emergency).unwrap_or((first.unwrap_or(start + 1), LineCompression::default()));
        let count = u32::try_from(end - start).unwrap_or(u32::MAX);
        if builder.break_next_with_length(count).is_none() {
            break;
        }
        compression.push(trim);
        start = end;
    }
    builder.finish();
    compression
}

/// Whether a style in text `range` draws digits other than as typed.
fn restyles_digits(env: &Env<'_>, range: &Range<usize>) -> bool {
    let (si0, si_end) = (env.style_at(range.start), env.run_starts.partition_point(|&rs| rs < range.end).max(env.style_at(range.start) + 1));
    env.styles.get(si0..si_end.min(env.styles.len())).is_some_and(|s| s.iter().any(|st| st.digits != photocraft_doc::text::Digits::AsTyped))
}

/// What line placement needs of one paragraph: its text, styles, indents and the extents its lines
/// break at.
pub(super) struct Para<'a> {
    pub(super) env: &'a Env<'a>,
    pub(super) index: usize,
    pub(super) ps: ParagraphStyle,
    pub(super) start: usize,
    pub(super) content_end: usize,
    pub(super) prefix: &'static str,
    pub(super) ptext: String,
    synthetic_small_caps: Vec<(Range<usize>, f32)>,
    /// Offsets in the paragraph text of the spaces standing in for tabs.
    pub(super) tabs: Vec<usize>,
    pub(super) offsets: crate::comic::SourceOffsets,
    /// Runs intersecting the paragraph: `si0..si_end`.
    si0: usize,
    si_end: usize,
    forms: Vec<(Range<usize>, VerticalForm)>,
    cell_steps: Vec<(f32, f32)>,
    pub(super) cells: Vec<Range<usize>>,
    pub(super) linear: Vec<Range<usize>>,
    pub(super) unbroken: Vec<Range<usize>>,
    pub(super) advances: Vec<(Range<usize>, f32)>,
    pub(super) edges: Vec<BoundarySpacing>,
    pub(super) compression: Vec<LineCompression>,
    fallback: Vec<String>,
    pub(super) indent_start: f32,
    indent_end: f32,
    pub(super) first_indent: f32,
    /// Box extent along the lines: where they start.
    pub(super) line_origin: f32,
    /// Box extent along the lines, less the indents; `None` for point text.
    pub(super) avail: Option<f32>,
    pub(super) tab_px: f32,
    /// Line-breaking passes left for this paragraph's area type (see `break_area`).
    area_budget: Cell<usize>,
}

impl<'a> Para<'a> {
    pub(super) fn new(env: &'a Env<'a>, fonts: &FontDb, index: usize, range: Range<usize>, ps: ParagraphStyle) -> Self {
        let k = env.k;
        let content_end = strip_break(env.text, &range);
        let prefix = match ps.direction {
            // Drawn Indic digits would count as the first left-to-right letter: keep the typed
            // text's direction.
            TextDirection::Auto if restyles_digits(env, &range) && crate::digits::starts_rtl(&env.text[range.start..content_end]) => RLM,
            TextDirection::Auto => "",
            TextDirection::Ltr => LRM,
            TextDirection::Rtl => RLM,
        };
        let prange = &range;
        let content = &env.text[range.start..content_end];
        let style_at = |off| env.style_at(off);
        let vertical = env.vertical;
        let composition = env.composition;
        let comic_groups = env.groups;
        let mut ctx = crate::digits::Context::default();
        let mut ptext = String::with_capacity(prefix.len() + content.len());
        ptext.push_str(prefix);
        // Ranges in `ptext` for lowercase characters rendered as synthetic small caps.
        // They have the same UTF-8 length as their uppercase form, so the layer's byte-based
        // run and caret offsets remain unchanged.
        let mut synthetic_small_caps: Vec<(Range<usize>, f32)> = Vec::new();
        // Offsets in `ptext` of the spaces standing in for tabs.
        let mut tabs: Vec<usize> = Vec::new();
        let mut offsets = crate::comic::SourceOffsets::new(prefix.len());
        let mut chars = content.char_indices().map(|(i, ch)| (prange.start + i, ch)).peekable();
        while let Some((at, ch)) = chars.next() {
            // A forced line break ends the line but not the paragraph. The line breaker knows
            // it as a newline, which has the same length, so text offsets don't move.
            if ch == FORCED_LINE_BREAK {
                ptext.push('\n');
                continue;
            }
            // Imported PSD text can contain literal tab controls. Font shaping may
            // render those as .notdef boxes; a space preserves the one-byte source
            // and style/caret offsets while supplying a real whitespace advance. The space
            // is widened to its tab stop after line breaking (`tab_px` below).
            if ch == '\t' {
                tabs.push(ptext.len());
                ptext.push(' ');
                continue;
            }
            let si = style_at(at);
            let style = &env.styles[si];
            let drawn = crate::digits::styled(ch, env.styles[si].digits, ctx);
            ctx.see(ch);
            if drawn != ch {
                ptext.push(drawn);
                if drawn.len_utf8() != ch.len_utf8() {
                    offsets.record(at - range.start..at - range.start + ch.len_utf8(), ptext.len() - drawn.len_utf8()..ptext.len());
                }
                continue;
            }
            let font = composition.get(si).and_then(|face| face.font.as_ref());
            let start = ptext.len();
            if let Some(end) = crate::comic::push_display_mark(&mut ptext, (at, ch), &mut chars, comic_groups, font, vertical, |next| style_at(next) == si) {
                if end - at != ch.len_utf8() || ptext.len() - start != ch.len_utf8() || crate::comic::compound(ch).is_some() {
                    offsets.record(at - prange.start..end - prange.start, start..ptext.len());
                }
                continue;
            }
            let caps = style.caps;
            if caps == Caps::AllCaps || env.small_caps[si] == SmallCapsMode::Synthetic {
                let up: String = ch.to_uppercase().collect();
                if up.len() == ch.len_utf8() {
                    ptext.push_str(&up);
                    if caps == Caps::SmallCaps && ch.is_lowercase() {
                        let end = ptext.len();
                        synthetic_small_caps.push((end - up.len()..end, style.size_pt * k * SYNTHETIC_SMALL_CAPS_SCALE * shaping_scale(style, vertical)));
                    }
                    continue;
                }
            }
            ptext.push(ch);
        }
        let map = |off| range.start + offsets.source(off, false);
        use crate::comic::GroupKind;
        let groups = comic_groups.within(prange.start..content_end);
        let display_range = |g: &crate::comic::Group| offsets.display(g.range.start - prange.start)..offsets.display(g.range.end - prange.start);
        let (cells, cross_cells): (Vec<_>, Vec<_>) = groups
            .iter()
            .filter(|g| g.kind == GroupKind::Upright)
            .map(|g| {
                let range = display_range(g);
                let cross = g.cross || crate::comic::takes_cross_baseline(&ptext[range.clone()]);
                (range, cross)
            })
            .unzip();
        let linear: Vec<_> = groups.iter().filter(|g| g.kind == GroupKind::Linear).map(display_range).collect();
        let unbroken: Vec<_> =
            groups.iter().filter(|g| g.kind != GroupKind::Stacked).map(display_range).filter(|r| ptext[r.clone()].chars().nth(1).is_some()).collect();
        let cell_steps: Vec<_> = cells
            .iter()
            .map(|range| {
                let members = &ptext[range.clone()];
                let size = members
                    .char_indices()
                    .map(|(at, _)| {
                        let style = &env.styles[style_at(map(range.start + at))];
                        style.size_pt * k * glyph_scale(style.vertical_scale)
                    })
                    .fold(0.01f32, f32::max);
                let count = members.chars().count().max(1) as f32;
                (size / count, count)
            })
            .collect();
        let mut forms: Vec<(Range<usize>, VerticalForm)> = Vec::new();
        if vertical {
            for (start, grapheme) in ptext.grapheme_indices(true) {
                let Some(ch) = grapheme.chars().next() else { continue };
                let end = start + grapheme.len();
                let si = style_at(map(start));
                let face = composition.get(si);
                let font = face.and_then(|face| face.font.as_ref());
                let cross = crate::comic::range_at(&cells, start).is_some_and(|i| cross_cells[i]);
                // Shape the members of a linear group on the same horizontal baseline
                // before rotating the line; independent vertical forms can break its stroke.
                let kind = if start >= prefix.len() { comic_groups.at(map(start)).map(|g| g.kind) } else { None };
                let form = match kind {
                    Some(GroupKind::Stacked) => VerticalForm::Upright,
                    Some(GroupKind::Linear | GroupKind::Sideways) => VerticalForm::Sideways,
                    _ if cross => VerticalForm::Sideways,
                    _ => VerticalForm::of(ch, face.is_some_and(|face| face.japanese), font, env.styles[si].language.as_deref()),
                };
                if let Some((range, _)) = forms.last_mut().filter(|(_, prior)| *prior == form) {
                    range.end = end;
                } else {
                    forms.push((start..end, form));
                }
            }
        }
        // Scripts the loaded fonts may lack (Arabic, Japanese, …): a host serving a font for them
        // fetches it (`served`); it joins the fallback stack once it arrives.
        crate::served::request_for_text(&ptext);
        let fallback = fonts.fallback_stack().map(str::to_string).collect();
        let si0 = env.style_at(range.start);
        let si_end = env.run_starts.partition_point(|&rs| rs < content_end).max(si0 + 1).min(env.styles.len());
        let indent_start = ps.start_indent_pt * k;
        let indent_end = ps.end_indent_pt * k;
        let first_indent = ps.first_line_indent_pt * k;
        // Box extent along the lines: width, or height for vertical type (columns).
        let (box_x, box_y, box_w, box_h) = env.box_rect;
        let (line_origin, line_len) = if env.vertical { (box_y, box_h) } else { (box_x, box_w) };
        let avail = if env.is_box { Some((line_len - indent_start - indent_end).max(1.0)) } else { None };
        Self {
            env,
            index,
            ps,
            start: range.start,
            content_end,
            prefix,
            ptext,
            synthetic_small_caps,
            tabs,
            offsets,
            si0,
            si_end,
            forms,
            cell_steps,
            cells,
            linear,
            unbroken,
            advances: Vec::new(),
            edges: Vec::new(),
            compression: Vec::new(),
            fallback,
            indent_start,
            indent_end,
            first_indent,
            line_origin,
            avail,
            tab_px: DEFAULT_TAB_STOP_PT * k,
            area_budget: Cell::new(MAX_AREA_PASSES),
        }
    }

    pub(super) fn first_style(&self) -> &'a CharStyle {
        &self.env.styles[self.si0]
    }

    pub(super) fn map_offset(&self, o: usize) -> usize {
        self.start + self.offsets.source(o, false)
    }

    pub(super) fn map_end(&self, o: usize) -> usize {
        self.start + self.offsets.source(o, true)
    }

    fn contextual_wrap(&self) -> bool {
        self.env.is_box && (!self.edges.is_empty() || !self.unbroken.is_empty()) && !self.ptext.contains('\n')
    }

    fn shape(&self, lcx: &mut LayoutContext<RunBrush>, fcx: &mut parley::FontContext, tab_spacing: &[f32]) -> Layout<RunBrush> {
        let env = self.env;
        let k = env.k;
        let vertical = env.vertical;
        let line_break = move |context| cjk_line_break(context, vertical);
        let mut b = lcx.ranged_builder(fcx, &self.ptext, 1.0, false);
        if env.is_box {
            b.set_line_break_override(Some(&line_break));
            if !self.contextual_wrap() {
                b.push_default(StyleProperty::OverflowWrap(parley::OverflowWrap::BreakWord));
            }
        }
        let si0 = self.si0;
        let style = &env.styles[si0];
        for p in style_props(style, k * shaping_scale(style, vertical), &self.fallback, si0 as u32, env.small_caps[si0], vertical) {
            b.push_default(p);
        }
        for ri in self.si0..self.si_end {
            let st = &env.styles[ri];
            let rs = env.run_starts[ri];
            let (a, z) = (rs.max(self.start), (rs + env.runs[ri].len).min(self.content_end));
            if a >= z {
                continue;
            }
            let range = self.offsets.display(a - self.start)..self.offsets.display(z - self.start);
            // A style run covering only a hidden comic tag has no shaping range.
            if range.is_empty() {
                continue;
            }
            for p in style_props(st, k * shaping_scale(st, vertical), &self.fallback, ri as u32, env.small_caps[ri], vertical) {
                b.push(p, range.clone());
            }
            let mut first = self.forms.partition_point(|(r, _)| r.end <= range.start);
            while let Some((span, form)) = self.forms.get(first).filter(|(r, _)| r.start < range.end) {
                if *form != VerticalForm::Sideways {
                    let r = (range.start.max(span.start))..(range.end.min(span.end));
                    let mut feats = feature_list(st, env.small_caps[ri], Some(*form));
                    // Stacked letters occupy independent cells. Horizontal pair adjustments
                    // and ligatures must not cross their boundaries.
                    if st.vertical_orientation == Some(photocraft_doc::text::VerticalTextMode::Upright) {
                        feats.extend(["kern", "liga", "clig", "dlig"].map(|tag| format!("\"{tag}\" 0")));
                    }
                    b.push(StyleProperty::FontFeatures(FontFeatures::Source(Cow::Owned(feats.join(", ")))), r.clone());
                    b.push(StyleProperty::Brush(RunBrush(ri as u32, *form)), r);
                }
                first += 1;
            }
        }
        for (range, size) in &self.synthetic_small_caps {
            b.push(StyleProperty::FontSize(*size), range.clone());
        }
        // Korean breaks lines at spaces, between words, as Photoshop sets it; Unicode's
        // default rules break between any two Hangul syllables, mid-word (#5959).
        for range in hangul_runs(&self.ptext) {
            b.push(StyleProperty::WordBreak(parley::WordBreak::KeepAll), range);
        }
        for range in &self.unbroken {
            if let Some((last, _)) = self.ptext[range.clone()].char_indices().next_back()
                && last != 0
            {
                b.push(StyleProperty::TextWrapMode(parley::TextWrapMode::NoWrap), range.start..range.start + last);
            }
        }
        for (range, spacing) in &self.advances {
            b.push(StyleProperty::LetterSpacing(*spacing), range.clone());
        }
        for (&at, &spacing) in self.tabs.iter().zip(tab_spacing) {
            b.push(StyleProperty::LetterSpacing(spacing), at..at + 1);
        }
        b.build(&self.ptext)
    }

    /// Where an area paragraph's first row goes: no higher than one leading (plus paragraph
    /// spacing) below the previous paragraph's last line.
    fn area_origin(&self, m: LineMetrics, flow: &Flow) -> f32 {
        let space_before = if flow.prev_baseline.is_some() { self.ps.space_before_pt * self.env.k } else { 0.0 };
        match (&self.env.area, flow.prev_baseline) {
            (Some(_), Some(b)) => b + m.leading + flow.pending_space + space_before,
            (Some(a), None) => a.bounds[1] + m.ascent,
            (None, _) => 0.0,
        }
    }

    /// Breaks `layout` into lines; for area type also returns each line's slot and whether the
    /// shape ran full.
    fn break_lines(&mut self, layout: &mut Layout<RunBrush>, flow: &Flow) -> (Vec<Slot>, bool) {
        let env = self.env;
        if self.first_indent != 0.0 {
            layout.set_text_indent(self.first_indent, parley::IndentOptions::default());
        }
        let Some(a) = &env.area else {
            if self.contextual_wrap()
                && let Some(width) = self.avail
            {
                self.compression = break_contextual_lines(layout, width, self.first_indent, &self.edges, &self.unbroken);
            } else {
                layout.break_all_lines(self.avail);
            }
            return (Vec::new(), false);
        };
        // Plan every row with the paragraph's real line metrics (its tallest font and
        // largest leading, measured on the unwrapped paragraph), so no wrapped line comes
        // out taller than the row it was planned in and no second plan is needed.
        layout.break_all_lines(None);
        let m = area_metrics(layout, env.styles, &self.ps, env.k, self.first_style(), env.vertical);
        let from = self.area_origin(m, flow);
        let first_px = self.first_style().size_pt * env.k;
        break_area(layout, a, from, m, (self.indent_start, self.indent_end), first_px, 1.0, &self.area_budget)
    }

    // Use the same font advances for wrapping, caret placement and editable PSD text.
    fn measure_spacing(&mut self, layout: &mut Layout<RunBrush>) {
        let Self { env, cells, cell_steps, forms, ptext, prefix, unbroken, .. } = &*self;
        let composition = env.composition;
        let compose_japanese = env.compose_japanese;
        let mut advances = Vec::new();
        let mut edges = Vec::new();
        if compose_japanese || !cells.is_empty() || !unbroken.is_empty() || forms.iter().any(|(_, form)| *form != VerticalForm::Sideways) {
            layout.break_all_lines(None);
            for line in layout.lines() {
                let mut prior: Option<InlineCluster> = None;
                for run in line.runs() {
                    let mut metrics = None;
                    let mut metrics_style = None;
                    for cluster in run.visual_clusters() {
                        let RunBrush(si, form) = cluster.first_style().brush;
                        let range = cluster.text_range();
                        let fixed_cell = crate::comic::range_at(cells, range.start);
                        let cell = fixed_cell.map(|i| cell_steps[i]);
                        if range.start < prefix.len() || (!compose_japanese && form == VerticalForm::Sideways && cell.is_none()) {
                            continue;
                        }
                        let st = &env.styles[si as usize];
                        if form == VerticalForm::Upright && metrics_style != Some(si) {
                            metrics = VerticalMetrics::new(run.font(), run.normalized_coords(), run.font_size(), st);
                            metrics_style = Some(si);
                        }
                        let tracking = st.tracking / 1000.0 * run.font_size();
                        let source = ptext.get(range.clone()).and_then(|s| s.chars().next());
                        let base_advance = if let Some((step, _)) = cell {
                            Some(step)
                        } else if form == VerticalForm::Upright {
                            metrics.as_ref().zip(cluster.glyphs().next()).map(|(vm, glyph)| vm.advance(vm.glyph(glyph.id, source)))
                        } else {
                            None
                        }
                        .unwrap_or(cluster.advance() - tracking);
                        let cell_tracking = cell.map_or(tracking, |(_, count)| tracking / count);
                        let delta = base_advance + cell_tracking - cluster.advance();
                        // A single spacing adjustment for the cell keeps kerning and
                        // ligatures intact across the second shaping pass.
                        if fixed_cell.is_some()
                            && let Some(previous) = prior.as_mut().filter(|p| p.fixed_cell == fixed_cell && p.range.end == range.start)
                        {
                            previous.last_start = range.start;
                            previous.range.end = range.end;
                            previous.components += 1;
                            previous.base_advance += base_advance;
                            previous.tracking += tracking;
                            previous.metric_delta += delta;
                            continue;
                        }
                        let japanese = compose_japanese && composition[si as usize].japanese && !cluster.is_rtl();
                        let cell = if cell.is_some() {
                            SpacingCell::ideographic(run.font_size(), japanese)
                        } else {
                            SpacingCell::new(source.unwrap_or_default(), run.font_size(), base_advance, japanese)
                        };
                        let next =
                            InlineCluster { last_start: range.start, range, components: 1, fixed_cell, cell, tracking, base_advance, metric_delta: delta };
                        if let Some(previous) = prior.replace(next) {
                            previous.append_spacing(prior.as_ref(), &mut advances, &mut edges);
                        }
                    }
                }
                if let Some(last) = prior {
                    last.append_spacing(None, &mut advances, &mut edges);
                }
            }
        }
        edges.sort_by_key(|edge| edge.range.end);
        advances.sort_by_key(|(range, _)| range.start);
        self.edges = edges;
        self.advances = advances;
    }

    pub(super) fn break_paragraph(
        &mut self,
        lcx: &mut LayoutContext<RunBrush>,
        fcx: &mut parley::FontContext,
        flow: &Flow,
    ) -> (Layout<RunBrush>, Vec<Slot>, bool) {
        let wide = if self.env.wraps { self.tab_px } else { 0.0 };
        let tab_spacing = vec![wide; self.tabs.len()];
        let mut layout = self.shape(lcx, fcx, &tab_spacing);
        self.measure_spacing(&mut layout);
        if !self.advances.is_empty() || !self.edges.is_empty() {
            layout = self.shape(lcx, fcx, &tab_spacing);
        }
        let (slots, full) = self.break_lines(&mut layout, flow);
        if self.env.wraps && !self.tabs.is_empty() {
            let initial = self.compression.clone();
            let first = tab_widths(&layout, &self.tabs, self.indent_start, self.first_indent, self.tab_px);
            let mut want: Vec<f32> = first.iter().map(|t| t.width).collect();
            for _ in 0..4 {
                let spacing: Vec<f32> = first.iter().zip(&want).map(|(t, w)| w - (t.advance - self.tab_px)).collect();
                let mut next = self.shape(lcx, fcx, &spacing);
                let (slots, full) = self.break_lines(&mut next, flow);
                let got: Vec<f32> = tab_widths(&next, &self.tabs, self.indent_start, self.first_indent, self.tab_px).iter().map(|t| t.width).collect();
                if got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 0.01) {
                    return (next, slots, full);
                }
                want = got;
            }
            self.compression = initial;
        }
        (layout, slots, full)
    }

    /// How parley aligns the paragraph's lines.
    pub(super) fn alignment(&self) -> Alignment {
        if !self.env.wraps {
            return Alignment::Left;
        }
        match self.ps.align {
            TextAlign::Left => Alignment::Left,
            TextAlign::Center => Alignment::Center,
            TextAlign::Right => Alignment::Right,
            _ => Alignment::Justify,
        }
    }

    pub(super) fn align_options(&self) -> AlignmentOptions {
        AlignmentOptions { align_when_overflowing: !self.env.wraps || self.env.overflow_visible }
    }
}
