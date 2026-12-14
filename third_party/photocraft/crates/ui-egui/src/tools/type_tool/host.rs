//! The edited type layer as the framework text editor's host.

use std::ops::Range;

use craft::behavior::kurbo::Point;
use craft::text::ui::editor::{
    CaretAffinity, CaretLine, CaretStop, EditKind, HostLine, HostRun, StyleKey, TabKeys, TextEditorHost, TextReplacement, TextSelection,
};
use photocraft_doc::LayerId;
use photocraft_doc::text::ParagraphStyle;
use photocraft_engine::type_cmds::leading_step_base;
use photocraft_text::warp::{Placement, Warp};

use super::editing::{kern_pair, selected_styles, step_char_metric, toggle_char_style, toggle_hyphenate};
use super::layout::{doc_point, hit_at, is_vertical, layout, path_warp};
use super::{Affine, Arc, PhotocraftApp, TextLayer, TextLayout, byte_of, byte_range, insertion_style, text_layer};

/// A type layer's text, layout and formatting for one editing session. Geometry is in document units.
pub(crate) struct LayerHost<'a> {
    app: &'a mut PhotocraftApp,
    layer: LayerId,
}

impl<'a> LayerHost<'a> {
    /// The host of `layer` in the active document.
    pub(crate) fn new(app: &'a mut PhotocraftApp, layer: LayerId) -> Self {
        Self { app, layer }
    }

    /// PhotoCraft's measured horizontal selection shortcuts take 1/5 pt, rather than the shared editor's 2/10.
    /// Keep its existing behavior for mixed values of the edited metric, vertical text and a bare caret.
    fn point_metric_step(&self, selection: TextSelection, by: f32, uniform: fn(&TextLayer, Range<usize>) -> bool) -> f32 {
        let Some(text) = self.app.session.active().and_then(|st| text_layer(&st.doc, self.layer)) else { return by };
        let range = selection.range();
        if range.is_empty() || is_vertical(self.app, self.layer) || !uniform(text, range) { by } else { by * 0.5 }
    }

    fn laid_out(&mut self) -> Option<Laid> {
        let (l, aff, text) = layout(self.app, self.layer)?;
        let warp = path_warp(self.app, self.layer, &l);
        Some(Laid { l, aff, text, warp })
    }
}

/// Leading steps from the explicit value or from the character size times that paragraph's auto factor.
/// A character run can cross a paragraph boundary, so compare the selected intersections in byte order.
fn uniform_leading(text: &TextLayer, range: Range<usize>) -> bool {
    let (a, b) = byte_range(&text.text, range.start, range.end);
    let mut paragraphs = text.paragraph_runs().into_iter();
    let mut paragraph_end = 0;
    let mut auto = ParagraphStyle::default().auto_leading;
    let mut char_end = 0;
    let mut first = None;
    for run in text.char_runs() {
        let mut start = char_end.max(a);
        char_end += run.len;
        let end = char_end.min(b);
        while start < end {
            if run.style.leading_pt.is_some() {
                start = end;
            } else {
                while paragraph_end <= start {
                    let Some(paragraph) = paragraphs.next() else { return false };
                    paragraph_end += paragraph.len;
                    auto = paragraph.style.auto_leading;
                }
                start = end.min(paragraph_end);
            }
            let leading = leading_step_base(&run.style, auto);
            if leading != *first.get_or_insert(leading) {
                return false;
            }
        }
        if char_end >= b {
            break;
        }
    }
    first.is_some()
}

/// Baseline shift starts from the selected characters' shifts, independent of leading and paragraph settings.
fn uniform_baseline_shift(text: &TextLayer, range: Range<usize>) -> bool {
    let mut shifts = selected_styles(text, range.start, range.end).into_iter().map(|style| {
        let shift = style.baseline_shift_pt;
        if shift.is_finite() { shift } else { 0.0 }
    });
    shifts.next().is_some_and(|first| shifts.all(|shift| shift == first))
}

/// The layer's layout with what maps its line space to the document.
struct Laid {
    l: Arc<TextLayout>,
    aff: Affine,
    text: String,
    warp: Option<Warp>,
}

impl Laid {
    fn at_text(&self, (x, y): (f32, f32)) -> Point {
        let (u, v) = self.l.to_line(x, y);
        self.at(u, v)
    }

    /// A line-space point in document units.
    fn at(&self, x: f32, y: f32) -> Point {
        let p = doc_point(&self.l, &self.aff, self.warp.as_ref(), x, y);
        Point::new(p.x, p.y)
    }
}

/// The chars before byte `byte` of `text`.
fn chars_before(text: &str, byte: usize) -> usize {
    text.char_indices().take_while(|(i, _)| *i < byte).count()
}

/// The line that ends at byte `byte` where a soft wrap continues the text on the next line: the line an upstream caret
/// at `byte` belongs to. `None` away from a soft wrap, where both sides of the caret are one line.
fn wrap_line(l: &TextLayout, byte: usize) -> Option<usize> {
    l.lines.windows(2).position(|pair| pair[0].range.end == byte && pair[1].range.start == byte)
}

/// A line's text without its break, and its chars in `text`.
fn line_chars<'t>(text: &'t str, bytes: &Range<usize>) -> (&'t str, Range<usize>) {
    let line = text.get(bytes.clone()).unwrap_or("").trim_end_matches(['\n', '\r']);
    let start = chars_before(text, bytes.start);
    (line, start..start + line.chars().count())
}

/// The measured forward stop skips one space between two words. Other boundaries use the editor's rules.
fn next_word_start(text: &str, offset: usize) -> Option<usize> {
    const BREAKS: [char; 3] = [' ', '\n', '\r'];
    let (before, after) = text.split_at(byte_of(text, offset));
    let prefix = before.rsplit(BREAKS).next()?;
    let suffix = after.split(BREAKS).next()?;
    let next = after[suffix.len()..].strip_prefix(' ')?.split(BREAKS).next()?;
    if (prefix.is_empty() && suffix.is_empty()) || next.is_empty() || !prefix.chars().chain(suffix.chars()).chain(next.chars()).all(char::is_alphanumeric) {
        return None;
    }
    Some(offset + suffix.chars().count() + 1)
}

impl TabKeys for LayerHost<'_> {
    fn tab(&mut self, _: TextSelection, _: bool) -> Option<TextSelection> {
        // Use the editor's default text actions: Tab inserts a character and Shift+Tab does nothing.
        None
    }
}

impl TextEditorHost for LayerHost<'_> {
    fn tab_keys(&mut self) -> Option<&mut dyn TabKeys> {
        Some(self)
    }

    fn text(&self) -> &str {
        self.app.session.active().and_then(|st| text_layer(&st.doc, self.layer)).map_or("", |t| t.text.as_str())
    }

    fn copy_html(&mut self, selection: TextSelection) -> Option<String> {
        // Side channel for #18251: keep the selection's character runs beside the plain clipboard text.
        insertion_style::remember_selection(self.app, selection);
        None
    }

    fn replace(&mut self, range: Range<usize>, text: &str, kind: EditKind) -> Option<TextReplacement> {
        // A free transform in progress commits before the text changes under it.
        crate::type_transform::finish(self.app);
        // The engine inserts the whole text, its line breaks as `\n`; the caret goes after it.
        let end = range.start + insertion_style::stored_chars(text);
        insertion_style::replace(self.app, range.start, range.end, text, kind).then(|| TextReplacement::new(range.start..end, TextSelection::caret_at(end)))
    }

    fn hit(&mut self, at: Point) -> (usize, usize) {
        hit_at(self.app, self.layer, at.x, at.y)
    }

    fn caret(&mut self, offset: usize, affinity: CaretAffinity) -> Option<CaretLine> {
        let g = self.laid_out()?;
        let byte = byte_of(&g.text, offset);
        let upstream = (affinity == CaretAffinity::Upstream).then(|| wrap_line(&g.l, byte)).flatten();
        if upstream.is_none()
            && let Some([start, end]) = g.l.combined_caret(byte)
        {
            return Some(CaretLine::new(g.at_text(start), g.at_text(end)));
        }
        let pending_shift = insertion_style::pending(self.app)
            .filter(|p| p.layer == self.layer.0 && p.caret == offset && p.baseline_shift_explicit)
            .map(|p| g.l.typing_shift(byte, p.style.baseline_shift_pt, p.size_explicit.then_some(p.style.size_pt)));
        let shift = || pending_shift.unwrap_or_else(|| g.l.caret_shift(byte));
        let (x, top, bot) = if g.l.lines.is_empty() {
            let shift = pending_shift.unwrap_or(0.0);
            (0.0, -(12.0 * g.l.px_per_pt.max(1.0)) - shift, 3.0 - shift)
        } else if let Some(ln) = upstream.and_then(|i| g.l.lines.get(i)) {
            // At a soft wrap the offset ends this line and starts the next: an upstream caret is at this one's end.
            let baseline = ln.baseline - shift();
            (ln.x1, baseline - ln.ascent, baseline + ln.descent)
        } else {
            g.l.caret_with_shift(byte, shift())
        };
        Some(CaretLine::new(g.at(x, top), g.at(x, bot)))
    }

    fn selection_quads(&mut self, range: Range<usize>) -> Vec<[Point; 4]> {
        let Some(g) = self.laid_out() else { return Vec::new() };
        let (a, b) = (byte_of(&g.text, range.start), byte_of(&g.text, range.end));
        let mut out = Vec::new();
        if a >= b {
            return out;
        }
        for (li, ln) in g.l.lines.iter().enumerate() {
            let mut xs = Vec::new();
            for c in g.l.clusters.iter().filter(|c| c.line == li && c.range.start >= a && c.range.end <= b) {
                if let Some([x0, y0, x1, y1]) = c.combined {
                    out.push([(x0, y0), (x1, y0), (x1, y1), (x0, y1)].map(|p| g.at_text(p)));
                } else {
                    xs.push((c.x, c.x + c.advance));
                }
            }
            let (mut x0, mut x1) = xs.iter().fold((f32::MAX, f32::MIN), |(lo, hi), (p, q)| (lo.min(*p), hi.max(*q)));
            // A selected line break shows as a small sliver past the line end.
            if b > ln.range.end && a <= ln.range.end {
                x1 = x1.max(ln.x1 + (ln.ascent + ln.descent) * 0.25);
                x0 = x0.min(ln.x1);
            }
            let baseline = ln.baseline - g.l.range_shift(a.max(ln.range.start)..b.min(ln.range.end));
            let (top, bot) = (baseline - ln.ascent, baseline + ln.descent);
            let quad = |p: f32, q: f32| [g.at(p, top), g.at(q, top), g.at(q, bot), g.at(p, bot)];
            if let Some(w) = &g.warp {
                // On a path each glyph turns on its own; glyphs past the path's end are not drawn, so neither is their highlight.
                for (p, q) in xs.into_iter().filter(|&(p, q)| w.place_glyph(f64::from(p + q) / 2.0) != Placement::Hidden) {
                    out.push(quad(p, q));
                }
            } else if x0 < x1 {
                out.push(quad(x0, x1));
            }
        }
        out
    }

    fn underline_segments(&mut self, range: Range<usize>) -> Vec<[Point; 2]> {
        let Some(g) = self.laid_out() else { return Vec::new() };
        let (a, b) = (byte_of(&g.text, range.start), byte_of(&g.text, range.end));
        let mut out = Vec::new();
        for (li, ln) in g.l.lines.iter().enumerate() {
            let (x0, x1) =
                g.l.clusters
                    .iter()
                    .filter(|c| c.line == li && c.range.start >= a && c.range.end <= b)
                    .fold((f32::MAX, f32::MIN), |(lo, hi), c| (lo.min(c.x), hi.max(c.x + c.advance)));
            if x0 >= x1 {
                continue;
            }
            let y = ln.baseline - g.l.range_shift(a.max(ln.range.start)..b.min(ln.range.end)) + ln.descent * 0.5;
            // On a path the run is cut into short pieces so the line bends with it.
            let n = if g.warp.is_some() { ((x1 - x0) / 4.0).ceil().clamp(1.0, 512.0) as usize } else { 1 };
            for i in 0..n {
                let (p, q) = (x0 + (x1 - x0) * i as f32 / n as f32, x0 + (x1 - x0) * (i + 1) as f32 / n as f32);
                out.push([g.at(p, y), g.at(q, y)]);
            }
        }
        out
    }

    fn lines(&mut self) -> Vec<HostLine> {
        let Some(g) = self.laid_out() else { return Vec::new() };
        let mut out = Vec::with_capacity(g.l.lines.len());
        for (li, ln) in g.l.lines.iter().enumerate() {
            let (line_text, chars) = line_chars(&g.text, &ln.range);
            let (top, bot) = (ln.baseline - ln.ascent, ln.baseline + ln.descent);
            let corners = [g.at(ln.x0, top), g.at(ln.x1, top), g.at(ln.x1, bot), g.at(ln.x0, bot)];
            // `HostLine::rect` is an `egui::Rect` in document units.
            let rect = egui::Rect::from_min_max(
                egui::pos2(corners.iter().map(|p| p.x).fold(f64::MAX, f64::min) as f32, corners.iter().map(|p| p.y).fold(f64::MAX, f64::min) as f32),
                egui::pos2(corners.iter().map(|p| p.x).fold(f64::MIN, f64::max) as f32, corners.iter().map(|p| p.y).fold(f64::MIN, f64::max) as f32),
            );
            let origin = g.at(ln.x0, ln.baseline);
            let step = g.at(ln.x0 + 1.0, ln.baseline);
            let unit = (step.x - origin.x).hypot(step.y - origin.y) as f32;
            let mut groups: Vec<(bool, Vec<_>)> = Vec::new();
            for c in g.l.clusters.iter().filter(|c| c.line == li) {
                match groups.last_mut() {
                    Some((rtl, members)) if *rtl == c.rtl => members.push(c),
                    _ => groups.push((c.rtl, vec![c])),
                }
            }
            let runs = groups
                .into_iter()
                .map(|(rtl, members)| {
                    let lo = members.iter().map(|c| c.range.start).min().unwrap_or(ln.range.start);
                    let hi = members.iter().map(|c| c.range.end).max().unwrap_or(lo);
                    let (mut positions, mut widths) = (Vec::new(), Vec::new());
                    for c in &members {
                        let n = g.text.get(c.range.clone()).map_or(1, |s| s.chars().count().max(1));
                        for k in 0..n {
                            positions.push((c.x - ln.x0 + c.advance * k as f32 / n as f32) * unit);
                            widths.push(c.advance / n as f32 * unit);
                        }
                    }
                    let rel = |at: usize| at.saturating_sub(ln.range.start).min(line_text.len());
                    HostRun::new(rel(lo)..rel(hi), rtl, positions, widths)
                })
                .collect();
            out.push(HostLine::new(line_text.to_owned(), chars, rect, origin.y as f32, runs));
        }
        out
    }

    fn line_range(&mut self, line: usize) -> Range<usize> {
        let Some(g) = self.laid_out() else { return 0..0 };
        g.l.lines.get(line).map_or(0..0, |ln| line_chars(&g.text, &ln.range).1)
    }

    fn line_step(&mut self, offset: usize, affinity: CaretAffinity, lines: i32) -> (usize, CaretAffinity) {
        let Some((l, _, text)) = layout(self.app, self.layer) else { return (offset, affinity) };
        let byte = byte_of(&text, offset);
        // The position along the line stays that of the start caret over every step. An upstream caret at a soft wrap
        // sits at the end of the line before the wrap, and its steps start from that line.
        let (x, from) = match (affinity == CaretAffinity::Upstream).then(|| wrap_line(&l, byte)).flatten().and_then(|i| l.lines.get(i)) {
            Some(ln) => (ln.x1, chars_before(&text, ln.range.start)),
            None => (l.caret(byte).0, offset),
        };
        let at = (0..lines.unsigned_abs()).fold(from, |at, _| photocraft_text::line_step(&l, &text, at, x, lines.signum()));
        (at, CaretAffinity::Downstream)
    }

    fn line_edge(&mut self, offset: usize, affinity: CaretAffinity, end: bool) -> (usize, CaretAffinity) {
        let Some((l, _, text)) = layout(self.app, self.layer) else { return (offset, affinity) };
        // An upstream caret at a soft wrap belongs to the line ending there.
        let from = match (affinity == CaretAffinity::Upstream).then(|| wrap_line(&l, byte_of(&text, offset))).flatten().and_then(|i| l.lines.get(i)) {
            Some(ln) => chars_before(&text, ln.range.start),
            None => offset,
        };
        let at = photocraft_text::line_edge(&l, &text, from, end);
        // The end of a soft-wrapped line is also the next line's start: the caret stays on the line it went to the end of.
        let side = if end && wrap_line(&l, byte_of(&text, at)).is_some() { CaretAffinity::Upstream } else { CaretAffinity::Downstream };
        (at, side)
    }

    fn vertical(&self) -> bool {
        is_vertical(self.app, self.layer)
    }

    fn caret_stop(&mut self, offset: usize, stop: CaretStop, forward: bool) -> Option<usize> {
        if !forward || stop != CaretStop::Word || self.vertical() || self.app.ctx().os() == egui::os::OperatingSystem::Mac {
            return None;
        }
        next_word_start(self.text(), offset)
    }

    fn style_key(&mut self, key: StyleKey, selection: TextSelection) -> bool {
        // The formatting functions read their range from the session's selection.
        if let Some(ed) = self.app.ui.text_edit.as_mut() {
            ed.caret = selection.caret;
            ed.anchor = selection.anchor;
        }
        match key {
            StyleKey::Toggle(which) => toggle_char_style(self.app, which),
            StyleKey::Hyphenate => toggle_hyphenate(self.app),
            StyleKey::Leading(v) => {
                let by = self.point_metric_step(selection, v, uniform_leading);
                step_char_metric(self.app, "leadingBy", by);
            }
            StyleKey::BaselineShift(v) => {
                let by = self.point_metric_step(selection, v, uniform_baseline_shift);
                step_char_metric(self.app, "baselineShiftBy", by);
            }
            StyleKey::Tracking(v) => step_char_metric(self.app, "trackingBy", v),
            StyleKey::Kern(v) => kern_pair(self.app, self.layer, selection.caret, v),
            _ => return false,
        }
        true
    }
}

/// Typed `s` over the session's selection, as the editor's typing does: the caret ends after the new text.
#[cfg(test)]
pub(crate) fn type_text(app: &mut PhotocraftApp, s: &str) {
    let Some((layer, caret)) = app.ui.text_edit.as_ref().map(|ed| (LayerId(ed.layer), ed.caret.min(ed.anchor))) else { return };
    let range = super::selected_range(app).map_or(caret..caret, |[a, b]| a..b);
    if range.is_empty() && s.is_empty() {
        return;
    }
    LayerHost::new(app, layer).replace(range, s, EditKind::Typed);
}

#[cfg(test)]
#[path = "leading_baseline_step_tests.rs"]
mod leading_baseline_step_tests;

#[cfg(all(test, not(target_os = "macos")))]
#[path = "ctrl_right_word_tests.rs"]
mod ctrl_right_word_tests;
