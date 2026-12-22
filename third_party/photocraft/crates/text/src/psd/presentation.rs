//! Project the shared layout into editable Photoshop text on the export copy.

use std::{
    borrow::Cow,
    collections::{BTreeSet, HashMap},
};

use parley::FontData;
use photocraft_doc::{
    TextLayer,
    text::{CharStyle, ParagraphRun, TextRun, TextShape},
};
use photocraft_geom::Affine;
use skrifa::{FontRef, MetadataProvider, instance::Size, string::StringId};

use crate::{
    FontDb, TextLayout,
    comic::{self, GroupKind, Groups, LinearFamily, SourceOffsets},
    layout::{Layouter, glyph_scale, shaping_scale, split_paragraphs, variation_axes},
    mojikumi::Class,
    vertical::{VerticalForm, has_alternate, sideways_baseline},
};

use super::build::{alignment_fraction, japanese_style_ranges, paragraph_uses_mojikumi};

struct Piece<'a> {
    len: usize,
    style: Cow<'a, CharStyle>,
    japanese: bool,
    vertical_advance: bool,
    spacing: SpacingMark,
}

impl Piece<'_> {
    fn adjust_advance(&mut self, points: f32) {
        if points != 0.0 && self.style.size_pt > 0.0 {
            // Adobe measures Tracking in the horizontal-scale em, including rotated runs.
            let em = self.style.size_pt * glyph_scale(self.style.horizontal_scale);
            self.style.to_mut().tracking += points * 1000.0 / em;
        }
    }
}

#[derive(Clone, Copy)]
struct SpacingMark {
    source: char,
    display: char,
    em: f32,
    ideographic: bool,
}

impl SpacingMark {
    fn class(self, ch: char) -> Class {
        if self.ideographic { Class::EastAsian } else { Class::of(ch).0 }
    }

    /// Preserve the source gap when a projected glyph changes the script boundary Photoshop sees.
    fn spacing_delta(self, next: Self, left_japanese: bool, right_japanese: bool) -> f32 {
        if self.source == self.display && next.source == next.display {
            return 0.0;
        }
        let left = self.class(self.source);
        let right = next.class(next.source);
        let source = if left == Class::EastAsian && left_japanese || right == Class::EastAsian && right_japanese {
            left.between_scripts(right, self.em, next.em).unwrap_or(0.0)
        } else {
            0.0
        };
        let projected = self.class(self.display).between_scripts(next.class(next.display), self.em, next.em).unwrap_or(0.0);
        source - projected
    }
}

fn append_previous(previous: Option<Piece<'_>>, runs: &mut Vec<TextRun>, japanese: &mut Vec<bool>) {
    let Some(piece) = previous else { return };
    if let Some(run) = runs.last_mut().filter(|r| r.style == *piece.style && japanese.last() == Some(&piece.japanese)) {
        run.len += piece.len;
    } else {
        runs.push(TextRun { len: piece.len, style: piece.style.into_owned() });
        japanese.push(piece.japanese);
    }
}

#[derive(Clone, Copy)]
struct SidewaysSpelling {
    source: char,
    mark: char,
    along: f32,
    across: f32,
    advance: f32,
    leading: f32,
    baseline_shift_em: f32,
}

impl SidewaysSpelling {
    fn apply(self, style: &mut CharStyle, previous: Option<&mut Piece<'_>>, at: usize, paragraph_start: bool, indents: &mut Vec<(usize, f32)>) {
        let along = glyph_scale(style.vertical_scale);
        style.vertical_scale = along * self.along;
        style.horizontal_scale = glyph_scale(style.horizontal_scale) * self.across;
        style.baseline_shift_pt += self.baseline_shift_em * style.horizontal_scale * style.size_pt;
        let scale = glyph_scale(style.horizontal_scale);
        style.tracking = (style.tracking * along + self.advance * 1000.0) / scale;
        if self.leading == 0.0 {
            return;
        }
        // Compensate a leading bearing on the preceding glyph or the paragraph indent.
        let points = self.leading * style.size_pt;
        if let Some(last) = previous.filter(|last| last.vertical_advance && last.style.size_pt > 0.0) {
            last.adjust_advance(points);
        } else if paragraph_start {
            indents.push((at, points));
        } else {
            return;
        }
        style.tracking -= self.leading * 1000.0 / scale;
    }
}

/// Project a centred comic stroke onto Photoshop's rotated Roman baseline. Resolve OpenType
/// substitutions before matching the scale, advance and leading bearing of the editable glyph.
fn sideways_spelling(ch: char, face: &FontData, style: &CharStyle, japanese: bool, fonts: &mut FontDb, shaper: &mut Layouter) -> Option<SidewaysSpelling> {
    let family = comic::linear_family(ch)?;
    // These aliases use the Roman stream in Photoshop. A face may share their outlines
    // with the CJK entry even if the original code point would be upright on reflow.
    let candidates: &[char] = match family {
        LinearFamily::Waves => &['∼', '~'],
        LinearFamily::Dashes => &['–', '‒', '-'],
        LinearFamily::Dots => return None,
    };
    let original = comic::local_mark(Some(face), ch, true);
    let language = style.language.as_deref();
    let font = FontRef::from_index(face.data.as_ref(), face.index).ok()?;
    let map = font.charmap();
    let nominal = map.map(original)?;
    let sideways = |mark| VerticalForm::of(mark, japanese, Some(face), language) == VerticalForm::Sideways;
    let alternate = has_alternate(&font, nominal, original, language, false);
    let already_sideways = sideways(original) && !alternate;
    if !already_sideways && (candidates.contains(&original) || (family == LinearFamily::Dashes && alternate)) {
        return None;
    }
    let aliases = candidates.iter().copied().filter(|&mark| family == LinearFamily::Waves || sideways(mark));
    let location = font.axes().location(variation_axes(style));
    let metrics = font.glyph_metrics(Size::new(1.0), location.coords());
    let id = shaper.sideways_glyph(fonts, face, style, original)?;
    let a = metrics.bounds(id)?;
    let line = font.metrics(Size::new(1.0), location.coords());
    let baseline = sideways_baseline(face, 1.0, (line.ascent + line.descent) * 0.5);
    let mut projected = |mark| {
        let glyph = if mark == original { id } else { shaper.sideways_glyph(fonts, face, style, mark)? };
        let b = metrics.bounds(glyph)?;
        let baseline_shift_em = baseline - (b.y_min + b.y_max) * 0.5;
        if glyph == id {
            return Some(SidewaysSpelling { source: original, mark, along: 1.0, across: 1.0, advance: 0.0, leading: 0.0, baseline_shift_em });
        }
        let along = (a.x_max - a.x_min) / (b.x_max - b.x_min);
        let across = (a.y_max - a.y_min) / (b.y_max - b.y_min);
        if !(0.25..=4.0).contains(&along) || !(0.25..=4.0).contains(&across) {
            return None;
        }
        let scale = glyph_scale(style.vertical_scale);
        let advance = (metrics.advance_width(id)? - along * metrics.advance_width(glyph)?) * scale;
        let leading = (a.x_min - along * b.x_min) * scale;
        Some(SidewaysSpelling { source: original, mark, along, across, advance, leading, baseline_shift_em })
    };
    if already_sideways {
        projected(original)
    } else if let Some(alias) = aliases.clone().find(|&mark| map.map(mark) == Some(nominal)) {
        projected(alias)
    } else if family == LinearFamily::Waves {
        aliases.rev().find_map(projected)
    } else {
        // A narrow outline can still have a wide advance. Prefer the spelling that
        // fits with the smallest adjustment to spacing and its leading bearing.
        aliases.filter_map(projected).min_by(|a, b| (a.advance.abs() + a.leading.abs()).total_cmp(&(b.advance.abs() + b.leading.abs())))
    }
}

/// An editable spelling can introduce a ligature between separate source glyphs.
/// In that case keep the source boundaries throughout the span so a different pair cannot form.
fn sideways_boundaries(source: &str, display: &str, style: &CharStyle, fonts: &mut FontDb, shaper: &mut Layouter) -> Vec<usize> {
    if source == display {
        return Vec::new();
    }
    let display_joined = shaper.sideways_ligature_continuations(fonts, style, display);
    if display_joined.is_empty() {
        return Vec::new();
    }
    let source_joined = shaper.sideways_ligature_continuations(fonts, style, source);
    let boundaries = source.char_indices().zip(display.char_indices()).skip(1).filter(|&((offset, _), _)| source_joined.binary_search(&offset).is_err());
    if boundaries.clone().any(|(_, (offset, _))| display_joined.binary_search(&offset).is_ok()) {
        boundaries.map(|((offset, _), _)| offset).collect()
    } else {
        Vec::new()
    }
}

#[derive(Clone, Copy, Default, PartialEq)]
struct LineStyle {
    leading_pt: Option<f32>,
    baseline_shift_pt: f32,
}

impl LineStyle {
    fn project<'a>(self, original: &'a CharStyle, face: Option<String>, cell: Option<&comic::CellAdjustment>, px_per_pt: f32) -> Cow<'a, CharStyle> {
        let mut style = Cow::Borrowed(original);
        if let Some(name) = face {
            style.to_mut().postscript_name = Some(name);
        }
        if let Some(leading) = self.leading_pt.filter(|&value| original.leading_pt != Some(value)) {
            style.to_mut().leading_pt = Some(leading);
        }
        if self.baseline_shift_pt != 0.0 {
            style.to_mut().baseline_shift_pt += self.baseline_shift_pt;
        }
        if let Some(cell) = cell {
            style.to_mut().horizontal_scale = glyph_scale(original.horizontal_scale) * cell.scale;
            style.to_mut().baseline_shift_pt += cell.shift / px_per_pt;
        }
        style
    }
}

fn line_style_changes(layout: &TextLayout, breaks: &BTreeSet<usize>) -> Vec<(usize, LineStyle)> {
    let mut changes = Vec::new();
    let mut breaks = breaks.iter().peekable();
    let mut inserted = 0;
    let mut previous = LineStyle::default();
    let mut baseline_shift_pt = 0.0;
    for (i, line) in layout.lines.iter().enumerate() {
        while breaks.next_if(|&&at| at <= line.range.start).is_some() {
            inserted += 1;
        }
        let desired = if layout.vertical {
            // Photoshop measures vertical leading from the preceding column's right edge.
            layout.lines.get(i + 1).map(|next| next.baseline_step - (next.nominal_size - line.nominal_size) * 0.5)
        } else {
            // Horizontal leading belongs to the destination line and follows its baseline.
            (i != 0).then_some(line.baseline_step)
        };
        // Photoshop also floors very small vertical leading based on the nominal column size.
        // Use an explicit value above that floor and carry the remainder as a baseline shift.
        let minimum = if layout.vertical { (line.nominal_size * 0.2).max(0.01) } else { 0.01 };
        let exact = desired.filter(|step| step.is_finite() && (*step < minimum || (step - line.nominal_leading).abs() > 0.01));
        let leading_px = exact.map(|value| value.max(minimum));
        let leading_pt = leading_px.map(|value| value / layout.px_per_pt);
        let remainder = leading_px.zip(exact).map_or(0.0, |(applied, requested)| (applied - requested) / layout.px_per_pt);
        if !layout.vertical {
            baseline_shift_pt += remainder;
        }
        let style = LineStyle { leading_pt, baseline_shift_pt };
        if style != previous {
            changes.push((line.range.start + inserted, style));
            previous = style;
        }
        if layout.vertical {
            baseline_shift_pt += remainder;
        }
    }
    changes
}

/// A missing glyph can be shaped with a different font than the one named in the run.
/// Tell the PSD composer which face drew it. Keep missing families and shaped clusters
/// intact rather than turning substitutions, ligatures or alternate forms into font edits.
fn fallback_faces(source: &str, layout: &TextLayout, fonts: &mut FontDb, breaks: &BTreeSet<usize>) -> HashMap<usize, String> {
    let mut pairs = HashMap::new();
    let mut names = HashMap::new();
    let breaks: Vec<_> = breaks.iter().copied().collect();
    for (glyph, span) in layout.glyphs.iter().zip(&layout.glyph_ranges) {
        if glyph.id == 0 || span.is_empty() {
            continue;
        }
        let pair = pairs.entry((glyph.style, glyph.face)).or_insert_with(|| {
            let style = layout.styles.get(glyph.style as usize)?;
            if !fonts.has_family(&style.font_family) {
                return None;
            }
            let requested = fonts.selected_face(&style.font_family, style.weight, style.italic)?;
            let used = &layout.faces.get(glyph.face as usize)?.font;
            if (used.data.id(), used.index) == (requested.data.id(), requested.index) {
                return None;
            }
            let face = FontRef::from_index(used.data.as_ref(), used.index).ok()?;
            let name = face.localized_strings(StringId::POSTSCRIPT_NAME).english_or_first()?.to_string();
            Some((requested, name))
        });
        let Some((requested, name)) = pair else { continue };
        let at = span.start + breaks.partition_point(|&offset| offset <= span.start);
        if let Some(ch) = source.get(at..).and_then(|s| s.chars().next())
            && ch.len_utf8() == span.len()
            && let Ok(face) = FontRef::from_index(requested.data.as_ref(), requested.index)
            && face.charmap().map(ch).is_none_or(|id| id.to_u32() == 0)
        {
            names.insert(at, name.clone());
        }
    }
    names
}

pub(super) fn apply(layer: &mut TextLayer, layout: &TextLayout, fonts: &mut FontDb, groups: &mut Groups, breaks: &BTreeSet<usize>) -> Option<Vec<bool>> {
    let source = &layer.text;
    let vertical = layout.vertical;
    let line_styles = line_style_changes(layout, breaks);
    let reserve = line_styles.last().map_or(0.0, |(_, style)| style.baseline_shift_pt * layout.px_per_pt);
    let mut line_styles = line_styles.into_iter().peekable();
    let mut line_style = LineStyle::default();
    let can_substitute = |ch| (vertical && comic::compound(ch).is_some()) || !comic::equivalent_marks(ch, vertical).is_empty();
    let mut fallbacks = fallback_faces(source, layout, fonts, breaks);
    let tracked = matches!(layer.shape, TextShape::Point | TextShape::Box { .. }) && layout.styles.iter().any(|s| s.tracking != 0.0);
    if !tracked && fallbacks.is_empty() && line_styles.peek().is_none() && groups.is_empty() && !source.chars().any(can_substitute) {
        return None;
    }

    let original_runs = layer.char_runs();
    let paragraph_ranges = split_paragraphs(source);
    let mut paragraph_ranges_at = paragraph_ranges.iter().peekable();
    let japanese_ranges = japanese_style_ranges(&original_runs, &layout.japanese_styles);
    let mut mojikumi = false;
    let mut first_indents = Vec::new();
    let mut end_spacing = Vec::new();
    let mut text = String::with_capacity(source.len());
    let mut runs = Vec::new();
    let mut japanese = Vec::new();
    let mut offsets = SourceOffsets::new(0);
    let mut previous: Option<Piece<'_>> = None;
    let mut previous_cross = false;
    let mut chars = source.char_indices().peekable();
    let mut index = 0;
    let mut run_start = 0;
    let mut run_end = original_runs.first()?.len;
    let mut face = None;
    let mut face_index = None;
    let mut shaper = None;
    let mut spellings = HashMap::new();
    let mut linear_boundaries = Vec::new();
    let mut changed = tracked;
    while let Some((at, ch)) = chars.next() {
        while let Some(range) = paragraph_ranges_at.next_if(|range| range.start <= at) {
            mojikumi = paragraph_uses_mojikumi(&japanese_ranges, range.start, range.end);
            if tracked {
                end_spacing.push(0.0);
            }
        }
        while at >= run_end && index + 1 < original_runs.len() {
            run_start = run_end;
            index += 1;
            run_end += original_runs[index].len;
        }
        let group = groups.at(at);
        let original = &original_runs[index].style;
        let resolved = layout.styles.get(index).unwrap_or(original);
        if let Some(tail) = end_spacing.last_mut()
            && !ch.is_whitespace()
        {
            *tail = resolved.tracking * resolved.size_pt * shaping_scale(resolved, vertical) / 1000.0;
        }
        while let Some((_, style)) = line_styles.next_if(|&(start, _)| start <= at) {
            line_style = style;
        }
        let cell = group.and_then(|g| layout.comic_cells.get(&g.source));
        let mut style = line_style.project(original, fallbacks.remove(&at), cell, layout.px_per_pt);
        changed |= matches!(style, Cow::Owned(_));
        let mut start = text.len();
        let mut end = at + ch.len_utf8();
        if (group.is_some() || can_substitute(ch)) && face_index != Some(index) {
            face = fonts.selected_face(&resolved.font_family, resolved.weight, resolved.italic);
            face_index = Some(index);
            spellings.clear();
        }
        let japanese_style = layout.japanese_styles.get(index).copied().unwrap_or(false);
        let spelling = if let Some(group) = group.filter(|g| g.kind == GroupKind::Linear)
            && let Some(face) = &face
        {
            let shaper = shaper.get_or_insert_with(Layouter::new);
            let mut project = |mark| *spellings.entry(mark).or_insert_with(|| sideways_spelling(mark, face, resolved, japanese_style, fonts, shaper));
            let current = project(ch);
            if at == group.range.start.max(run_start) {
                let span = &source[at..group.range.end.min(run_end)];
                let display: String = span.chars().map(|mark| project(mark).map_or(mark, |spelling| spelling.mark)).collect();
                linear_boundaries = sideways_boundaries(span, &display, resolved, fonts, shaper).into_iter().map(|offset| offset + at).collect();
            }
            current
        } else {
            None
        };
        if let Some(spelling) = spelling {
            let paragraph_start = matches!(layer.shape, TextShape::Box { .. }) && (text.is_empty() || text.ends_with(['\r', '\n']));
            spelling.apply(style.to_mut(), previous.as_mut(), at, paragraph_start, &mut first_indents);
            text.push(spelling.mark);
            changed |= spelling.mark != ch || *style != *original;
        } else if let Some(after) = comic::push_display_mark(&mut text, (at, ch), &mut chars, groups, face.as_ref(), vertical, |n| n < run_end) {
            end = after;
            changed = true;
        } else {
            text.push(ch);
        }
        let display = text[start..].chars().next().unwrap_or(ch);
        let upright = group.is_some_and(|g| g.kind == GroupKind::Upright);
        let spacing = SpacingMark {
            source: spelling.map_or(display, |spelling| spelling.source),
            display,
            em: original.size_pt * glyph_scale(original.vertical_scale),
            ideographic: upright,
        };
        let mut join_cell_to_run = false;
        if mojikumi && let Some(last) = previous.as_mut() {
            let delta = last.spacing.spacing_delta(spacing, last.japanese, japanese_style);
            if last.vertical_advance {
                last.adjust_advance(delta);
                changed |= delta != 0.0;
            } else {
                // Tracking in a tate-chu-yoko cell affects its contents, not the next rotated run.
                join_cell_to_run = previous_cross && delta < 0.0;
            }
        }
        let cross = group.is_some_and(|g| upright && (g.cross || comic::takes_cross_baseline(&text[start..])));
        let next_cell = previous_cross && cross && group.is_some_and(|g| g.range.start == at);
        let separator = if join_cell_to_run {
            Some('\u{2060}') // Keep the cell and the replacement adjacent without mixed-script spacing.
        } else if next_cell || linear_boundaries.binary_search(&at).is_ok() {
            Some('\u{200C}') // Preserve separate glyphs when Adobe reshapes the editable text.
        } else {
            None
        };
        let mut len = text.len() - start;
        if let Some(separator) = separator {
            text.insert(start, separator);
            let after = start + separator.len_utf8();
            if join_cell_to_run {
                len += separator.len_utf8();
            } else if let Some(last) = &mut previous {
                last.len += separator.len_utf8();
            }
            offsets.record(at..at, start..after);
            start = after;
            changed = true;
        }
        if text.len() - start != end - at {
            offsets.record(at..end, start..text.len());
        }
        if text.len() == start {
            continue;
        }
        append_previous(previous.take(), &mut runs, &mut japanese);
        previous = Some(Piece {
            len,
            style,
            japanese: japanese_style,
            spacing,
            vertical_advance: !upright && !matches!(ch, '\r' | '\n' | '\u{3}' | '\u{200C}' | '\u{2060}'),
        });
        previous_cross = cross;
    }
    if !changed {
        return None;
    }
    append_previous(previous, &mut runs, &mut japanese);
    let mut styles = layer.paragraph_runs().into_iter();
    let mut paragraph = styles.next()?;
    let mut style_end = paragraph.len;
    let mut indents = first_indents.into_iter().peekable();
    let mut end_spacing = end_spacing.into_iter();
    layer.paragraphs = paragraph_ranges
        .into_iter()
        .map(|range| {
            while range.start >= style_end
                && let Some(next) = styles.next()
            {
                style_end += next.len;
                paragraph = next;
            }
            let mut style = paragraph.style.clone();
            if let Some((_, indent)) = indents.next_if(|&(start, _)| start == range.start) {
                style.first_line_indent_pt += indent;
            }
            // Photoshop omits the final advance from tracking. Reserve it at the far edge
            // of a box, or move the line relative to its anchor for unbounded point type.
            if let Some(tail) = end_spacing.next() {
                if matches!(layer.shape, TextShape::Point) {
                    style.first_line_indent_pt -= alignment_fraction(style.align) * tail;
                } else {
                    style.end_indent_pt += tail;
                }
            }
            ParagraphRun { len: offsets.display(range.end) - offsets.display(range.start), style }
        })
        .collect();
    layer.text = text;
    layer.runs = runs;
    if reserve > 0.0
        && let TextShape::Box { width, height, .. } = &mut layer.shape
    {
        // Keep the first edge fixed while the native composer fits the larger leading.
        if vertical {
            *width += reserve;
            layer.transform = layer.transform.mul(&Affine::translate(-f64::from(reserve), 0.0));
        } else {
            *height += reserve;
        }
    }
    groups.spans.retain_mut(|span| {
        span.range = offsets.display(span.range.start)..offsets.display_end(span.range.end);
        span.cross |= span.kind == GroupKind::Upright && comic::takes_cross_baseline(layer.text.get(span.range.clone()).unwrap_or_default());
        !span.range.is_empty()
    });
    Some(japanese)
}
