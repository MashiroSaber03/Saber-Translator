//! Vertical comic composition. The display glyphs and cells never replace the source text.

use std::{collections::BTreeSet, iter::Peekable, ops::Range};

use icu_properties::{CodePointMapData, props::EastAsianWidth};
use parley::FontData;
use photocraft_doc::text::{TextRun, VerticalTextMode, is_vertical_roman};
use skrifa::{FontRef, MetadataProvider};

use crate::layout::{GlyphOrient, TextLayout, glyph_scale};
use crate::mojikumi::{self, Class};
use crate::vertical::VerticalMetrics;

fn emphasis(ch: char) -> bool {
    matches!(ch, '!' | '?' | '！' | '？' | '¡' | '¿' | '؟' | '﹖' | '﹗' | '︕' | '︖' | 'ǃ' | '❕' | '❗' | '❢' | '❣' | '‽')
}

fn joins_cell(ch: char) -> bool {
    matches!(ch, '!' | '?' | '！' | '？')
}

pub(crate) fn compound(ch: char) -> Option<&'static str> {
    match ch {
        '‼' => Some("!!"),
        '⁉' => Some("!?"),
        '⁈' => Some("?!"),
        '⁇' => Some("??"),
        _ => None,
    }
}

pub(crate) fn is_wave(ch: char) -> bool {
    matches!(ch, '~' | '～' | '〜' | '〰' | '∼')
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum LinearFamily {
    Dots,
    Dashes,
    Waves,
}

pub(crate) fn linear_family(ch: char) -> Option<LinearFamily> {
    match ch {
        '.' | '…' | '⋯' => Some(LinearFamily::Dots),
        '-' | '‐' | '‑' | '‒' | '–' | '—' | '―' | '─' | '−' | '－' => Some(LinearFamily::Dashes),
        _ if is_wave(ch) => Some(LinearFamily::Waves),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GroupKind {
    Upright,
    Stacked,
    /// Center ink across the column without changing spacing or orientation.
    Centered,
    Linear,
    Sideways,
}

#[derive(Clone, Debug)]
pub(crate) struct Group {
    pub(crate) range: Range<usize>,
    pub(crate) source: usize,
    pub(crate) kind: GroupKind,
    pub(crate) cross: bool,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Groups {
    pub(crate) spans: Vec<Group>,
    tags: Vec<Range<usize>>,
}

fn short_word_char(ch: char) -> bool {
    is_vertical_roman(ch) || matches!(ch, '_' | '-')
}

pub(crate) fn takes_cross_baseline(text: &str) -> bool {
    let mut chars = text.chars();
    chars.next().is_some_and(|ch| {
        chars.next().is_some() || !matches!(CodePointMapData::<EastAsianWidth>::new().get(ch), EastAsianWidth::Fullwidth | EastAsianWidth::Wide)
    })
}

impl Groups {
    pub(crate) fn is_empty(&self) -> bool {
        self.spans.is_empty() && self.tags.is_empty()
    }

    pub(crate) fn for_text(text: &str, vertical: bool, runs: &[TextRun]) -> Self {
        // Callers without a measured layout use the conventional two-mark cells.
        Self::with_emphasis_cells(text, vertical, runs, |marks, start| {
            marks.char_indices().step_by(2).skip(1).map(|(at, _)| start + at).chain(std::iter::once(start + marks.len())).collect()
        })
    }

    pub(crate) fn with_emphasis_cells(text: &str, vertical: bool, runs: &[TextRun], mut fit: impl FnMut(&str, usize) -> Vec<usize>) -> Self {
        let mut groups = Self::default();
        if !vertical {
            return groups;
        }
        let mut plain = 0;
        for (at, _) in text.match_indices('<') {
            if at < plain {
                continue;
            }
            let Some(tag) = text.get(at..at + 3) else {
                continue;
            };
            let horizontal = tag.eq_ignore_ascii_case("<H>");
            if !horizontal && !tag.eq_ignore_ascii_case("<E>") {
                continue;
            }
            let rest = &text[at + 3..];
            let close = if horizontal { b"</H>" } else { b"</E>" };
            let end = rest.find(['\r', '\n', '\u{3}', '<']).unwrap_or(rest.len());
            if !rest.as_bytes().get(end..end + 4).is_some_and(|s| s.eq_ignore_ascii_case(close)) {
                continue;
            }
            groups.scan(&text[plain..at], plain, &mut fit);
            let body = at + 3..at + 3 + end;
            groups.tags.extend([at..body.start, body.end..body.end + 4]);
            plain = body.end + 4;
            if !body.is_empty() {
                let upright = horizontal && rest[..end].chars().count() <= 2;
                let kind = if upright {
                    GroupKind::Upright
                } else if horizontal {
                    GroupKind::Sideways
                } else {
                    GroupKind::Linear
                };
                groups.push(body, kind, upright);
            }
        }
        groups.scan(&text[plain..], plain, &mut fit);
        groups.apply_roman_modes(text, runs);
        groups
    }

    fn apply_roman_modes(&mut self, text: &str, runs: &[TextRun]) {
        let mut overrides: Vec<Group> = Vec::new();
        let mut start = 0;
        for run in runs {
            let end = start + run.len;
            let kind = match run.style.vertical_orientation {
                Some(VerticalTextMode::Combined) => Some(GroupKind::Upright),
                Some(VerticalTextMode::Upright) => Some(GroupKind::Stacked),
                None if run.style.rotate_roman => Some(GroupKind::Sideways),
                None => None,
            };
            if let Some(kind) = kind {
                for (offset, ch) in text[start..end].char_indices() {
                    let at = start + offset;
                    if !is_vertical_roman(ch) || range_at(&self.tags, at).is_some() {
                        continue;
                    }
                    let next = at + ch.len_utf8();
                    if let Some(group) = overrides.last_mut().filter(|g| g.kind == kind && g.range.end == at) {
                        group.range.end = next;
                    } else {
                        overrides.push(Group { range: at..next, source: at, kind, cross: kind == GroupKind::Upright });
                    }
                }
            }
            start = end;
        }
        if overrides.is_empty() {
            return;
        }
        // A manual group replaces any automatic cell it touches. Scan first so the
        // ends of an unselected long word do not become new automatic two-letter cells.
        self.spans.retain(|group| {
            let next = overrides.partition_point(|g| g.range.end <= group.range.start);
            overrides.get(next).is_none_or(|g| g.range.start >= group.range.end)
        });
        self.spans.extend(overrides);
        self.spans.sort_unstable_by_key(|group| group.range.start);
    }

    pub(crate) fn at(&self, at: usize) -> Option<&Group> {
        let i = self.spans.partition_point(|group| group.range.end <= at);
        self.spans.get(i).filter(|group| group.range.contains(&at))
    }

    pub(crate) fn within(&self, range: Range<usize>) -> &[Group] {
        let start = self.spans.partition_point(|group| group.range.start < range.start);
        let end = self.spans.partition_point(|group| group.range.end <= range.end);
        self.spans.get(start..end).unwrap_or_default()
    }

    pub(crate) fn insert_breaks(&mut self, breaks: &BTreeSet<usize>) {
        for range in self.spans.iter_mut().map(|group| &mut group.range).chain(self.tags.iter_mut()) {
            range.start += breaks.range(..=range.start).count();
            range.end += breaks.range(..range.end).count();
        }
    }

    fn push(&mut self, range: Range<usize>, kind: GroupKind, cross: bool) {
        self.spans.push(Group { source: range.start, range, kind, cross });
    }

    // A single stroke keeps the font's vertical form. Consecutive strokes share
    // the rotated horizontal baseline so they join. A lone period is a stop.
    fn push_linear(&mut self, range: Range<usize>, first: char) {
        if range.len() > first.len_utf8() {
            self.push(range, GroupKind::Linear, false);
        } else if first != '.' {
            self.push(range, GroupKind::Centered, false);
        }
    }

    fn scan(&mut self, text: &str, base: usize, fit: &mut impl FnMut(&str, usize) -> Vec<usize>) {
        let mut chars = text.char_indices().peekable();
        while let Some((at, ch)) = chars.next() {
            let mut end = at + ch.len_utf8();
            if joins_cell(ch) {
                while let Some((next, c)) = chars.next_if(|(_, c)| joins_cell(*c)) {
                    end = next + c.len_utf8();
                }
                let mut start = base + at;
                if end - at == ch.len_utf8() {
                    self.push(start..base + end, GroupKind::Upright, ch.is_ascii());
                } else {
                    for stop in fit(&text[at..end], start) {
                        let cross = takes_cross_baseline(&text[start - base..stop - base]);
                        self.push(start..stop, GroupKind::Upright, cross);
                        start = stop;
                    }
                }
            } else if emphasis(ch) || compound(ch).is_some() {
                let cross = compound(ch).is_some() || takes_cross_baseline(&text[at..end]);
                self.push(base + at..base + end, GroupKind::Upright, cross);
            } else if matches!(ch, '：' | '；' | '﹕' | '﹔' | '︓' | '︔' | '︰' | '·' | '・' | '･' | '‥' | '︙') {
                self.push(base + at..base + end, GroupKind::Centered, false);
            } else if short_word_char(ch) {
                let mut count = 1usize;
                while let Some((next, c)) = chars.next_if(|(_, c)| short_word_char(*c)) {
                    end = next + c.len_utf8();
                }
                count += text[at + ch.len_utf8()..end].chars().count();
                // The legacy recognizer treated a Western phrase as one sideways
                // item. Its short words must not turn into separate upright cells.
                if let Some(rest) = text.get(end..) {
                    let after_space = rest.trim_start_matches([' ', '\t']);
                    if after_space.len() < rest.len() && after_space.starts_with(short_word_char) {
                        let mut phrase = after_space;
                        loop {
                            let rest = phrase.trim_start_matches(short_word_char);
                            let after_space = rest.trim_start_matches([' ', '\t']);
                            if after_space.len() == rest.len() || !after_space.starts_with(short_word_char) {
                                let last = text.len() - rest.len();
                                while chars.next_if(|&(i, _)| i < last).is_some() {}
                                break;
                            }
                            phrase = after_space;
                        }
                        continue;
                    }
                }
                if count == 2 {
                    self.push(base + at..base + end, GroupKind::Upright, true);
                } else if ch == '-' && text[at..end].chars().all(|c| c == '-') {
                    while let Some((next, c)) = chars.next_if(|(_, c)| linear_family(*c) == Some(LinearFamily::Dashes)) {
                        end = next + c.len_utf8();
                    }
                    self.push_linear(base + at..base + end, ch);
                }
            } else if let Some(family) = linear_family(ch) {
                while let Some((next, c)) = chars.next_if(|(_, c)| linear_family(*c) == Some(family)) {
                    end = next + c.len_utf8();
                }
                self.push_linear(base + at..base + end, ch);
            }
        }
    }
}

pub(crate) fn equivalent_marks(ch: char, vertical: bool) -> &'static str {
    match ch {
        '❕' | '❗' => "！!",
        _ if !vertical => "",
        '!' | '！' | '﹗' => "！!",
        '?' | '？' | '﹖' => "?？",
        '.' => "．",
        '．' => ".",
        ',' => "，",
        '，' => ",",
        ':' => "：",
        '：' => ":",
        ';' => "；",
        '；' => ";",
        '·' => "・",
        '・' => "·",
        '⋯' => "…",
        '…' => "⋯",
        '—' | '―' | '─' | '−' | '－' => "—–-",
        '～' | '〜' | '〰' => "～〜~",
        '(' => "（",
        '（' => "(",
        ')' => "）",
        '）' => ")",
        '[' => "［",
        '［' => "[",
        ']' => "］",
        '］' => "]",
        '{' => "｛",
        '｛' => "{",
        '}' => "｝",
        '｝' => "}",
        _ => "",
    }
}

/// Prefer an equivalent glyph in the requested face when the input mark is missing.
pub(crate) fn local_mark(face: Option<&FontData>, ch: char, vertical: bool) -> char {
    let equivalents = equivalent_marks(ch, vertical);
    if equivalents.is_empty() {
        return ch;
    }
    let Some(font) = face.and_then(|f| FontRef::from_index(f.data.as_ref(), f.index).ok()) else { return ch };
    let map = font.charmap();
    if map.map(ch).is_some() { ch } else { equivalents.chars().find(|&other| map.map(other).is_some()).unwrap_or(ch) }
}

/// Use the chosen face's ellipsis for two or three consecutive dots in the same style.
fn compact_dots(
    chars: &mut Peekable<impl Iterator<Item = (usize, char)>>,
    face: Option<&FontData>,
    same_style: impl Fn(usize) -> bool,
) -> Option<(char, usize)> {
    let is_dot = |&(at, ch): &(usize, char)| ch == '.' && same_style(at);
    if !chars.peek().is_some_and(is_dot) {
        return None;
    }
    let face = face?;
    let font = FontRef::from_index(face.data.as_ref(), face.index).ok()?;
    let mark = ['…', '⋯'].into_iter().find(|&ch| font.charmap().map(ch).is_some())?;
    let (second, _) = chars.next()?;
    let last = chars.next_if(is_dot).map_or(second, |(at, _)| at);
    Some((mark, last + 1))
}

/// Append the display spelling of a comic mark and return the consumed source end.
/// The editor and the editable PSD use this spelling with their own source offsets.
pub(crate) fn push_display_mark(
    output: &mut String,
    (at, ch): (usize, char),
    chars: &mut Peekable<impl Iterator<Item = (usize, char)>>,
    groups: &Groups,
    face: Option<&FontData>,
    vertical: bool,
    same_style: impl Fn(usize) -> bool,
) -> Option<usize> {
    if vertical {
        if let Some(tag) = range_at(&groups.tags, at).and_then(|i| groups.tags.get(i)) {
            while chars.next_if(|&(i, _)| i < tag.end).is_some() {}
            return Some(tag.end);
        }
        // These characters participate in font shaping and remain literal in editable PSDs.
        if joins_cell(ch) {
            return None;
        }
        if let Some(marks) = compound(ch) {
            output.extend(marks.chars().map(|mark| local_mark(face, mark, true)));
            return Some(at + ch.len_utf8());
        }
        if ch == '.'
            && let Some((mark, end)) = compact_dots(chars, face, same_style)
        {
            output.push(mark);
            return Some(end);
        }
    }
    let mark = local_mark(face, ch, vertical);
    if mark == ch {
        return None;
    }
    output.push(mark);
    Some(at + ch.len_utf8())
}

/// Offsets between the source and the temporary shaped paragraph. Shaping may use
/// a single ellipsis for several source characters or several glyphs for one mark.
pub(crate) struct SourceOffsets {
    prefix: usize,
    changes: Vec<(Range<usize>, Range<usize>)>,
}

impl SourceOffsets {
    pub(crate) fn new(prefix: usize) -> Self {
        Self { prefix, changes: Vec::new() }
    }

    pub(crate) fn record(&mut self, source: Range<usize>, display: Range<usize>) {
        self.changes.push((source, display));
    }

    pub(crate) fn display(&self, at: usize) -> usize {
        self.to_display(at, false)
    }

    /// An exclusive end stays before an inserted separator assigned to the next group.
    pub(crate) fn display_end(&self, at: usize) -> usize {
        self.to_display(at, true)
    }

    fn to_display(&self, at: usize, end: bool) -> usize {
        let i = self.changes.partition_point(|(source, _)| source.end < at || (source.end == at && (!end || !source.is_empty())));
        if let Some((_, display)) = self.changes.get(i).filter(|(source, _)| source.contains(&at)) {
            display.start
        } else {
            self.changes[..i].last().map_or(at + self.prefix, |(source, display)| display.end + at - source.end)
        }
    }

    pub(crate) fn source(&self, at: usize, end: bool) -> usize {
        let i = self.changes.partition_point(|(_, display)| display.end < at || (display.end == at && (!end || !display.is_empty())));
        if let Some((source, display)) = self.changes.get(i).filter(|(_, display)| display.contains(&at) || (end && display.is_empty() && display.start == at))
        {
            if end && at > display.start { source.end } else { source.start }
        } else {
            self.changes[..i].last().map_or(at.saturating_sub(self.prefix), |(source, display)| source.end + at - display.end)
        }
    }
}

pub(crate) fn range_at(ranges: &[Range<usize>], at: usize) -> Option<usize> {
    let i = ranges.partition_point(|r| r.end <= at);
    ranges.get(i).filter(|r| r.contains(&at)).map(|_| i)
}

pub(crate) struct Member {
    pub(crate) group: usize,
    pub(crate) glyph: usize,
    pub(crate) clusters: Range<usize>,
    pub(crate) offset: f32,
    pub(crate) advance: f32,
    pub(crate) spacing: f32,
}

fn cell_script_gap(layout: &TextLayout, text: &str, left: &Member, right: &Member) -> f32 {
    let class = |cluster: usize| text.get(layout.clusters[cluster].range.clone()).and_then(|s| s.chars().next()).map_or(Class::Other, Class::in_tate_chu_yoko);
    let (a, b) = (class(left.clusters.end - 1), class(right.clusters.start));
    let Some(gap_em) = a.between_scripts(b, 1.0, 1.0) else {
        return 0.0;
    };
    let cjk = if a == Class::EastAsian { left } else { right };
    let glyph = &layout.glyphs[cjk.glyph];
    if !layout.japanese_styles.get(glyph.style as usize).copied().unwrap_or(false) {
        return 0.0;
    }
    let face = &layout.faces[glyph.face as usize];
    // Photoshop applies this spacing to glyphs from a Japanese face within a Mojikumi paragraph.
    if !mojikumi::uses_japanese_spacing(None, Some(&face.font)) {
        return 0.0;
    }
    let em = face.size_px * glyph_scale(layout.styles[glyph.style as usize].vertical_scale);
    gap_em * em
}

/// Transform relative to the advance-based origin used by editable PSD cells.
#[derive(Clone, Debug)]
pub(crate) struct CellAdjustment {
    pub scale: f32,
    pub shift: f32,
}

/// Place the shaped glyphs within the same cell that the line breaker measured.
pub(crate) fn place_cells(layout: &mut TextLayout, text: &str, members: &[Member], baseline: f32, comic_frame: bool) {
    for group in members.chunk_by(|a, b| a.group == b.group) {
        let mut top = f32::INFINITY;
        let mut bottom = f32::NEG_INFINITY;
        let mut size = 0.0f32;
        let mut origin = 0.0f32;
        let mut advance = 0.0f32;
        let mut spacing = 0.0f32;
        let mut script_gap = 0.0f32;
        let mut left = f32::INFINITY;
        let mut right = f32::NEG_INFINITY;
        let mut source = usize::MAX;
        let mut ink = Vec::with_capacity(group.len());
        for (i, member) in group.iter().enumerate() {
            let clusters = &layout.clusters[member.clusters.clone()];
            let glyph = &layout.glyphs[member.glyph];
            let face = &layout.faces[glyph.face as usize];
            let style = &layout.styles[glyph.style as usize];
            let em = face.size_px * glyph_scale(style.horizontal_scale);
            let vertical_em = face.size_px * glyph_scale(style.vertical_scale);
            let [l, t, r, b] = crate::render::local_glyph_bounds(layout, glyph, GlyphOrient::Upright).unwrap_or([0.0, 0.0, em * 0.5, 0.0]);
            let down = VerticalMetrics::new(&face.font, &face.coords, vertical_em, style).map_or(vertical_em * 0.88, |m| {
                // A horizontal glyph with zero vertical advance has no cell origin.
                if comic_frame && m.advance(glyph.id) == 0.0 { (vertical_em - t - b) * 0.5 } else { m.origin(glyph.id).1 }
            });
            for c in clusters {
                top = top.min(c.x);
                bottom = bottom.max(c.x + c.advance);
                source = source.min(c.range.start);
            }
            size = size.max(em);
            origin = origin.max(down);
            if i > 0 && group[i - 1].clusters.end == member.clusters.start {
                script_gap += cell_script_gap(layout, text, &group[i - 1], member);
            }
            let pen = advance + spacing + member.offset;
            left = left.min(pen + l);
            right = right.max(pen + r);
            ink.push((pen, script_gap, l, r));
            advance += spacing + member.advance;
            spacing = member.spacing;
        }
        let center = comic_frame && text.get(source..).and_then(|s| s.chars().next()).is_some_and(|c| emphasis(c) || compound(c).is_some());
        // Reserve the mixed-script gap within the cell, using its shorter side for condensed marks.
        let gap_scale = if center { size / size.max(bottom - top) } else { 1.0 };
        let gap = if center { script_gap * gap_scale } else { 0.0 };
        let scale = ((size - gap).max(0.01) / (right - left).max(0.01)).min(1.0);
        let shift = if center { ((advance - left - right) * scale - gap) * 0.5 } else { 0.0 };
        let offset = -baseline - advance * scale * 0.5 + shift;
        if scale < 1.0 || shift != 0.0 {
            layout.comic_cells.insert(source, CellAdjustment { scale, shift });
        }
        for (member, (pen, script_gap, l, r)) in group.iter().zip(ink) {
            let glyph = &mut layout.glyphs[member.glyph];
            // Mojikumi inserts the gap after the glyphs are scaled and anchored.
            glyph.x = offset + pen * scale + script_gap * gap_scale;
            glyph.y = top + origin;
            glyph.orient = GlyphOrient::Upright;
            glyph.scale_x = scale;
            let shift = layout.styles[glyph.style as usize].baseline_shift_pt * layout.px_per_pt;
            let left = glyph.x + l * scale + shift;
            let clusters = &mut layout.clusters[member.clusters.clone()];
            let step = ((r - l) * scale).max(0.01) / clusters.len() as f32;
            for (i, c) in clusters.iter_mut().enumerate() {
                let bounds = [left + i as f32 * step, top, left + (i + 1) as f32 * step, bottom];
                c.combined = Some(c.combined.map_or(bounds, |old| [old[0].min(bounds[0]), old[1], old[2].max(bounds[2]), old[3]]));
            }
        }
    }
}
