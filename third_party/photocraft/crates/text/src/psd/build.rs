use super::edit::{
    TEMPLATE_NODES, compact, copies_fit_plus, edited_object, fits, is_stub, names_one_frame, new_object, pad_frames, td_edited_object, with_modes,
};
use super::import::{OPENTYPE_KEYS, TXT2_FEATURES, TXT2_STYLISTIC_SETS, kern_units, manual, object_frame, parse_txt2, postscript_for, real};
use super::{
    Affine, AntiAlias, Caps, CharStyle, Color, ColorMode, D, Descriptor, E, FontBaseline, Id, Kerning, Orientation, ParagraphRun, ParagraphStyle, TextAlign,
    TextLayer, TextRun, TextShape, TySh, UnicodeString, ed, engine_data, enum_value, enumv, parse_tysh, write_tysh,
};
use super::{PROPORTIONAL_OLDSTYLE, TABULAR_OLDSTYLE, TXT2_FIGURE_STYLE, presentation};
use crate::comic::{GroupKind, Groups};
use icu_properties::{CodePointMapData, props::Script};

/// A fill colour as EngineData and `Txt2` store it: the colour type (0 gray, 1 RGB, 2 CMYK) and
/// its values, alpha first.
fn fill_color(c: &Color) -> (i64, Vec<E>) {
    match c.mode {
        ColorMode::Cmyk => (2, vec![real(c.alpha), real(c.c[0]), real(c.c[1]), real(c.c[2]), real(c.c[3])]),
        ColorMode::Grayscale => (0, vec![real(c.alpha), real(c.c[0])]),
        _ => {
            let [r, g, b] = c.to_rgb();
            (1, vec![real(c.alpha), real(r), real(g), real(b)])
        }
    }
}

pub(crate) fn style_sheet_data(s: &CharStyle, font: usize, k: f32) -> E {
    let (color_type, values) = fill_color(&s.color);
    let mut opentype: Vec<(String, E)> = OPENTYPE_KEYS
        .iter()
        .filter(|(_, tag)| s.features.iter().any(|f| f.tag == *tag && f.value > 0))
        .map(|(key, _)| (key.to_string(), E::Bool(true)))
        .collect();
    let mut dict = vec![
        ("Font".into(), E::Int(font as i64)),
        ("FontSize".into(), real(s.size_pt / k)),
        ("FauxBold".into(), E::Bool(s.faux_bold)),
        ("FauxItalic".into(), E::Bool(s.faux_italic)),
        ("AutoLeading".into(), E::Bool(s.leading_pt.is_none())),
        ("Leading".into(), real(s.leading_pt.unwrap_or(0.0) / k)),
        ("HorizontalScale".into(), real(s.horizontal_scale)),
        ("VerticalScale".into(), real(s.vertical_scale)),
        ("Tracking".into(), E::Int(s.tracking.round() as i64)),
        ("AutoKerning".into(), E::Bool(s.kerning != Kerning::Off)),
        ("Kerning".into(), E::Int(kern_units(s.kern))),
        ("BaselineShift".into(), real(s.baseline_shift_pt / k)),
        (
            "FontCaps".into(),
            E::Int(match s.caps {
                Caps::Normal => 0,
                Caps::SmallCaps => 1,
                Caps::AllCaps => 2,
            }),
        ),
        (
            "FontBaseline".into(),
            E::Int(match s.baseline {
                FontBaseline::Normal => 0,
                FontBaseline::Superscript => 1,
                FontBaseline::Subscript => 2,
            }),
        ),
        ("SaberEmphasis".into(), E::Bool(s.emphasis)),
        ("Underline".into(), E::Bool(s.underline)),
        ("Strikethrough".into(), E::Bool(s.strikethrough)),
        ("Ligatures".into(), E::Bool(s.ligatures)),
        ("DLigatures".into(), E::Bool(s.discretionary_ligatures)),
        // Photopea lays out edited text without painting it unless its fill is enabled.
        ("FillFlag".into(), E::Bool(true)),
        ("FillColor".into(), E::Dict(vec![("Type".into(), E::Int(color_type)), ("Values".into(), E::Array(values))])),
    ];
    // An automatic run has no Roman override. Photoshop chooses the shape
    // from the script, including when an English phrase spans several lines.
    if s.rotate_roman {
        dict.push(("BaselineDirection".into(), E::Int(2)));
    } else if s.vertical_orientation == Some(photocraft_doc::text::VerticalTextMode::Upright) {
        dict.push(("BaselineDirection".into(), E::Int(UPRIGHT_ROMAN)));
    }
    dict.append(&mut opentype);
    E::Dict(dict)
}

pub(crate) fn paragraph_properties(p: &ParagraphStyle, k: f32) -> E {
    let j = match p.align {
        TextAlign::Left => 0,
        TextAlign::Right => 1,
        TextAlign::Center => 2,
        TextAlign::JustifyLeft => 3,
        TextAlign::JustifyRight => 4,
        TextAlign::JustifyCenter => 5,
        TextAlign::JustifyAll => 6,
    };
    E::Dict(vec![
        ("Justification".into(), E::Int(j)),
        ("FirstLineIndent".into(), real(p.first_line_indent_pt / k)),
        ("StartIndent".into(), real(p.start_indent_pt / k)),
        ("EndIndent".into(), real(p.end_indent_pt / k)),
        ("SpaceBefore".into(), real(p.space_before_pt / k)),
        ("SpaceAfter".into(), real(p.space_after_pt / k)),
        ("AutoHyphenate".into(), E::Bool(p.hyphenate)),
        ("AutoLeading".into(), real(p.auto_leading)),
        ("LeadingType".into(), E::Int(0)),
    ])
}

pub(super) fn utf16_len(s: &str) -> i64 {
    s.encode_utf16().count() as i64
}

pub(crate) fn font_entry(name: &str) -> E {
    E::Dict(vec![("Name".into(), E::String(name.into())), ("Script".into(), E::Int(0)), ("FontType".into(), E::Int(1)), ("Synthetic".into(), E::Int(0))])
}

/// Keep imported font metadata while retaining the requested font indices. New fonts use
/// the normal defaults; duplicate records are consumed once before reusing the first match.
pub(crate) fn font_set(names: &[String], original: Option<&E>) -> E {
    let entries = original.and_then(E::as_array).unwrap_or_default();
    // Keep a queue per name so differently ordered ResourceDict/DocumentResources do not
    // collapse distinct duplicate metadata. Each index leaves its queue at most once.
    let mut by_name = std::collections::HashMap::new();
    for (i, entry) in entries.iter().enumerate() {
        if let Some(name) = entry.get("Name").and_then(E::as_str) {
            let (_, available) = by_name.entry(name).or_insert_with(|| (i, std::collections::VecDeque::new()));
            available.push_back(i);
        }
    }
    let mut used = vec![false; entries.len()];
    E::Array(
        names
            .iter()
            .enumerate()
            .map(|(i, name)| {
                let matches = |entry: &&E| entry.get("Name").and_then(E::as_str) == Some(name.as_str());
                let positional = entries.get(i).filter(matches).filter(|_| used.get(i) == Some(&false)).map(|_| i);
                let selected = positional.or_else(|| {
                    let (_, available) = by_name.get_mut(name.as_str())?;
                    while let Some(index) = available.pop_front() {
                        if used.get(index) == Some(&false) {
                            return Some(index);
                        }
                    }
                    None
                });
                if let Some(index) = selected
                    && let Some(used) = used.get_mut(index)
                {
                    *used = true;
                }
                selected
                    .or_else(|| by_name.get(name.as_str()).map(|(first, _)| *first))
                    .and_then(|index| entries.get(index))
                    .cloned()
                    .unwrap_or_else(|| font_entry(name))
            })
            .collect(),
    )
}

/// The `Txt2` auto-kern mode of a style: 0 manual, 1 metrics, 2 optical — the values
/// [`apply_txt2`] maps back to [`Kerning`]. EngineData's `AutoKerning` can't say Metrics from
/// Optical, so the mode only lives in `Txt2`.
fn txt2_mode(s: &CharStyle) -> i64 {
    if manual(s) {
        0
    } else if s.kerning == Kerning::Optical {
        2
    } else {
        1
    }
}

/// `Txt2` style runs for `layer`: `(mode, UTF-16 length)` over the engine text (`\r` breaks and
/// the trailing `\r`, which takes the last run's mode), split where the auto-kern mode changes.
fn txt2_mode_runs(layer: &TextLayer) -> Vec<(i64, usize)> {
    let runs = layer.char_runs();
    let ed_text = format!("{}\r", layer.text.replace('\n', "\r"));
    let mut out: Vec<(i64, usize)> = Vec::new();
    let (mut ri, mut run_end) = (0usize, runs.first().map_or(0, |r| r.len));
    for (b, ch) in ed_text.char_indices() {
        while b >= run_end && ri + 1 < runs.len() {
            ri += 1;
            run_end = run_end.saturating_add(runs.get(ri).map_or(0, |r| r.len));
        }
        let mode = runs.get(ri).map_or(1, |r| txt2_mode(&r.style));
        match out.last_mut() {
            Some(last) if last.0 == mode => last.1 += ch.len_utf16(),
            _ => out.push((mode, ch.len_utf16())),
        }
    }
    out
}

pub(super) fn write_txt2_features(style: &mut E, s: &CharStyle) {
    let feature = |tag: &str| s.features.iter().find(|f| f.tag == tag).map(|f| f.value > 0);
    for (key, tag) in TXT2_FEATURES {
        if let Some(value) = feature(tag).or_else(|| style.get(key).map(|_| tag == "calt")) {
            style.set(key, E::Bool(value));
        }
    }
    let sets = (0..20).filter(|n| feature(&format!("ss{:02}", n + 1)) == Some(true)).fold(0i64, |m, n| m | 1 << n);
    style.set(TXT2_STYLISTIC_SETS, E::Int(sets));
    style.set("11", E::Int(txt2_mode(s)));
    let oldstyle = matches!(style.get(TXT2_FIGURE_STYLE).and_then(E::as_i64), Some(PROPORTIONAL_OLDSTYLE | TABULAR_OLDSTYLE));
    if oldstyle != (feature("onum") == Some(true)) {
        style.set(TXT2_FIGURE_STYLE, E::Int(if oldstyle { 0 } else { PROPORTIONAL_OLDSTYLE }));
    }
}

/// The engine text of `layer` (`\r` breaks and the trailing `\r`) as `(character run, UTF-16
/// length)` spans: one per run that has text.
pub(super) fn char_spans(layer: &TextLayer) -> Vec<(usize, i64)> {
    let runs = layer.char_runs();
    let ed_text = format!("{}\r", layer.text.replace('\n', "\r"));
    let mut spans: Vec<(usize, i64)> = Vec::new();
    let (mut ri, mut run_end) = (0usize, runs.first().map_or(0, |r| r.len));
    for (b, ch) in ed_text.char_indices() {
        while b >= run_end && ri + 1 < runs.len() {
            ri += 1;
            run_end = run_end.saturating_add(runs.get(ri).map_or(0, |r| r.len));
        }
        let n = ch.len_utf16() as i64;
        match spans.last_mut() {
            Some(last) if last.0 == ri => last.1 += n,
            _ => spans.push((ri, n)),
        }
    }
    spans
}

/// `Txt2` style runs for `layer`, one per character run: `base` (one of the file's style runs,
/// `<< /0 << /0 << /6 style >> >> /1 length >>`, every key Photoshop wrote) with its style set
/// from the run's own: font (`/0`, an index into `fonts`, the block's `/0 /1 /0` font list, which
/// a missing font is appended to), size (`/1`), faux bold and italic, leading, scales and tracking
/// (`/2`–`/8`, EngineData's order), fill colour (`/53`), the OpenType keys and the auto-kern mode
/// (`/11`). Photoshop reads the character style from here rather than from EngineData, and quit
/// on a run holding only the auto-kern mode. `None` when `base` has no style dictionary or is
/// larger than a template may be (it is copied once per run).
fn txt2_style_runs(layer: &TextLayer, base: &E, fonts: &mut Vec<E>, dpi: f32, seed_empty: bool) -> Result<Option<Vec<E>>, Txt2Error> {
    if !matches!(base.path(&["0", "0", "6"]), Some(E::Dict(_))) || !fits(base, &mut { TEMPLATE_NODES }) {
        return Ok(None);
    }
    let k = if dpi.is_finite() && dpi > 0.0 { dpi / 72.0 } else { 1.0 };
    let runs = layer.char_runs();
    let spans = char_spans(layer);
    // A template too large to copy once per run is compacted rather than given up on: falling
    // back would keep the file's old style runs, so the edit would not reach the saved file.
    let compacted;
    // Each run can gain up to TXT2_ADDED_KEYS keys the template may lack (size, leading, features...).
    const TXT2_ADDED_KEYS: usize = 19;
    const TXT2_ADDED_KEY_BYTES: usize = 32;
    let base = if copies_fit_plus(base, spans.len(), TXT2_ADDED_KEYS, TXT2_ADDED_KEY_BYTES) {
        base
    } else {
        let Some(c) = compact(base, &["0", "0", "6"]).filter(|c| copies_fit_plus(c, spans.len(), TXT2_ADDED_KEYS, TXT2_ADDED_KEY_BYTES)) else {
            return Ok(None);
        };
        // The fill colour is written into the style's paint dictionary (`/53`): compacting must not
        // drop it, or the saved run would have no colour at all.
        let paint = ["0", "0", "6", "53"];
        if base.path(&paint).is_some() && c.path(&paint).is_none() {
            return Err(Txt2Error::FillColourDropped);
        }
        compacted = c;
        &compacted
    };
    let default = CharStyle::default();
    let mut out = Vec::with_capacity(spans.len());
    let mut looked_up = std::collections::HashMap::new();
    for (ri, n) in spans {
        let s = runs.get(ri).map_or(&default, |r| &r.style);
        let font = *looked_up.entry(postscript_for(s)).or_insert_with_key(|name| txt2_font(fonts, name, seed_empty));
        let mut run = base.clone();
        let Some(style) = run.get_mut("0").and_then(|r| r.get_mut("0")).and_then(|r| r.get_mut("6")) else { return Ok(None) };
        if let Some(font) = font {
            style.set("0", E::Int(font));
        }
        style.set("1", real(s.size_pt * k));
        style.set("2", E::Bool(s.faux_bold));
        style.set("3", E::Bool(s.faux_italic));
        style.set("4", E::Bool(s.leading_pt.is_none()));
        style.set("5", real(s.leading_pt.unwrap_or(0.0) * k));
        style.set("6", real(s.horizontal_scale));
        style.set("7", real(s.vertical_scale));
        style.set("8", E::Int(s.tracking.round() as i64));
        if let Some(paint @ E::Dict(_)) = style.get_mut("53").and_then(|p| p.get_mut("0")) {
            let (kind, values) = fill_color(&s.color);
            paint.set("0", E::Int(kind));
            paint.set("1", E::Array(values));
        }
        write_txt2_features(style, s);
        run.set("1", E::Int(n));
        out.push(run);
    }
    Ok(Some(out))
}

/// Why [`build_txt2_at`] refused to write a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Txt2Error {
    /// A text style's fill-colour dictionary is too large to copy into each style run; writing the
    /// runs without it would lose the requested colour.
    FillColourDropped,
}

impl std::fmt::Display for Txt2Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::FillColourDropped => f.write_str("a text style's fill colour is too large to rewrite, so its style cannot be restyled"),
        }
    }
}

impl std::error::Error for Txt2Error {}

/// Whether the style runs of a `Txt2` text model (`/6 /0`) agree with `layer`'s character runs
/// on every key [`txt2_style_runs`] writes, the auto-kern mode aside ([`with_modes`] refits that
/// on its own): font (by name, through `fonts`, the block's font list), size, faux bold and
/// italic, leading, scales, tracking, fill colour and the OpenType keys. A key the file's run
/// lacks, or holds as another type, is no evidence of an edit and is skipped, so an unedited
/// save still gets the file's block back byte for byte (#2374); a key that disagrees means the
/// layer's style was edited since the file was written (#8415).
fn txt2_style_matches(layer: &TextLayer, model: &E, fonts: &[E], dpi: f32) -> bool {
    let Some(file_runs) = model.path(&["6", "0"]).and_then(E::as_array) else { return true };
    let k = if dpi.is_finite() && dpi > 0.0 { dpi / 72.0 } else { 1.0 };
    style_runs_match(layer, file_runs, "1", &["0", "0", "6"], |s, style| txt2_style_agrees(s, style, fonts, k))
}

/// [`txt2_style_matches`] for the older Photoshop's object at `/DocumentObjects /TextObjects`
/// (`entry`): its `Model /StyleRun /RunArray` runs hold the style under `RunData /StyleSheet
/// /Features`, named keys, with the run length under `Length`. `fonts` is the block's
/// `DocumentResources /FontSet /Resources`.
fn td_style_matches(layer: &TextLayer, entry: &E, fonts: &[E], dpi: f32) -> bool {
    let Some(file_runs) = entry.path(&["Model", "StyleRun", "RunArray"]).and_then(E::as_array) else { return true };
    let k = if dpi.is_finite() && dpi > 0.0 { dpi / 72.0 } else { 1.0 };
    style_runs_match(layer, file_runs, "Length", &["RunData", "StyleSheet", "Features"], |s, style| td_style_agrees(s, style, fonts, k))
}

/// Whether `file_runs` (a run array whose runs hold their length under `len_key` and their style
/// at `style_path`) agree, run for run over the layer's engine text, with the layer's character
/// runs by `agrees`. A run without a style dictionary says nothing.
fn style_runs_match(layer: &TextLayer, file_runs: &[E], len_key: &str, style_path: &[&str], agrees: impl Fn(&CharStyle, &E) -> bool) -> bool {
    let run_len = |i: usize| file_runs.get(i).and_then(|r| r.get(len_key)).and_then(E::as_i64).unwrap_or(0);
    let runs = layer.char_runs();
    let default = CharStyle::default();
    let ed_text = format!("{}\r", layer.text.replace('\n', "\r"));
    let (mut ri, mut run_end) = (0usize, runs.first().map_or(0, |r| r.len));
    let (mut fi, mut left) = (0usize, run_len(0));
    // Each (layer run, file run) pair is compared once, however long it is.
    let mut compared = None;
    for (b, ch) in ed_text.char_indices() {
        while b >= run_end && ri + 1 < runs.len() {
            ri += 1;
            run_end = run_end.saturating_add(runs.get(ri).map_or(0, |r| r.len));
        }
        while left <= 0 && fi + 1 < file_runs.len() {
            fi += 1;
            left = run_len(fi);
        }
        if compared != Some((ri, fi)) {
            let s = runs.get(ri).map_or(&default, |r| &r.style);
            if let Some(style) = file_runs.get(fi).and_then(|r| r.path(style_path))
                && !agrees(s, style)
            {
                return false;
            }
            compared = Some((ri, fi));
        }
        left = left.saturating_sub(ch.len_utf16() as i64);
    }
    true
}

/// Whether one `Txt2` style dictionary agrees with `s` (see [`txt2_style_matches`]); `k` is the
/// document's points per PostScript point, as in [`txt2_style_runs`].
fn txt2_style_agrees(s: &CharStyle, style: &E, fonts: &[E], k: f32) -> bool {
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-3 * a.abs().max(b.abs()).max(1.0);
    let number = |key: &str, want: f32| style.get(key).and_then(E::as_f64).is_none_or(|v| close(v, f64::from(want)));
    let flag = |key: &str, want: bool| style.get(key).and_then(E::as_bool).is_none_or(|v| v == want);
    let font = style.get("0").and_then(E::as_i64).and_then(|i| usize::try_from(i).ok()).and_then(|i| fonts.get(i)).and_then(|f| f.path(&["0", "0", "0"]));
    if font.and_then(E::as_str).is_some_and(|name| name != postscript_for(s)) {
        return false;
    }
    let auto_leading = s.leading_pt.is_none();
    if !(number("1", s.size_pt * k) && flag("2", s.faux_bold) && flag("3", s.faux_italic) && flag("4", auto_leading)) {
        return false;
    }
    // An automatic leading's value is Photoshop's own; only a set one is ours to compare.
    if style.get("4").and_then(E::as_bool) == Some(false) && !auto_leading && !number("5", s.leading_pt.unwrap_or(0.0) * k) {
        return false;
    }
    if !(number("6", s.horizontal_scale) && number("7", s.vertical_scale) && number("8", s.tracking.round())) {
        return false;
    }
    if let Some(paint) = style.get("53").and_then(|p| p.get("0")) {
        let (kind, values) = fill_color(&s.color);
        if paint.get("0").and_then(E::as_i64).is_some_and(|v| v != kind) {
            return false;
        }
        if let Some(have) = paint.get("1").and_then(E::as_array) {
            let same =
                have.len() == values.len() && have.iter().zip(&values).all(|(a, b)| matches!((a.as_f64(), b.as_f64()), (Some(a), Some(b)) if close(a, b)));
            if !same {
                return false;
            }
        }
    }
    let feature = |tag: &str| s.features.iter().find(|f| f.tag == tag).map(|f| f.value > 0);
    if matches!(style.get(TXT2_FIGURE_STYLE).and_then(E::as_i64), Some(PROPORTIONAL_OLDSTYLE | TABULAR_OLDSTYLE)) != (feature("onum") == Some(true)) {
        return false;
    }
    if !TXT2_FEATURES.iter().all(|&(key, tag)| flag(key, feature(tag).unwrap_or(tag == "calt"))) {
        return false;
    }
    // A mask beyond the 20 sets is ignored on import (`add_txt2_features`), so here too.
    // Missing or invalid key 85 counts as 0 (the reader's default), not "any mask agrees".
    let sets = (0..20).filter(|n| feature(&format!("ss{:02}", n + 1)) == Some(true)).fold(0i64, |m, n| m | 1 << n);
    style.get(TXT2_STYLISTIC_SETS).and_then(E::as_i64).filter(|m| (0..1 << 20).contains(m)).unwrap_or(0) == sets
}

/// EngineData's `FontCaps` code of a style: 0 normal, 1 small caps, 2 all caps.
fn caps_code(s: &CharStyle) -> i64 {
    match s.caps {
        Caps::Normal => 0,
        Caps::SmallCaps => 1,
        Caps::AllCaps => 2,
    }
}

/// EngineData's `FontBaseline` code of a style: 0 normal, 1 superscript, 2 subscript.
fn baseline_code(s: &CharStyle) -> i64 {
    match s.baseline {
        FontBaseline::Normal => 0,
        FontBaseline::Superscript => 1,
        FontBaseline::Subscript => 2,
    }
}

/// The OpenType flags of a legacy style (`Features`), by key, and the feature each turns on: the
/// named keys of [`TXT2_FEATURES`].
const TD_FEATURES: [(&str, &str); 7] = [
    ("ContextualLigatures", "calt"),
    ("Fractions", "frac"),
    ("Ordinals", "ordn"),
    ("Swash", "swsh"),
    ("Titling", "titl"),
    ("StylisticAlternates", "salt"),
    ("Ornaments", "ornm"),
];

/// The legacy key of the Stylistic Sets bit mask, as [`TXT2_STYLISTIC_SETS`] is for `Txt2`'s own.
const TD_STYLISTIC_SETS: &str = "StylisticSets";

/// The PostScript name of font `index` in a legacy font list (`DocumentResources /FontSet
/// /Resources`: `<< /Resource << /StreamTag /CoolTypeFont /Identifier << /Name (name) /Type n >> >> >>`).
fn td_font_name(fonts: &[E], index: i64) -> Option<&str> {
    fonts.get(usize::try_from(index).ok()?)?.path(&["Resource", "Identifier", "Name"])?.as_str()
}

/// Whether one legacy `Features` dictionary agrees with `s`: [`txt2_style_agrees`] for the named
/// keys. A key the file's run lacks, or holds as another type, is no evidence of an edit.
fn td_style_agrees(s: &CharStyle, style: &E, fonts: &[E], k: f32) -> bool {
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-3 * a.abs().max(b.abs()).max(1.0);
    let number = |key: &str, want: f32| style.get(key).and_then(E::as_f64).is_none_or(|v| close(v, f64::from(want)));
    let flag = |key: &str, want: bool| style.get(key).and_then(E::as_bool).is_none_or(|v| v == want);
    if style.get("Font").and_then(E::as_i64).and_then(|i| td_font_name(fonts, i)).is_some_and(|name| name != postscript_for(s)) {
        return false;
    }
    let auto_leading = s.leading_pt.is_none();
    if !(number("FontSize", s.size_pt * k) && flag("FauxBold", s.faux_bold) && flag("FauxItalic", s.faux_italic) && flag("AutoLeading", auto_leading)) {
        return false;
    }
    if style.get("AutoLeading").and_then(E::as_bool) == Some(false) && !auto_leading && !number("Leading", s.leading_pt.unwrap_or(0.0) * k) {
        return false;
    }
    if !(number("HorizontalScale", s.horizontal_scale) && number("VerticalScale", s.vertical_scale) && number("Tracking", s.tracking.round())) {
        return false;
    }
    // Per run, like the rest: a baseline shift, the case and baseline position, the underline and
    // strikethrough (a non-zero position is on, whichever position the file chose), the ligatures
    // and the auto-kern mode.
    let whole = |key: &str, want: i64| style.get(key).and_then(E::as_i64).is_none_or(|v| v == want);
    let on = |key: &str, want: bool| style.get(key).and_then(E::as_i64).is_none_or(|v| (v != 0) == want);
    if !(number("BaselineShift", s.baseline_shift_pt * k)
        && whole("FontCaps", caps_code(s))
        && whole("FontBaseline", baseline_code(s))
        && on("UnderlinePosition", s.underline)
        && on("StrikethroughPosition", s.strikethrough)
        && flag("Ligatures", s.ligatures)
        && flag("DiscretionaryLigatures", s.discretionary_ligatures)
        && whole("AutoKern", txt2_mode(s)))
    {
        return false;
    }
    if let Some(paint) = style.get("FillColor").and_then(|p| p.get("Color")) {
        let (kind, values) = fill_color(&s.color);
        if paint.get("Type").and_then(E::as_i64).is_some_and(|v| v != kind) {
            return false;
        }
        if let Some(have) = paint.get("Values").and_then(E::as_array) {
            let same =
                have.len() == values.len() && have.iter().zip(&values).all(|(a, b)| matches!((a.as_f64(), b.as_f64()), (Some(a), Some(b)) if close(a, b)));
            if !same {
                return false;
            }
        }
    }
    let feature = |tag: &str| s.features.iter().find(|f| f.tag == tag).map(|f| f.value > 0);
    if !TD_FEATURES.iter().all(|&(key, tag)| flag(key, feature(tag).unwrap_or(tag == "calt"))) {
        return false;
    }
    let sets = (0..20).filter(|n| feature(&format!("ss{:02}", n + 1)) == Some(true)).fold(0i64, |m, n| m | 1 << n);
    style.get(TD_STYLISTIC_SETS).and_then(E::as_i64).filter(|m| (0..1 << 20).contains(m)).is_none_or(|m| m == sets)
}

/// The index of the PostScript font `name` in a legacy font list, appending it (shaped like the
/// list's first entry, with its font type) when missing. `None` for an empty list.
fn td_font(fonts: &mut Vec<E>, name: &str) -> Option<i64> {
    if let Some(i) = fonts.iter().position(|f| f.path(&["Resource", "Identifier", "Name"]).and_then(E::as_str) == Some(name)) {
        return i64::try_from(i).ok();
    }
    let mut entry = fonts.first()?.clone();
    entry.get_mut("Resource")?.get_mut("Identifier")?.set("Name", E::String(name.to_string()));
    fonts.push(entry);
    i64::try_from(fonts.len() - 1).ok()
}

/// `entry` (an object at `/DocumentObjects /TextObjects`) with its `Model /StyleRun` runs remade
/// from the layer's character runs: the entry's first style run with its `Features` set from each
/// run's own, every other key Photoshop wrote kept, as [`txt2_style_runs`] does for the numbered
/// objects. Photoshop re-renders a type layer from this copy when the file has one, so a
/// style-only edit left here showed the old style on reopen. `None` when the first run has no
/// `Features` dictionary, or is larger than a template may be: the entry is then left as the file
/// has it.
fn td_restyled(entry: &E, layer: &TextLayer, fonts: &mut Vec<E>, dpi: f32) -> Option<E> {
    let base = entry.path(&["Model", "StyleRun", "RunArray"])?.as_array()?.first()?;
    if !matches!(base.path(&["RunData", "StyleSheet", "Features"]), Some(E::Dict(_))) || !fits(base, &mut { TEMPLATE_NODES }) {
        return None;
    }
    let k = if dpi.is_finite() && dpi > 0.0 { dpi / 72.0 } else { 1.0 };
    let runs = layer.char_runs();
    let spans = char_spans(layer);
    // As in `txt2_style_runs`: compact a template too large to copy per run, so the edit still
    // reaches this copy instead of the entry keeping its old style.
    let compacted;
    // Each run can gain the `Features` keys set below (17 + 7 option flags + the style-set mask), the run
    // `Length`, and the paint `Type`/`Values`; a bound on their nodes and key bytes (longest key 21 bytes).
    const TD_ADDED_KEYS: usize = 40;
    const TD_ADDED_KEY_BYTES: usize = 1024;
    let base = if copies_fit_plus(base, spans.len(), TD_ADDED_KEYS, TD_ADDED_KEY_BYTES) {
        base
    } else {
        compacted = compact(base, &["RunData", "StyleSheet", "Features"]).filter(|c| copies_fit_plus(c, spans.len(), TD_ADDED_KEYS, TD_ADDED_KEY_BYTES))?;
        // As for the Txt2 runs: a restyle that would drop the fill colour dictionary is not made, so
        // the entry keeps the colour the file has rather than none.
        let paint = ["RunData", "StyleSheet", "Features", "FillColor"];
        if base.path(&paint).is_some() && compacted.path(&paint).is_none() {
            return None;
        }
        &compacted
    };
    let default = CharStyle::default();
    let mut out = Vec::new();
    for (ri, n) in spans {
        let s = runs.get(ri).map_or(&default, |r| &r.style);
        let mut run = base.clone();
        let features = run.get_mut("RunData")?.get_mut("StyleSheet")?.get_mut("Features")?;
        if let Some(font) = td_font(fonts, &postscript_for(s)) {
            features.set("Font", E::Int(font));
        }
        features.set("FontSize", real(s.size_pt * k));
        features.set("FauxBold", E::Bool(s.faux_bold));
        features.set("FauxItalic", E::Bool(s.faux_italic));
        features.set("AutoLeading", E::Bool(s.leading_pt.is_none()));
        // An automatic leading's value is Photoshop's own (`.01` in the files seen): kept.
        if let Some(leading) = s.leading_pt {
            features.set("Leading", real(leading * k));
        }
        features.set("HorizontalScale", real(s.horizontal_scale));
        features.set("VerticalScale", real(s.vertical_scale));
        features.set("Tracking", E::Int(s.tracking.round() as i64));
        features.set("AutoKern", E::Int(txt2_mode(s)));
        features.set("BaselineShift", real(s.baseline_shift_pt * k));
        features.set("FontCaps", E::Int(caps_code(s)));
        features.set("FontBaseline", E::Int(baseline_code(s)));
        // On keeps the position the file chose (a non-zero value), else the first one.
        for (key, on) in [("UnderlinePosition", s.underline), ("StrikethroughPosition", s.strikethrough)] {
            let kept = features.get(key).and_then(E::as_i64).filter(|v| *v != 0).unwrap_or(1);
            features.set(key, E::Int(if on { kept } else { 0 }));
        }
        features.set("Ligatures", E::Bool(s.ligatures));
        features.set("DiscretionaryLigatures", E::Bool(s.discretionary_ligatures));
        if let Some(paint @ E::Dict(_)) = features.get_mut("FillColor").and_then(|p| p.get_mut("Color")) {
            let (kind, values) = fill_color(&s.color);
            paint.set("Type", E::Int(kind));
            paint.set("Values", E::Array(values));
        }
        let feature = |tag: &str| s.features.iter().find(|f| f.tag == tag).map(|f| f.value > 0);
        for (key, tag) in TD_FEATURES {
            features.set(key, E::Bool(feature(tag).unwrap_or(tag == "calt")));
        }
        let sets = (0..20).filter(|n| feature(&format!("ss{:02}", n + 1)) == Some(true)).fold(0i64, |m, n| m | 1 << n);
        features.set(TD_STYLISTIC_SETS, E::Int(sets));
        run.set("Length", E::Int(n));
        out.push(run);
    }
    let mut entry = entry.clone();
    entry.get_mut("Model")?.get_mut("StyleRun")?.set("RunArray", E::Array(out));
    Some(entry)
}

/// A `Txt2` font-list entry (`<< /0 << /99 /CoolTypeFont /0 << /0 name /2 type >> >> >>`).
fn txt2_font_entry(name: &str, kind: i64) -> E {
    E::Dict(vec![(
        "0".into(),
        E::Dict(vec![
            ("99".into(), E::Name("CoolTypeFont".into())),
            ("0".into(), E::Dict(vec![("0".into(), E::String(name.to_string())), ("2".into(), E::Int(kind))])),
        ]),
    )])
}

/// The index of the PostScript font `name` in a `Txt2` font list (`<< /0 << /99 /CoolTypeFont
/// /0 << /0 name /2 type >> >> >>` entries), appending it (shaped like the list's first entry)
/// when missing. An empty list gets a seeded CoolTypeFont entry only when `seed_empty` is set —
/// a PhotoCraft-native block (#10308); a file's own block keeps its `/0` as it was (#2374), so
/// `None` there, as before.
fn txt2_font(fonts: &mut Vec<E>, name: &str, seed_empty: bool) -> Option<i64> {
    let named = |f: &E| f.path(&["0", "0", "0"]).and_then(E::as_str) == Some(name);
    if let Some(i) = fonts.iter().position(named) {
        return i64::try_from(i).ok();
    }
    if fonts.is_empty() {
        if !seed_empty {
            return None;
        }
        fonts.push(txt2_font_entry(name, 0));
        return Some(0);
    }
    let mut entry = fonts.first()?.clone();
    let font = entry.get_mut("0")?.get_mut("0")?;
    let kind = font.get("2").cloned();
    *font = E::Dict(vec![("0".into(), E::String(name.to_string()))]);
    if let Some(kind) = kind {
        font.set("2", kind);
    }
    fonts.push(entry);
    i64::try_from(fonts.len() - 1).ok()
}

/// The highest text-object number honoured here (`TextIndex`, and the slot array [`build_txt2`]
/// sizes). PSD text objects are numbered densely from 0; a crafted file can name object
/// `i32::MAX`, and sizing the array by it would make every save allocate gigabytes.
pub const MAX_TEXT_INDEX: i32 = 0xFFFF;

/// Whether `style` carries an OpenType setting that lives only in `Txt2` (EngineData has no field
/// for stylistic sets or the [`TXT2_FEATURES`] flags). Defaults that match a plain style do not
/// count: Contextual Alternates on (or absent), and the other flags off.
pub(super) fn txt2_only_opentype(style: &CharStyle) -> bool {
    let on = |tag: &str| style.features.iter().any(|f| f.tag == tag && f.value > 0);
    let off = |tag: &str| style.features.iter().any(|f| f.tag == tag && f.value == 0);
    if on("onum") || on("aalt") || on("nalt") || (1..=20).any(|n| on(&format!("ss{n:02}"))) {
        return true;
    }
    for (_, tag) in TXT2_FEATURES {
        if tag == "calt" {
            if off("calt") {
                return true;
            }
        } else if on(tag) {
            return true;
        }
    }
    false
}

/// Whether the document `Txt2` block is needed for `objects`: a non-Metrics auto-kern mode
/// (`Optical`) is exclusive to `Txt2` — EngineData's `AutoKerning` cannot distinguish Metrics from
/// Optical — and so are Stylistic Sets and the other [`TXT2_FEATURES`] flags (#10308). The frame
/// holds the first-baseline rule for horizontal paragraph text and the path for type on a path.
/// Don't emit an empty stub for plain point type, which breaks some readers (#3514).
pub fn needs_txt2(objects: &[(i32, &TextLayer)]) -> bool {
    objects.iter().any(|(_, l)| {
        matches!(l.shape, TextShape::Path { .. })
            || (l.orientation == Orientation::Horizontal && matches!(l.shape, TextShape::Box { .. }))
            || l.char_runs().iter().any(|r| r.style.kerning == Kerning::Optical || txt2_only_opentype(&r.style))
    })
}

/// A `/53` SimplePaint dictionary (`<< /99 /SimplePaint /0 << >> >>`) for a fresh style run.
fn simple_paint_dict() -> E {
    E::Dict(vec![("99".into(), E::Name("SimplePaint".into())), ("0".into(), E::dict())])
}

/// A minimal `Txt2` style run Photoshop will read: the shape [`txt2_style_runs`] fills from a
/// layer when the file has no template object to copy (a PhotoCraft-native document). Includes an
/// empty `/53` SimplePaint dict so the fill colour can be written.
fn minimal_txt2_style_run() -> E {
    let style = E::Dict(vec![("0".into(), E::Int(0)), ("11".into(), E::Int(1)), ("53".into(), simple_paint_dict())]);
    let data = E::Dict(vec![("0".into(), E::String(String::new())), ("6".into(), style)]);
    E::Dict(vec![("0".into(), E::Dict(vec![("0".into(), data)])), ("1".into(), E::Int(1))])
}

/// A point-text object with a view naming frame `frame` and empty style runs, for a layer the
/// file's block has no object for and no template to copy (#10308, #7698). Style runs are filled
/// by [`txt2_style_runs`] next.
fn fresh_point_text_object(frame: usize, text: &str) -> E {
    let frame = i64::try_from(frame).unwrap_or(0);
    let view = E::Dict(vec![("0".into(), E::Array(vec![E::Dict(vec![("0".into(), E::Int(frame))])]))]);
    // One paragraph run per `\r`-terminated paragraph (lengths in UTF-16 code units), as
    // `edited_object` refits them.
    let paragraphs = text
        .split_inclusive('\r')
        .map(|p| E::Dict(vec![("0".into(), E::dict()), ("1".into(), E::Int(i64::try_from(p.encode_utf16().count()).unwrap_or(i64::MAX)))]))
        .collect();
    let model = E::Dict(vec![
        ("0".into(), E::String(text.to_string())),
        ("5".into(), E::Dict(vec![("0".into(), E::Array(paragraphs))])),
        ("6".into(), E::Dict(vec![("0".into(), E::Array(vec![]))])),
    ]);
    E::Dict(vec![("0".into(), model), ("1".into(), view)])
}

/// The document's `Txt2` block for `objects`: `(TextIndex, layer)` pairs, one text object each
/// at the slot its `TextIndex` names (see [`set_text_index`] and [`text_index`]; unused slots are
/// empty dictionaries), carrying the automatic kerning mode of every pair (`/11`: 0 manual,
/// 1 metrics, 2 optical) — the one thing EngineData can't say (`AutoKerning true` covers Metrics
/// and Optical alike). PSD export writes this block for the type layers it writes `TySh` data
/// for; [`apply_txt2`] reads it back. Numbers outside `0..=`[`MAX_TEXT_INDEX`] are skipped: the
/// slot array is sized by real text objects, never by a file's numbers.
///
/// `previous` is the block this replaces (the file's own). A kept object — one whose text is
/// unchanged — keeps everything the file held beyond the two regenerated keys (its model's text
/// and style runs): Photoshop stores glyph pen positions under `/21 /1` there, and a save with
/// no text edit must not drop them. Its own style runs keep every style key too: only their
/// auto-kern mode is set (split where a mode changes inside a run). An edited object — the
/// file's object at that slot, its text changed — keeps the object too, with its text replaced
/// and its run arrays refitted to the new text (#6968: a bare stub crashed Photoshop); only its
/// glyph pen positions, which belong to the old text, are dropped. Everything
/// else the file's block held — the other keys beside the text objects, objects no layer names —
/// is kept, and a block whose content comes out unchanged is returned byte for byte (#2374:
/// Photoshop refused files whose `Txt2` an unedited save had stripped).
pub fn build_txt2(objects: &[(i32, &TextLayer)], previous: Option<&[u8]>) -> Vec<u8> {
    // A refused restyle keeps the file's block as it was.
    build_txt2_at(objects, previous, 72.0).unwrap_or_else(|_| previous.map(<[u8]>::to_vec).unwrap_or_default())
}

/// [`build_txt2`] for a document of `dpi` (the style runs of new and edited objects carry sizes
/// in the document's points, as EngineData does). An error when a restyle would lose a style's
/// fill colour ([`Txt2Error`]); nothing is written then.
pub fn build_txt2_at(objects: &[(i32, &TextLayer)], previous: Option<&[u8]>, dpi: f32) -> Result<Vec<u8>, Txt2Error> {
    let prev = previous.and_then(parse_txt2);
    let prev_objects: &[E] = prev.as_ref().and_then(|p| p.path(&["1", "1"]).and_then(E::as_array)).unwrap_or(&[]);
    let mut slots: Vec<E> = prev_objects.to_vec();
    // The older Photoshop's objects (#6971): named keys at `/DocumentObjects /TextObjects`
    // instead of the numbered `/1 /1`, one entry per layer by `TextIndex` position (the same
    // numbering the slots take), its text under `Model /Text` and its run lengths under `/Length`.
    // Photoshop re-renders a type layer from this copy when the file has one, so an edit that
    // left the old text here showed the old text back on reopen. The entries are only ever edited
    // in place, never grown: a layer the block has no entry for has no stale copy to fix.
    let mut td: Option<Vec<E>> = prev.as_ref().and_then(|p| p.path(&["DocumentObjects", "TextObjects"])).and_then(E::as_array).map(<[E]>::to_vec);
    let mut td_changed = false;
    // The legacy block's font list (`DocumentResources /FontSet /Resources`), which its style runs index.
    let mut td_fonts: Vec<E> =
        prev.as_ref().and_then(|p| p.path(&["DocumentResources", "FontSet", "Resources"])).and_then(E::as_array).map(<[E]>::to_vec).unwrap_or_default();
    let td_fonts_before = td_fonts.len();
    let mut fonts: Vec<E> = prev.as_ref().and_then(|p| p.path(&["0", "1", "0"]).and_then(E::as_array)).map(<[E]>::to_vec).unwrap_or_default();
    let fonts_before = fonts.len();
    // A PhotoCraft-native block: the document had no `Txt2` of its own (#10308). Only such a
    // block gets the fresh point-text objects, minimal style runs, seeded font list and frame
    // list below; a file's own block (Photoshop's, any era) is written as before (#2374, #7698).
    let native = prev.is_none();
    let seed_empty = native;
    // Looked up once per save, not per layer: a crafted block with many objects must not cost
    // a pass over all of them for every type layer.
    let all_stubs = prev_objects.iter().all(is_stub);
    // A template is copied once per new layer, so a large one is skipped (the stub is written).
    let template = prev_objects.iter().rev().find(|o| names_one_frame(o) && fits(o, &mut { TEMPLATE_NODES }) && edited_object(o, "\r").is_some());
    // The frame each written object is drawn in, with its layer's shape (type on a path lives
    // only in the frame, #7962).
    let mut frame_shapes: Vec<(usize, &TextShape)> = Vec::new();
    // A new or rebuilt object must not be drawn in a frame another object is drawn in: the two
    // layers would share one shape. The frames the file's objects name are taken; a free one is
    // found past the frame list and the slots (`pad_frames` adds it).
    let frame_count = prev.as_ref().and_then(|p| p.path(&["0", "8", "0"])).and_then(E::as_array).map(<[E]>::len);
    let mut taken: std::collections::HashSet<usize> = prev_objects.iter().filter_map(|o| object_frame(o, true)).collect();
    let slot_count =
        objects.iter().filter_map(|(i, _)| usize::try_from(*i).ok().filter(|_| (0..=MAX_TEXT_INDEX).contains(i))).map(|i| i + 1).max().unwrap_or(0);
    let mut next_free = frame_count.unwrap_or(0).max(prev_objects.len()).max(slot_count);
    // The frame list grows only for the frames handed out here, never for a frame number an
    // object the file kept names past its list.
    let mut frames_needed = 0usize;
    for (index, layer) in objects {
        if !(0..=MAX_TEXT_INDEX).contains(index) {
            continue;
        }
        let text = format!("{}\r", layer.text.replace('\n', "\r"));
        let modes = txt2_mode_runs(layer);
        let at = *index as usize;
        // The older Photoshop's copy of this object (#6971), refitted like the numbered one
        // below. The entry's own text is the check, so a file a previous save left with a stale
        // copy beside a current `/1 /1` object is repaired here too.
        if let Some(entries) = td.as_mut() {
            let fixed = match entries.get(at) {
                Some(entry) if entry.path(&["Model", "Text"]).and_then(E::as_str) != Some(text.as_str()) => td_edited_object(entry, &text),
                _ => None,
            };
            if let Some(fixed) = fixed
                && let Some(slot) = entries.get_mut(at)
            {
                *slot = fixed;
                td_changed = true;
            }
            // And its character style, when it no longer says what the layer says: a style-only
            // edit (font, size, faux bold, …) left the old style here, and Photoshop reads it back.
            if let Some(entry) = entries.get_mut(at)
                && !td_style_matches(layer, entry, &td_fonts, dpi)
                && let Some(restyled) = td_restyled(entry, layer, &mut td_fonts, dpi)
            {
                *entry = restyled;
                td_changed = true;
            }
        }
        // A stub an earlier save wrote beside Photoshop's objects counts as no object at all, so
        // it is replaced like a missing one (below) and re-saving such a file repairs it, whether
        // or not the layer's text changed.
        let slot = prev_objects.get(at).filter(|o| !is_stub(o) || all_stubs);
        // Kept only while its style runs still say what the layer says (#8415): Photoshop reads
        // the character style from them, so a style-only edit (font, faux bold, size, …) must
        // restyle the object the way an edited one is, or the file's old style shows on reopen.
        let kept = slot.filter(|o| {
            let model = o.get("0");
            model.and_then(|m| m.get("0")).and_then(E::as_str) == Some(text.as_str()) && model.is_some_and(|m| txt2_style_matches(layer, m, &fonts, dpi))
        });
        // An edited object (#6968): the file's object at this slot with its text changed. It keeps
        // the file's structure — paragraph runs, the view naming its frame, the rest — with every
        // run array refitted to the new text. A bare `<< /0 << /0 text /6 runs >> >>` stub in
        // Photoshop's block (no paragraph runs, no view) made Photoshop quit while opening the file.
        let edited = kept.is_none().then(|| slot.and_then(|o| edited_object(o, &text))).flatten();
        // A new object (#7698): a layer the file's block has no object for (a type layer added
        // here) takes the shape of one of the file's own objects, refitted the same way, with its
        // view naming its own frame. A bare stub beside Photoshop's objects, its slot without a
        // frame in `/0 /8 /0`, made Photoshop and Photopea refuse the file. A slot whose object
        // can't be refitted keeps the frame that object was drawn in.
        let fresh = (kept.is_none() && edited.is_none())
            .then(|| {
                // Without a template, only a PhotoCraft-native block gets a fresh object; a file's
                // block keeps the stub it always got.
                if template.is_none() && !native {
                    return None;
                }
                let own = slot.and_then(|o| object_frame(o, true)).filter(|f| frame_count.is_some_and(|n| *f < n));
                let frame = match own {
                    Some(f) => f,
                    None if (frame_count.is_some() || template.is_none()) && taken.contains(&at) => {
                        while taken.contains(&next_free) {
                            next_free += 1;
                        }
                        if next_free > MAX_TEXT_INDEX as usize { at } else { next_free }
                    }
                    None => at,
                };
                // Prefer a file object as template (#7698); otherwise a point-text object with a
                // view naming its own frame so a PhotoCraft-native Txt2 still opens (#10308).
                let object = match template {
                    Some(template) => new_object(template, frame, &text)?,
                    None => fresh_point_text_object(frame, &text),
                };
                taken.insert(frame);
                frames_needed = frames_needed.max(frame.saturating_add(1));
                Some(object)
            })
            .flatten();
        let reuse = kept.is_some() || edited.is_some();
        let unchanged = kept.is_some();
        let mut object = kept.cloned().or(edited).or(fresh).unwrap_or_else(E::dict);
        let mut model = object.get("0").cloned().filter(|m| matches!(m, E::Dict(_))).unwrap_or_else(E::dict);
        // A new or edited object takes the layer's own style: Photoshop reads the character style
        // from these runs, so the template's (or the old text's) would show, and come back on
        // reopen. They are built on one of the object's own runs, every key Photoshop wrote kept;
        // without a template run, a minimal base is filled the same way (#10308).
        let styled = if unchanged {
            None
        } else {
            let file_base = (!is_stub(&object)).then(|| model.path(&["6", "0"]).and_then(E::as_array).and_then(<[E]>::first).cloned()).flatten();
            match file_base.or_else(|| native.then(minimal_txt2_style_run)) {
                Some(base) => txt2_style_runs(layer, &base, &mut fonts, dpi, seed_empty)?,
                None => None,
            }
        };
        // The file's own runs, moved out of the model (it gets the runs written below), so keeping
        // them copies nothing.
        let file_runs = if reuse && styled.is_none() {
            model
                .get_mut("6")
                .and_then(|r| r.get_mut("0"))
                .and_then(|r| match std::mem::replace(r, E::Array(Vec::new())) {
                    E::Array(runs) => Some(runs),
                    other => {
                        *r = other;
                        None
                    }
                })
                .and_then(|runs| with_modes(runs, &modes))
        } else {
            None
        };
        let runs = styled.or(file_runs).unwrap_or_else(|| {
            modes
                .iter()
                .map(|&(mode, len)| {
                    // `<< /0 << /0 << /0 () /6 << /0 0 /11 mode >> >> >> /1 len >>`.
                    let style = E::Dict(vec![("0".into(), E::Int(0)), ("11".into(), E::Int(mode))]);
                    let data = E::Dict(vec![("0".into(), E::String(String::new())), ("6".into(), style)]);
                    E::Dict(vec![("0".into(), E::Dict(vec![("0".into(), data)])), ("1".into(), E::Int(len as i64))])
                })
                .collect()
        });
        model.set("0", E::String(text));
        super::composition::write_glyph_runs(&mut model, layer);
        match model.get_mut("6") {
            Some(style_run @ E::Dict(_)) => style_run.set("0", E::Array(runs)),
            _ => model.set("6", E::Dict(vec![("0".into(), E::Array(runs))])),
        }
        object.set("0", model);
        if let Some(frame) = object_frame(&object, true) {
            frame_shapes.push((frame, &layer.shape));
        }
        if slots.len() <= at {
            slots.resize(at + 1, E::dict());
        }
        if let Some(slot) = slots.get_mut(at) {
            *slot = object;
        }
    }
    // The outer dictionary keeps whatever the block held (`/98` version, block extras, …), and
    // `/1` whatever it holds beside the text objects. A PhotoCraft-native block gets a frame list
    // (`/0 /8 /0`) so each object's view can name a frame (#10308, #7698); a file's block is never
    // given a `/0` or a frame list it didn't have (#2374).
    let mut outer = prev.clone().unwrap_or_else(|| {
        E::Dict(vec![
            ("98".into(), E::Dict(vec![("0".into(), E::Int(14))])),
            ("0".into(), E::Dict(vec![("8".into(), E::Dict(vec![("0".into(), E::Array(vec![]))]))])),
        ])
    });
    pad_frames(&mut outer, slots.len().max(frames_needed));
    // A path layer's frame holds its path; a layer taken off its path loses its path frame. An
    // unchanged path leaves the file's frame as it was, and so does a frame the file already had
    // more than one object drawn in (which layer's shape it should hold is unknown).
    let mut claims: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for (at, _) in &frame_shapes {
        *claims.entry(*at).or_default() += 1;
    }
    if let Some(E::Array(frames)) = outer.get_mut("0").and_then(|v| v.get_mut("8")).and_then(|v| v.get_mut("0")) {
        for (at, shape) in frame_shapes {
            if claims.get(&at) != Some(&1) {
                continue;
            }
            if let Some(entry) = frames.get_mut(at) {
                crate::psd_path::update_frame(entry, shape);
            }
        }
    }
    // Write the font list whenever it grew. Create `/0/1` only in a PhotoCraft-native block;
    // otherwise leave the file's `/0` alone (#2374).
    if fonts.len() != fonts_before
        && let Some(doc @ E::Dict(_)) = outer.get_mut("0")
    {
        match doc.get_mut("1") {
            Some(list @ E::Dict(_)) => list.set("0", E::Array(fonts)),
            _ if seed_empty => {
                doc.set("1", E::Dict(vec![("0".into(), E::Array(fonts))]));
            }
            _ => {}
        }
    }
    match outer.get_mut("1") {
        Some(objs @ E::Dict(_)) => objs.set("1", E::Array(slots)),
        _ => outer.set("1", E::Dict(vec![("1".into(), E::Array(slots))])),
    }
    // The older Photoshop's objects, whatever the loop fixed in them (an untouched list is left
    // exactly as the file has it, so the byte-for-byte return below still holds).
    if td_changed
        && let Some(entries) = td
        && let Some(objects @ E::Dict(_)) = outer.get_mut("DocumentObjects")
    {
        objects.set("TextObjects", E::Array(entries));
        if td_fonts.len() != td_fonts_before
            && let Some(set @ E::Dict(_)) = outer.get_mut("DocumentResources").and_then(|r| r.get_mut("FontSet"))
        {
            set.set("Resources", E::Array(td_fonts));
        }
    }
    // Nothing changed: the file's own bytes (writing them back would re-encode strings and numbers).
    if let (Some(bytes), Some(p)) = (previous, &prev)
        && *p == outer
    {
        return Ok(bytes.to_vec());
    }
    Ok(match outer {
        E::Dict(items) => ed::write_bare(&items),
        // Unreachable: `parse_txt2` and the fallback above both yield a dictionary.
        _ => ed::write_bare(&[]),
    })
}

// Photoshop's editable vertical Roman alignment and Tate-Chu-Yoko.
const UPRIGHT_ROMAN: i64 = 1;
const TATE_CHU_YOKO: i64 = 3;

#[derive(PartialEq, Eq)]
struct EngineRunStyle {
    automatic_kerning: bool,
    kern: i64,
    // Include the cell start to keep adjacent Tate-Chu-Yoko runs distinct.
    baseline_direction: Option<(i64, usize)>,
    no_break: bool,
}

/// EngineData style runs split wherever kerning or the vertical cell changes.
fn pair_runs(ed_text: &str, runs: &[TextRun], groups: &Groups) -> Vec<(usize, EngineRunStyle, usize)> {
    // Model run of each character (the trailing `\r` takes the last run).
    let mut owner = Vec::with_capacity(ed_text.len());
    let (mut ri, mut run_end) = (0usize, runs.first().map_or(0, |r| r.len));
    for (b, ch) in ed_text.char_indices() {
        while b >= run_end && ri + 1 < runs.len() {
            ri += 1;
            run_end = run_end.saturating_add(runs.get(ri).map_or(0, |r| r.len));
        }
        owner.push((ri, ch.len_utf16(), b));
    }
    let style = |i: usize| owner.get(i).and_then(|o| runs.get(o.0)).map(|r| &r.style);
    let mut out: Vec<(usize, EngineRunStyle, usize)> = Vec::new();
    for (j, &(ri, n, byte)) in owner.iter().enumerate() {
        let k = j.checked_sub(1).and_then(style).map_or(0, |s| kern_units(s.kern));
        // `false` marks character j - 2 manual: written when it is and its own kern (on j - 1)
        // doesn't say so already; harmless (and Photoshop's own form) next to a kern on j.
        let off = match j.checked_sub(2) {
            Some(p) => style(p).is_some_and(|s| manual(s) && (kern_units(s.kern) == 0 || k != 0)),
            None => k != 0,
        };
        let group = groups.at(byte);
        let baseline_direction = group.and_then(|g| {
            if g.cross {
                Some((TATE_CHU_YOKO, g.range.start))
            } else if g.kind == GroupKind::Stacked {
                Some((UPRIGHT_ROMAN, 0))
            } else {
                None
            }
        });
        let fields = EngineRunStyle {
            automatic_kerning: !off,
            kern: k,
            baseline_direction,
            no_break: group.is_some_and(|g| matches!(g.kind, GroupKind::Linear | GroupKind::Sideways)),
        };
        match out.last_mut() {
            Some(last) if last.0 == ri && last.1 == fields => last.2 += n,
            _ => out.push((ri, fields, n)),
        }
    }
    out
}

// PSD area type uses the path's enclosing rectangle. Point and path type have no box.
fn frame_bounds(shape: &TextShape) -> Option<[f32; 4]> {
    match shape {
        TextShape::Box { x, y, width, height } => Some([*x, *y, x + width, y + height]),
        TextShape::Area { path } => crate::area::path_bounds(path).map(|(x0, y0, x1, y1)| [x0 as f32, y0 as f32, x1 as f32, y1 as f32]),
        TextShape::Point | TextShape::Path { .. } => None,
    }
}

pub(super) fn alignment_fraction(align: TextAlign) -> f32 {
    match align {
        TextAlign::Center | TextAlign::JustifyCenter => 0.5,
        TextAlign::Right | TextAlign::JustifyRight => 1.0,
        _ => 0.0,
    }
}

/// Photoshop warps the paragraph frame. The shared renderer warps the laid-out lines.
/// Fit the export frame to those lines, retaining their original wrap width and baselines.
fn fit_warp_frame(copy: &mut TextLayer, [l, t, r, b]: [f32; 4], vertical: bool, k: f32) {
    let TextShape::Box { x, y, width, height } = copy.shape else { return };
    let (start, end, shift) = if vertical { (y - t, b - y - height, x + width - r) } else { (x - l, r - x - width, t - y) };
    copy.paragraphs = copy.paragraph_runs();
    for p in &mut copy.paragraphs {
        p.style.start_indent_pt += start / k;
        p.style.end_indent_pt += end / k;
    }
    copy.runs = copy.char_runs();
    for run in &mut copy.runs {
        run.style.baseline_shift_pt += shift / k;
    }
    copy.shape = TextShape::Box { x: l, y: t, width: r - l, height: b - t };
}

/// Fit an export copy around visible overflow and preserve breaks between vertical cells.
fn fit_to_layout(layer: &TextLayer, layout: &crate::TextLayout) -> Option<(TextLayer, std::collections::BTreeSet<usize>)> {
    let TextShape::Box { x, y, width, height } = layer.shape else { return None };
    let warped = crate::render::layout_warp(layout, layer.warp.as_ref()).is_some();
    if !warped && !layer.overflow_visible && layer.block_align == photocraft_doc::text::BlockAlign::Start {
        return None;
    }
    let mut bounds = layout.bounds()?;
    let (dx, dy) = layout.to_text(0.0, layout.block_offset);
    bounds[0] -= dx;
    bounds[2] -= dx;
    bounds[1] -= dy;
    bounds[3] -= dy;
    let paras = layer.paragraph_runs();
    let starts: Vec<_> = paras
        .iter()
        .scan(0usize, |at, para| {
            let start = *at;
            *at += para.len;
            Some(start)
        })
        .collect();
    let paragraph_at = |offset| &paras[starts.partition_point(|&start| start <= offset).saturating_sub(1)].style;
    let k = layout.px_per_pt.max(0.001);
    let inline = if layout.vertical { height } else { width };
    let mut ends: Vec<_> = layout.lines.iter().map(|line| line.x1).collect();
    for cluster in &layout.clusters {
        if let Some(end) = ends.get_mut(cluster.line) {
            *end = end.max(cluster.x + cluster.advance);
        }
    }
    let inline_needed = |advance: f32, inset: f32| {
        layout.lines.iter().enumerate().fold(0.0f32, |acc, (index, line)| {
            let paragraph = paragraph_at(line.range.start);
            let indents = (paragraph.start_indent_pt + paragraph.end_indent_pt) * k;
            // Trailing spaces before a frozen wrap still need room in Photoshop.
            acc.max((ends[index] - line.x0) * advance + indents + inset)
        })
    };
    let block_overflow = layout.lines.iter().any(|line| {
        if layout.vertical { line.baseline - layout.block_offset + line.descent > -x + 0.5 } else { line.baseline - layout.block_offset > y + height + 0.5 }
    });
    let mut copy = layer.clone();
    copy.block_align = photocraft_doc::text::BlockAlign::Start;
    copy.psd_raw = None;
    copy.overflow_visible = false;
    let finish = |mut copy: TextLayer| {
        if warped {
            fit_warp_frame(&mut copy, bounds, layout.vertical, k);
        }
        // Photoshop reanchors an offset paragraph frame on edit. Store a zero-based
        // box and apply its origin and the block alignment once in the layer transform.
        if let TextShape::Box { x, y, .. } = &mut copy.shape {
            copy.transform = copy.transform.mul(&Affine::translate(f64::from(*x + dx), f64::from(*y + dy)));
            *x = 0.0;
            *y = 0.0;
        }
        copy
    };
    let soft_breaks = || {
        layout.lines.iter().skip(1).map(|line| line.range.start).filter(|&at| {
            at > 0
                && at < layer.text.len()
                && layer.text.is_char_boundary(at)
                && layer.text.get(..at).and_then(|s| s.chars().next_back()).is_some_and(|c| !matches!(c, '\r' | '\n' | '\u{3}'))
        })
    };
    let fits = !block_overflow && inline_needed(1.0, 0.0) <= inline + 0.001;
    // Photoshop applies kinsoku to the literal punctuation, even at a boundary between
    // two cells already composed by the layouter. Retain that break in the editable copy.
    let cell_breaks = layout.vertical
        && soft_breaks().any(|at| {
            layout.comic_groups.at(at - 1).is_some_and(|group| group.kind == GroupKind::Upright && group.range.end == at)
                && layout.comic_groups.at(at).is_some_and(|group| group.kind == GroupKind::Upright && group.range.start == at)
        });
    if fits && !cell_breaks {
        return (warped || layout.block_offset != 0.0 || x != 0.0 || y != 0.0).then(|| (finish(copy), Default::default()));
    }
    // Photoshop uses the font's vertical advance; some CJK faces use more than one em.
    let vertical_advance = if layout.vertical && !fits {
        use skrifa::raw::TableProvider;
        let mut seen = std::collections::HashSet::new();
        layout
            .faces
            .iter()
            .filter(|face| seen.insert((face.font.data.id(), face.font.index)))
            .filter_map(|face| {
                let font = skrifa::FontRef::from_index(face.font.data.as_ref(), face.font.index).ok()?;
                Some(
                    f32::from(font.vmtx().ok()?.v_metrics().iter().map(|metric| metric.advance()).max()?)
                        / f32::from(font.head().ok()?.units_per_em()).max(1.0),
                )
            })
            .fold(1.0f32, f32::max)
    } else {
        1.0
    };
    // Leave one em for Photoshop's first-glyph ascent/descent in vertical paragraph frames.
    let vertical_inset = if layout.vertical && !fits { layout.faces.iter().map(|f| f.size_px).fold(0.0f32, f32::max) } else { 0.0 };
    let needed = if fits { inline } else { inline_needed(vertical_advance, vertical_inset) };
    let delta = if needed > inline + 0.001 { needed - inline + 1.0 } else { 0.0 };
    let breaks: std::collections::BTreeSet<_> = soft_breaks().collect();
    copy.text = layer.text.char_indices().fold(String::new(), |mut text, (at, ch)| {
        if breaks.contains(&at) {
            text.push('\n');
        }
        text.push(if ch == '\u{3}' { '\n' } else { ch });
        text
    });
    let mut at = 0;
    copy.runs = layer.char_runs();
    for run in &mut copy.runs {
        let end = at + run.len;
        // An inserted break inherits the preceding character, otherwise a following large font
        // changes the previous line's ascent and moves every subsequent line.
        run.len += breaks.range((std::ops::Bound::Excluded(at), std::ops::Bound::Included(end))).count();
        at = end;
    }
    copy.paragraphs = layout
        .lines
        .iter()
        .enumerate()
        .map(|(index, line)| {
            let mut style = paragraph_at(line.range.start).clone();
            if index > 0 && layout.lines[index - 1].paragraph == line.paragraph {
                style.space_before_pt = 0.0;
                style.first_line_indent_pt = 0.0;
            }
            let end = layout.lines.get(index + 1).map_or(layer.text.len(), |next| {
                if next.paragraph == line.paragraph {
                    style.space_after_pt = 0.0;
                }
                next.range.start
            });
            let factor = alignment_fraction(style.align);
            style.start_indent_pt -= factor * delta / k;
            style.end_indent_pt += factor * delta / k;
            let added = breaks.range((std::ops::Bound::Excluded(line.range.start), std::ops::Bound::Included(end))).count();
            ParagraphRun { len: end - line.range.start + added, style }
        })
        .collect();
    if !fits {
        copy.shape = if layout.vertical {
            let fitted = width.max(x + width - bounds[0] + 1.0 + vertical_inset);
            TextShape::Box { x: x + width - fitted, y, width: fitted, height: height + delta }
        } else {
            TextShape::Box { x, y, width: width + delta, height: height.max(bounds[3] - y + 1.0) }
        };
    }
    Some((finish(copy), breaks))
}

/// Updates (or creates) an EngineData tree for `layer`.
pub fn build_engine_data(layer: &TextLayer, template: Option<E>, dpi: f32) -> E {
    engine_data_for_layout(layer, template, dpi, &[], &Groups::for_text(&layer.text, layer.orientation == Orientation::Vertical, &layer.char_runs()))
}

pub(super) const HARD_KINSOKU: &str = "PhotoshopKinsokuHard";
// JIS Maximum categories and their keys in the per-layer and document resources.
pub(super) const HARD_KINSOKU_RULES: [(&str, &str, &str); 4] = [
    ("NoStart", "0", "!),.:;?]}¢—’”‰℃℉、。々〉》」』】〕ぁぃぅぇぉっゃゅょゎ゛゜ゝゞァィゥェォッャュョヮヵヶ・ーヽヾ！％），．：；？］｝"),
    ("NoEnd", "1", "([{£§‘“〈《「『【〒〔＃＄（＠［｛￥"),
    ("Keep", "2", "—‥…"),
    ("Hanging", "3", "、。，．"),
];

fn hard_kinsoku_resource() -> E {
    let fields = std::iter::once(("Name", HARD_KINSOKU)).chain(HARD_KINSOKU_RULES.map(|(name, _, rules)| (name, rules)));
    E::Array(vec![E::Dict(fields.map(|(key, value)| (key.into(), E::String(value.into()))).collect())])
}

pub(super) fn japanese_style_ranges(runs: &[TextRun], japanese_styles: &[bool]) -> Vec<std::ops::Range<usize>> {
    runs.iter()
        .zip(japanese_styles)
        .scan(0, |at, (run, &enabled)| {
            let start = *at;
            *at += run.len;
            Some((enabled, start..*at))
        })
        .filter_map(|(enabled, range)| enabled.then_some(range))
        .collect()
}

pub(super) fn paragraph_uses_mojikumi(japanese: &[std::ops::Range<usize>], start: usize, end: usize) -> bool {
    let run = japanese.partition_point(|range| range.end <= start);
    japanese.get(run).is_some_and(|range| range.start < end)
}

fn engine_data_for_layout(layer: &TextLayer, template: Option<E>, dpi: f32, japanese_styles: &[bool], groups: &Groups) -> E {
    let k = 72.0 / if dpi.is_finite() && dpi > 0.0 { dpi } else { 72.0 };
    let fresh = || E::Dict(vec![("EngineDict".into(), E::dict()), ("ResourceDict".into(), E::dict())]);
    // The template comes from the PSD: it may not be a dictionary or may lack `EngineDict`.
    let mut e = match template {
        Some(t @ E::Dict(_)) => t,
        _ => fresh(),
    };
    if !matches!(e.get("EngineDict"), Some(E::Dict(_))) {
        e.set("EngineDict", E::dict());
    }
    let runs = layer.char_runs();
    let paras = layer.paragraph_runs();
    let text = layer.text.replace('\n', "\r");
    let ed_text = format!("{text}\r");

    // Fonts: keep the template's font list and append new PostScript names.
    let mut fonts: Vec<String> = e
        .path(&["ResourceDict", "FontSet"])
        .and_then(E::as_array)
        .map(|a| a.iter().map(|f| f.get("Name").and_then(E::as_str).unwrap_or("").to_string()).collect())
        .unwrap_or_default();
    let mut font_index = |ps: String| match fonts.iter().position(|f| *f == ps) {
        Some(i) => i,
        None => {
            fonts.push(ps);
            fonts.len() - 1
        }
    };
    let mut sruns = Vec::new();
    let mut slens = Vec::new();
    for (ri, pair, n) in pair_runs(&ed_text, &runs, groups) {
        let Some(r) = runs.get(ri) else { continue };
        let fi = font_index(postscript_for(&r.style));
        let mut data = style_sheet_data(&r.style, fi, k);
        data.set("AutoKerning", E::Bool(pair.automatic_kerning));
        data.set("Kerning", E::Int(pair.kern));
        if let Some((direction, _)) = pair.baseline_direction {
            data.set("BaselineDirection", E::Int(direction));
        }
        if pair.no_break {
            data.set("NoBreak", E::Bool(true));
        }
        sruns.push(E::Dict(vec![("StyleSheet".into(), E::Dict(vec![("StyleSheetData".into(), data)]))]));
        slens.push(E::Int(n as i64));
    }
    let mut pruns = Vec::new();
    let mut plens = Vec::new();
    let mut at = 0usize;
    let mut pi = 0;
    let mut end = paras[0].len;
    let old_paragraphs = e.path(&["EngineDict", "ParagraphRun", "RunArray"]).and_then(E::as_array).unwrap_or_default();
    let composed_box = !japanese_styles.is_empty() && matches!(layer.shape, TextShape::Box { .. });
    let hard_is_first = ["ResourceDict", "DocumentResources"]
        .into_iter()
        .filter_map(|key| e.path(&[key, "KinsokuSet"]))
        .all(|set| set.as_array().and_then(|rules| rules.first()).and_then(|rule| rule.get("Name")).and_then(E::as_str) == Some(HARD_KINSOKU));
    let mut uses_hard_kinsoku = false;
    let scripts = CodePointMapData::<Script>::new();
    let japanese = japanese_style_ranges(&runs, japanese_styles);
    // Photoshop needs one record per hard paragraph, including the terminal
    // marker. Native style runs may span paragraphs; use the style at each start.
    for (index, paragraph) in ed_text.split_inclusive('\r').enumerate() {
        while at >= end && pi + 1 < paras.len() {
            pi += 1;
            end += paras[pi].len;
        }
        let mut record = old_paragraphs.get(index).filter(|data| matches!(data, E::Dict(_))).cloned().unwrap_or_else(E::dict);
        let mut sheet = record.get("ParagraphSheet").filter(|data| matches!(data, E::Dict(_))).cloned().unwrap_or_else(E::dict);
        let mut properties = sheet.get("Properties").filter(|data| matches!(data, E::Dict(_))).cloned().unwrap_or_else(E::dict);
        if let E::Dict(entries) = paragraph_properties(&paras[pi].style, k) {
            for (key, value) in entries {
                properties.set(&key, value);
            }
        }
        let japanese_paragraph = paragraph_uses_mojikumi(&japanese, at, at + paragraph.len());
        if japanese_paragraph && properties.get("MojiKumi").is_none() {
            properties.set("MojiKumi", E::Int(1));
        }
        if composed_box && properties.get("EveryLineComposer").is_none() {
            // The shared layouter fits one line at a time. Preserve an imported composer,
            // including an explicit composer with no Kinsoku selection.
            properties.set("EveryLineComposer", E::Bool(false));
            if hard_is_first
                && properties.get("Kinsoku").is_none()
                && (japanese_paragraph || paragraph.chars().any(|ch| matches!(scripts.get(ch), Script::Han | Script::Hiragana | Script::Katakana)))
            {
                properties.set("Kinsoku", E::Int(0));
                if properties.get("KinsokuOrder").is_none() {
                    properties.set("KinsokuOrder", E::Int(0));
                }
                uses_hard_kinsoku = true;
            }
        }
        if sheet.get("DefaultStyleSheet").is_none() {
            sheet.set("DefaultStyleSheet", E::Int(0));
        }
        sheet.set("Properties", properties);
        record.set("ParagraphSheet", sheet);
        pruns.push(record);
        plens.push(E::Int(utf16_len(paragraph)));
        at += paragraph.len();
    }
    let Some(dict) = e.get_mut("EngineDict") else {
        return fresh();
    };
    let mut editor = dict.get("Editor").cloned().unwrap_or_else(E::dict);
    editor.set("Text", E::String(ed_text));
    dict.set("Editor", editor);
    let mut pr = dict.get("ParagraphRun").cloned().unwrap_or_else(E::dict);
    pr.set("RunArray", E::Array(pruns));
    pr.set("RunLengthArray", E::Array(plens));
    if pr.get("IsJoinable").is_none() {
        pr.set("IsJoinable", E::Int(1));
    }
    dict.set("ParagraphRun", pr);
    let mut sr = dict.get("StyleRun").cloned().unwrap_or_else(E::dict);
    sr.set("RunArray", E::Array(sruns));
    sr.set("RunLengthArray", E::Array(slens));
    if sr.get("IsJoinable").is_none() {
        sr.set("IsJoinable", E::Int(2));
    }
    dict.set("StyleRun", sr);
    dict.set(
        "AntiAlias",
        E::Int(match layer.antialias {
            AntiAlias::None => 0,
            AntiAlias::Crisp => 1,
            AntiAlias::Strong => 2,
            AntiAlias::Smooth => 3,
            AntiAlias::Sharp => 4,
            // No Photoshop file confirms the platform modes' numbers here; the `AntA` descriptor
            // carries the exact mode, and Smooth is the closest.
            AntiAlias::Windows | AntiAlias::WindowsLcd => 3,
        }),
    );
    if dict.get("UseFractionalGlyphWidths").is_none() {
        dict.set("UseFractionalGlyphWidths", E::Bool(true));
    }
    // Type on a path keeps the path in its Txt2 frame and uses point type in EngineData.
    let box_bounds = frame_bounds(&layer.shape);
    let shape_type = i64::from(box_bounds.is_some());
    let mut photoshop = E::Dict(vec![("ShapeType".into(), E::Int(shape_type))]);
    match box_bounds {
        None => photoshop.set("PointBase", E::Array(vec![real(0.0), real(0.0)])),
        Some(b) => photoshop.set("BoxBounds", E::Array(b.iter().map(|v| real(*v)).collect())),
    }
    photoshop.set(
        "Base",
        E::Dict(vec![
            ("ShapeType".into(), E::Int(shape_type)),
            ("TransformPoint0".into(), E::Array(vec![real(1.0), real(0.0)])),
            ("TransformPoint1".into(), E::Array(vec![real(0.0), real(1.0)])),
            ("TransformPoint2".into(), E::Array(vec![real(0.0), real(0.0)])),
        ]),
    );
    // EngineData writing direction and procession, as Photoshop writes vertical type: 2 and 1
    // (horizontal: 0 and 0). The descriptor's `Ornt` agrees.
    let writing = if layer.orientation == Orientation::Vertical { 2 } else { 0 };
    let child = E::Dict(vec![
        ("ShapeType".into(), E::Int(shape_type)),
        ("Procession".into(), E::Int(i64::from(writing == 2))),
        ("Lines".into(), E::Dict(vec![("WritingDirection".into(), E::Int(writing)), ("Children".into(), E::Array(vec![]))])),
        ("Cookie".into(), E::Dict(vec![("Photoshop".into(), photoshop)])),
    ]);
    dict.set(
        "Rendered",
        E::Dict(vec![
            ("Version".into(), E::Int(1)),
            ("Shapes".into(), E::Dict(vec![("WritingDirection".into(), E::Int(writing)), ("Children".into(), E::Array(vec![child]))])),
        ]),
    );

    for key in ["ResourceDict", "DocumentResources"] {
        if key == "DocumentResources" && e.get(key).is_none() {
            let rd = e.get("ResourceDict").cloned().unwrap_or_else(E::dict);
            e.set(key, rd);
            continue;
        }
        let Some(rd) = e.get_mut(key) else { continue };
        let fontset = font_set(&fonts, rd.get("FontSet"));
        rd.set("FontSet", fontset);
        if uses_hard_kinsoku && rd.get("KinsokuSet").is_none() {
            rd.set("KinsokuSet", hard_kinsoku_resource());
        }
        if rd.get("StyleSheetSet").is_none() {
            let base = runs.first().map(|r| r.style.clone()).unwrap_or_default();
            rd.set(
                "StyleSheetSet",
                E::Array(vec![E::Dict(vec![("Name".into(), E::String("Normal RGB".into())), ("StyleSheetData".into(), style_sheet_data(&base, 0, k))])]),
            );
        }
        if rd.get("ParagraphSheetSet").is_none() {
            rd.set(
                "ParagraphSheetSet",
                E::Array(vec![E::Dict(vec![
                    ("Name".into(), E::String("Normal RGB".into())),
                    ("DefaultStyleSheet".into(), E::Int(0)),
                    ("Properties".into(), paragraph_properties(&ParagraphStyle::default(), k)),
                ])]),
            );
        }
        for (k2, v) in [("TheNormalStyleSheet", 0), ("TheNormalParagraphSheet", 0)] {
            if rd.get(k2).is_none() {
                rd.set(k2, E::Int(v));
            }
        }
    }
    e
}

/// The anti-aliasing mode for EngineData's `AntiAlias` number, as Photoshop writes it: 0 None,
/// 1 Crisp, 2 Strong, 3 Smooth, 4 Sharp. Other numbers (platform modes) are left to `AntA`.
pub(super) fn engine_antialias(n: f64) -> Option<AntiAlias> {
    Some(match n as i64 {
        0 => AntiAlias::None,
        1 => AntiAlias::Crisp,
        2 => AntiAlias::Strong,
        3 => AntiAlias::Smooth,
        4 => AntiAlias::Sharp,
        _ => return None,
    })
}

/// Builds the `TySh` block for `layer`, patching its current `psd_raw` when present.
/// `ink` is the layer's rendered bounds in text space (for `bounds`/`boundingBox`). `None` when
/// the block can't be written (see [`super::write_tysh`]): the layer then has no `TySh`, as for an
/// unreadable one, and PSD export writes it as pixels with a warning.
pub fn build_tysh(layer: &TextLayer, dpi: f32, ink: Option<[f32; 4]>) -> Option<Vec<u8>> {
    let groups = Groups::for_text(&layer.text, layer.orientation == Orientation::Vertical, &layer.char_runs());
    tysh_for_layout(layer, dpi, ink, &[], &groups)
}

/// Writes editable text using the composition chosen by the shared layouter.
pub fn build_layout_tysh(layer: &TextLayer, dpi: f32, layout: &crate::TextLayout) -> Option<Vec<u8>> {
    tysh_for_layout(layer, dpi, layout.bounds(), &layout.japanese_styles, &layout.comic_groups)
}

/// Arc keeps the chord at its inner edge (geom::warp::arc_grid). On reflow
/// Photoshop uses the font's lowest extent for an upward arc and the top of
/// the em box for a downward one. Paragraph type also includes its frame.
fn fit_arc_chord(copy: &mut TextLayer, layout: &crate::TextLayout, bounds: &mut [f32; 4]) {
    use crate::layout::{glyph_scale, nominal_ascent, vertical::sideways_baseline};
    use skrifa::raw::TableProvider;
    let Some(w) = &copy.warp else { return };
    if layout.vertical || !w.horizontal || w.style != "warpArc" || w.value == 0.0 || w.horizontal_distortion != 0.0 || w.vertical_distortion != 0.0 {
        return;
    }
    let [l, t, r, b] = *bounds;
    let delta = layout
        .glyphs
        .chunk_by(|a, b| a.face == b.face)
        .filter_map(|run| {
            let g = &run[0];
            let face = &layout.faces[g.face as usize];
            let style = &layout.styles[g.style as usize];
            let size = face.size_px * glyph_scale(style.vertical_scale);
            let baseline = g.y - style.baseline_shift_pt * layout.px_per_pt;
            if w.value > 0.0 {
                let font = skrifa::FontRef::from_index(face.font.data.as_ref(), face.font.index).ok()?;
                let head = font.head().ok()?;
                Some(baseline - size * f32::from(head.y_min()) / f32::from(head.units_per_em()).max(1.0) - b)
            } else {
                let cap = nominal_ascent(&face.font, &face.coords, 'H', size)?;
                let centre = sideways_baseline(&face.font, size, cap * 0.5);
                Some(t - baseline + centre + size * 0.5)
            }
        })
        .reduce(f32::max)
        .unwrap_or_default();
    // Keep the glyph radii and arc centre fixed by adjusting the chord on the export copy.
    let extra = if matches!(copy.shape, TextShape::Box { .. }) { delta.max(0.0) } else { delta };
    let (sin, cos) = (w.value.abs() * std::f32::consts::PI / 200.0).sin_cos();
    let inset = extra * sin;
    if inset == 0.0 || r <= l || 2.0 * inset >= r - l {
        return;
    }
    let scale = 1.0 - 2.0 * inset / (r - l);
    let shift = match &mut copy.shape {
        TextShape::Box { width, .. } => {
            *width *= scale;
            inset
        }
        TextShape::Point => {
            bounds[0] *= scale;
            bounds[2] *= scale;
            (l + r) * 0.5 * (1.0 - scale)
        }
        _ => return,
    };
    let dy = w.value.signum() * extra * (cos - 1.0);
    copy.transform = copy.transform.mul(&Affine::translate(f64::from(shift), f64::from(dy)));
    for p in &mut copy.paragraphs {
        p.style.start_indent_pt *= scale;
        p.style.end_indent_pt *= scale;
        p.style.first_line_indent_pt *= scale;
    }
    if copy.runs.is_empty() {
        copy.runs = copy.char_runs();
    }
    for run in &mut copy.runs {
        run.style.horizontal_scale = glyph_scale(run.style.horizontal_scale) * scale;
    }
}

/// Apply the measured paragraph fit and the editable styles to the same export copy.
pub fn prepare_text_for_psd(layer: &TextLayer, dpi: f32, layout: &crate::TextLayout, fonts: &mut crate::FontDb, build_composition: bool) -> Option<TextLayer> {
    let (mut fitted, breaks) =
        fit_to_layout(layer, layout).or_else(|| (layer.overflow_visible || layer.psd_raw.is_none()).then(|| (layer.clone(), Default::default())))?;
    let mut groups = layout.comic_groups.clone();
    groups.insert_breaks(&breaks);
    let projected = if build_composition { presentation::apply(&mut fitted, layout, fonts, &mut groups, &breaks) } else { None };
    let mut ink = layout.bounds();
    if let Some(bounds) = &mut ink {
        fit_arc_chord(&mut fitted, layout, bounds);
    }
    let tysh = tysh_for_layout(&fitted, dpi, ink, projected.as_deref().unwrap_or(&layout.japanese_styles), &groups)?;
    fitted.psd_raw = Some(std::sync::Arc::new(tysh));
    Some(fitted)
}

fn tysh_for_layout(layer: &TextLayer, dpi: f32, ink: Option<[f32; 4]>, japanese_styles: &[bool], groups: &Groups) -> Option<Vec<u8>> {
    let old = layer.psd_raw.as_deref().and_then(|d| parse_tysh(d));
    let template = old.as_ref().and_then(|t| engine_data(&t.text));
    let e = engine_data_for_layout(layer, template, dpi, japanese_styles, groups);
    let mut text = old.as_ref().map(|t| t.text.clone()).unwrap_or_else(|| Descriptor::new("TxLr"));
    let set = |d: &mut Descriptor, key: &str, v: D| match d.items.iter_mut().find(|(k, _)| k.is(key)) {
        Some(e) => e.1 = v,
        None => d.items.push((Id::new(key), v)),
    };
    set(&mut text, "Txt ", D::Text(UnicodeString::new_nul(&layer.text.replace('\n', "\r"))));
    if text.get("textGridding").is_none() {
        set(&mut text, "textGridding", enumv("textGridding", "None"));
    }
    set(&mut text, "Ornt", enumv("Ornt", if layer.orientation == Orientation::Vertical { "Vrtc" } else { "Hrzn" }));
    set(
        &mut text,
        "AntA",
        enumv(
            "Annt",
            match layer.antialias {
                AntiAlias::None => "Anno",
                AntiAlias::Sharp => "antiAliasSharp",
                AntiAlias::Crisp => "AnCr",
                AntiAlias::Strong => "AnSt",
                AntiAlias::Smooth => "AnSm",
                AntiAlias::Windows => "antiAliasPlatformGray",
                AntiAlias::WindowsLcd => "antiAliasPlatformLCD",
            },
        ),
    );
    let [l, t, r, b] = frame_bounds(&layer.shape).or(ink).unwrap_or_default();
    let rect = |cls: &str| {
        D::Descriptor(
            Descriptor::new(cls)
                .with("Left", D::UnitFloat { unit: *b"#Pnt", value: f64::from(l) })
                .with("Top ", D::UnitFloat { unit: *b"#Pnt", value: f64::from(t) })
                .with("Rght", D::UnitFloat { unit: *b"#Pnt", value: f64::from(r) })
                .with("Btom", D::UnitFloat { unit: *b"#Pnt", value: f64::from(b) }),
        )
    };
    set(&mut text, "bounds", rect("bounds"));
    set(&mut text, "boundingBox", rect("boundingBox"));
    set(&mut text, "EngineData", D::RawData(ed::write(&e)));
    let warp = match (&layer.warp, old.as_ref().and_then(|o| o.warp.clone())) {
        (Some(w), _) => Some(
            // Photoshop can discard the warp on reflow if the empty class name lacks its UTF-16 terminator.
            Descriptor { name: UnicodeString::new_nul(""), ..Descriptor::new("warp") }
                .with("warpStyle", enumv("warpStyle", &w.style))
                .with("warpValue", D::Double(f64::from(w.value)))
                .with("warpPerspective", D::Double(f64::from(w.horizontal_distortion)))
                .with("warpPerspectiveOther", D::Double(f64::from(w.vertical_distortion)))
                .with("warpRotate", enumv("Ornt", if w.horizontal { "Hrzn" } else { "Vrtc" })),
        ),
        (None, Some(old)) if enum_value(&old, "warpStyle").as_deref() == Some("warpNone") => Some(old),
        _ => None,
    };
    // Photoshop's trailing bounds: zeros for unwarped type, the text-space bounds when warped.
    let warped = warp.as_ref().is_some_and(|w| enum_value(w, "warpStyle").is_some_and(|s| s != "warpNone"));
    let bounds = if warped { [l, t, r, b] } else { [0.0; 4] };
    write_tysh(&TySh { transform: layer.transform, text, warp, bounds })
}

#[cfg(test)]
mod copy_budget_tests {
    use super::{CharStyle, E, TextLayer, td_restyled, txt2_style_runs};
    use photocraft_doc::text::TextRun;

    /// A style edit on a layer whose template holds an oversized value still writes the layer's
    /// style (from the compacted template), rather than giving up and keeping the old runs.
    #[test]
    fn an_oversized_template_still_takes_the_new_style() {
        let style = E::Dict(vec![("1".into(), E::Real(12.0)), ("99".into(), E::String("x".repeat(1 << 20)))]);
        let base = E::Dict(vec![("0".into(), E::Dict(vec![("0".into(), E::Dict(vec![("6".into(), style)]))])), ("1".into(), E::Int(1))]);
        // 100 single-letter runs alternating sizes: 100 copies of 1 MiB are past the budget.
        let text = "ab".repeat(50);
        let runs = (0..100).map(|i| TextRun { len: 1, style: CharStyle { size_pt: if i % 2 == 0 { 30.0 } else { 40.0 }, ..Default::default() } }).collect();
        let layer = TextLayer { text, runs, ..Default::default() };
        let out = txt2_style_runs(&layer, &base, &mut Vec::new(), 72.0, false).unwrap().expect("styled runs");
        assert!(out.len() >= 100);
        assert!(out.iter().all(|r| r.path(&["0", "0", "6", "99"]).is_none()));
        let size = |r: &E| {
            r.path(&["0", "0", "6", "1"]).and_then(|v| match v {
                E::Real(f) => Some(*f),
                E::Int(i) => Some(*i as f64),
                _ => None,
            })
        };
        assert_eq!(size(&out[0]), Some(30.0));
        assert_eq!(size(&out[1]), Some(40.0));
    }

    /// A template whose fill-colour dictionary is past the copy budget cannot be restyled without
    /// losing the colour: refused, not written colourless.
    #[test]
    fn an_oversized_fill_colour_refuses_the_restyle() {
        let paint = E::Dict(vec![("0".into(), E::Dict(vec![("99".into(), E::String("x".repeat(1 << 20)))]))]);
        let style = E::Dict(vec![("1".into(), E::Real(12.0)), ("53".into(), paint)]);
        let base = E::Dict(vec![("0".into(), E::Dict(vec![("0".into(), E::Dict(vec![("6".into(), style)]))])), ("1".into(), E::Int(1))]);
        let text = "ab".repeat(50);
        let runs = (0..100).map(|i| TextRun { len: 1, style: CharStyle { size_pt: if i % 2 == 0 { 30.0 } else { 40.0 }, ..Default::default() } }).collect();
        let layer = TextLayer { text, runs, ..Default::default() };
        assert_eq!(txt2_style_runs(&layer, &base, &mut Vec::new(), 72.0, false), Err(super::Txt2Error::FillColourDropped));
    }

    /// The legacy `TextObjects` copy: an oversized fill-colour dictionary is not compacted away, so
    /// the entry is left with the colour the file has instead of a colourless restyle.
    #[test]
    fn an_oversized_legacy_fill_colour_keeps_the_entry() {
        let colour = E::Dict(vec![("Color".into(), E::Dict(vec![("Pad".into(), E::String("x".repeat(1 << 20)))]))]);
        let features = E::Dict(vec![("FillColor".into(), colour)]);
        let run = E::Dict(vec![("RunData".into(), E::Dict(vec![("StyleSheet".into(), E::Dict(vec![("Features".into(), features)]))]))]);
        let entry = E::Dict(vec![("Model".into(), E::Dict(vec![("StyleRun".into(), E::Dict(vec![("RunArray".into(), E::Array(vec![run]))]))]))]);
        let text = "ab".repeat(50);
        let runs = (0..100).map(|i| TextRun { len: 1, style: CharStyle { size_pt: if i % 2 == 0 { 30.0 } else { 40.0 }, ..Default::default() } }).collect();
        let layer = TextLayer { text, runs, ..Default::default() };
        assert_eq!(td_restyled(&entry, &layer, &mut Vec::new(), 72.0), None);
    }
}
