use super::paragraphs::quote;
use super::vertical::VERTICAL_METRICS;
use super::{
    Caps, CharStyle, Cow, FontBaseline, FontDb, FontFamily, FontFeatures, FontStyle, FontVariations, FontWeight, Kerning, RunBrush, StyleProperty, Tag,
    VerticalForm,
};
use parley::PositionedLayoutItem;

/// Photoshop synthesizes small caps for faces without an OpenType `smcp` table. Keep the same
/// readable hierarchy for every font instead of silently rendering lowercase text unchanged.
pub(super) const SYNTHETIC_SMALL_CAPS_SCALE: f32 = 0.7;

/// Photoshop's default superscript / subscript size and position (Type preferences, stored in a
/// PSD's text resources as `SuperscriptSize` .583, `SuperscriptPosition` .333 and their
/// `Subscript` twins): the run is drawn at 58.3% of its size and moved by 33.3% of its size.
pub(super) const SCRIPT_SIZE: f32 = 0.583;

const SCRIPT_POSITION: f32 = 0.333;

pub(super) fn script_shift(baseline: FontBaseline, size_pt: f32) -> f32 {
    match baseline {
        FontBaseline::Normal => 0.0,
        FontBaseline::Superscript => SCRIPT_POSITION * size_pt,
        FontBaseline::Subscript => -SCRIPT_POSITION * size_pt,
    }
}

/// The style a run is drawn with: superscript and subscript shrink it and shift its baseline.
pub(super) fn drawn_style(s: &mut CharStyle) {
    if s.baseline != FontBaseline::Normal {
        s.baseline_shift_pt += script_shift(s.baseline, s.size_pt);
        s.size_pt *= SCRIPT_SIZE;
    }
}

/// The rendering path for a `SmallCaps` character style.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SmallCapsMode {
    None,
    OpenType,
    Synthetic,
}

/// Whether the style's selected face has an `smcp` feature (a font load and GSUB parse).
pub(super) fn probe_smcp(fonts: &mut FontDb, style: &CharStyle) -> bool {
    #[cfg(test)]
    SMCP_PROBES.with(|c| c.set(c.get() + 1));
    fonts.selected_face_has_feature(&style.font_family, style.weight, style.italic, Tag::new(b"smcp"))
}

#[cfg(test)]
thread_local! {
    pub(super) static SMCP_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) fn small_caps_mode(caps: Caps, face_has_smcp: bool) -> SmallCapsMode {
    match caps {
        Caps::SmallCaps if face_has_smcp => SmallCapsMode::OpenType,
        Caps::SmallCaps => SmallCapsMode::Synthetic,
        _ => SmallCapsMode::None,
    }
}

/// OpenType feature settings of a character style (CSS `font-feature-settings` items).
pub(super) fn feature_list(st: &CharStyle, small_caps: SmallCapsMode, form: Option<VerticalForm>) -> Vec<String> {
    let mut feats: Vec<String> = Vec::new();
    // Optical and manual kerning replace the font's kerning table; a character with a manual
    // kern is manually kerned whatever its mode (as in Photoshop).
    if st.kerning != Kerning::Metrics || st.kern != 0.0 {
        feats.push("\"kern\" 0".into());
    }
    if !st.ligatures {
        feats.push("\"liga\" 0".into());
        feats.push("\"clig\" 0".into());
    }
    if st.discretionary_ligatures {
        feats.push("\"dlig\" 1".into());
    }
    if small_caps == SmallCapsMode::OpenType {
        feats.push("\"smcp\" 1".into());
    }
    let upright = form == Some(VerticalForm::Upright);
    let explicit_width =
        st.features.iter().any(|f| f.tag == "palt" || (f.value != 0 && matches!(f.tag.as_str(), "halt" | "fwid" | "hwid" | "twid" | "qwid" | "pwid")));
    if !upright && !explicit_width {
        feats.push("\"palt\" 1".into());
    }
    for f in &st.features {
        if f.tag.len() == 4
            && f.tag.is_ascii()
            && (form.is_none() || !matches!(f.tag.as_str(), "vert" | "vrt2"))
            && !(form.is_some() && VERTICAL_METRICS.contains(&f.tag.as_str()))
            && !(upright && matches!(f.tag.as_str(), "palt" | "halt"))
        {
            feats.push(format!("\"{}\" {}", f.tag, f.value));
        }
    }
    if let Some(form) = form {
        feats.push(if form == VerticalForm::Sideways { "\"vert\" 0" } else { "\"vert\" 1" }.into());
        feats.push("\"vrt2\" 0".into());
    }
    feats
}

/// The font variations for a run: the explicit axis values, plus `opsz` at the type size when the
/// style doesn't set it (as CSS `font-optical-sizing: auto`). A font without an `opsz` axis
/// ignores it.
pub(crate) fn variation_axes(st: &CharStyle) -> impl Iterator<Item = (&str, f32)> {
    let optical_size = (st.size_pt.is_finite() && !st.variations.iter().any(|v| v.axis == "opsz")).then_some(("opsz", st.size_pt.max(0.01)));
    st.variations.iter().filter(|v| v.axis.len() == 4 && v.axis.is_ascii() && v.value.is_finite()).map(|v| (v.axis.as_str(), v.value)).chain(optical_size)
}

pub(super) fn variation_list(st: &CharStyle) -> Vec<String> {
    variation_axes(st).map(|(axis, value)| format!("\"{axis}\" {value}")).collect()
}

pub(super) fn style_props(
    st: &CharStyle,
    k: f32,
    fallback: &[String],
    idx: u32,
    small_caps: SmallCapsMode,
    vertical: bool,
) -> Vec<StyleProperty<'static, RunBrush>> {
    let px = (st.size_pt * k).max(0.01);
    let mut fam: Vec<String> = Vec::new();
    if !st.font_family.is_empty() {
        fam.push(quote(&st.font_family));
    }
    // Serif runs fall back to a Mincho face for Japanese (craft-fonts), others to a Gothic one.
    if crate::craft_fonts::is_serif_family(&st.font_family) {
        fam.extend(crate::craft_fonts::mincho_first(fallback).iter().map(|f| quote(f)));
    } else {
        fam.extend(fallback.iter().map(|f| quote(f)));
    }
    fam.push("sans-serif".into());
    let feats = feature_list(st, small_caps, vertical.then_some(VerticalForm::Sideways));
    let vars = variation_list(st);
    vec![
        StyleProperty::FontFamily(FontFamily::Source(Cow::Owned(fam.join(", ")))),
        StyleProperty::FontSize(px),
        StyleProperty::FontWeight(FontWeight::new(st.weight.clamp(1, 1000) as f32)),
        StyleProperty::FontStyle(if st.italic { FontStyle::Italic } else { FontStyle::Normal }),
        StyleProperty::FontFeatures(FontFeatures::Source(Cow::Owned(feats.join(", ")))),
        StyleProperty::FontVariations(FontVariations::Source(Cow::Owned(vars.join(", ")))),
        StyleProperty::LetterSpacing(st.tracking / 1000.0 * px),
        StyleProperty::Underline(st.underline),
        StyleProperty::Strikethrough(st.strikethrough),
        StyleProperty::Brush(RunBrush(idx, VerticalForm::Sideways)),
        StyleProperty::Locale(st.language.as_deref().and_then(|l| parley::fontique::Language::parse(l).ok())),
    ]
}

/// Whether to embolden a face synthetically. Font matching (fontique) asks for it whenever the
/// requested weight is above the face's, so Regular (400) from a family with only W3 (300) and W6
/// (600), like Hiragino Mincho ProN, came out as a smeared bold W3. Like Photoshop and CSS, only
/// a bold request (≥ 600) on a face that isn't bold (≤ 500) is emboldened; anything else uses the
/// nearest face as it is (Faux Bold stays a separate, explicit style).
pub(crate) fn synthetic_bold(matcher_says: bool, requested: u16, face_weight: f32) -> bool {
    matcher_says && requested >= 600 && face_weight <= 500.0
}

/// Nominal height above the Roman baseline for the actual face and variation.
pub(crate) fn nominal_ascent(fd: &parley::FontData, coords: &[i16], ascender: char, size: f32) -> Option<f32> {
    use skrifa::MetadataProvider;
    let font = skrifa::FontRef::from_index(fd.data.as_ref(), fd.index).ok()?;
    let coords: Vec<_> = coords.iter().map(|&c| skrifa::instance::NormalizedCoord::from_bits(c)).collect();
    let loc = skrifa::instance::LocationRef::new(&coords);
    let size = skrifa::instance::Size::new(size);
    let height = font.charmap().map(ascender).and_then(|g| font.glyph_metrics(size, loc).bounds(g)).map(|b| b.y_max);
    Some(height.unwrap_or_else(|| {
        let m = font.metrics(size, loc);
        m.cap_height.unwrap_or(m.ascent * 0.75)
    }))
}

/// The tallest nominal ascender: lowercase 'd' horizontally, uppercase 'H' vertically.
/// Character proportions change the ink and advances, but not the frame's first baseline.
pub(super) fn first_ascent(line: &parley::Line<'_, RunBrush>, ascender: char, styles: &[CharStyle], px_per_pt: f32) -> Option<f32> {
    line.items()
        .filter_map(|item| {
            let PositionedLayoutItem::GlyphRun(glyphs) = item else { return None };
            let run = glyphs.run();
            let size = styles.get(glyphs.style().brush.0 as usize).map_or(run.font_size(), |st| st.size_pt * px_per_pt);
            nominal_ascent(run.font(), run.normalized_coords(), ascender, size)
        })
        .reduce(f32::max)
}

/// Hangul (syllables and jamo).
fn is_hangul(c: char) -> bool {
    matches!(c, '\u{1100}'..='\u{11FF}' | '\u{3130}'..='\u{318F}' | '\u{A960}'..='\u{A97F}' | '\u{AC00}'..='\u{D7AF}' | '\u{D7B0}'..='\u{D7FF}')
}

/// The byte ranges of `text` made of Hangul, each as long as it runs.
pub(crate) fn hangul_runs(text: &str) -> Vec<std::ops::Range<usize>> {
    let mut runs: Vec<std::ops::Range<usize>> = Vec::new();
    for (i, c) in text.char_indices().filter(|&(_, c)| is_hangul(c)) {
        match runs.last_mut() {
            Some(r) if r.end == i => r.end = i + c.len_utf8(),
            _ => runs.push(i..i + c.len_utf8()),
        }
    }
    runs
}
