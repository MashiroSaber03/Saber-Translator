//! Glyphs panel support: the characters a face maps (its `cmap`), Photoshop's "Show" categories,
//! and small glyph previews.

use parley::fontique::{FontStyle, FontWeight, FontWidth};
use photocraft_color::{ColorMode, PixelFormat, SampleType};
use photocraft_doc::TextLayer;
use photocraft_doc::text::{CharStyle, FontFeature, TextRun};
use photocraft_geom::Affine;
use skrifa::raw::TableProvider;
use skrifa::raw::tables::gsub::{SingleSubst, SubstitutionLookup, SubstitutionSubtables};
use skrifa::{GlyphId, MetadataProvider};

use crate::FontDb;

/// The Glyphs panel's "Show" categories, in menu order.
pub const CATEGORIES: &[&str] = &[
    "Entire Font",
    "Basic Latin",
    "Latin 1",
    "Latin Extended-A",
    "Latin Extended-B",
    "Greek",
    "Cyrillic",
    "Punctuation",
    "Numbers",
    "Currency",
    "Symbols",
    "Math Symbols",
    "Arrows",
    "Ornaments",
];

/// Whether `c` belongs to a [`CATEGORIES`] entry (unknown names match everything).
pub fn in_category(c: char, category: &str) -> bool {
    let u = c as u32;
    match category {
        "Basic Latin" => (0x20..=0x7E).contains(&u),
        "Latin 1" => (0xA0..=0xFF).contains(&u),
        "Latin Extended-A" => (0x100..=0x17F).contains(&u),
        "Latin Extended-B" => (0x180..=0x24F).contains(&u),
        "Greek" => (0x370..=0x3FF).contains(&u) || (0x1F00..=0x1FFF).contains(&u),
        "Cyrillic" => (0x400..=0x52F).contains(&u),
        "Punctuation" => {
            c.is_ascii_punctuation() && !matches!(c, '$' | '+' | '<' | '=' | '>' | '^' | '`' | '|' | '~')
                || matches!(u, 0xA1 | 0xA7 | 0xAB | 0xB6 | 0xB7 | 0xBB | 0xBF)
                || (0x2010..=0x2027).contains(&u)
                || (0x2030..=0x205E).contains(&u)
                || (0x2E00..=0x2E7F).contains(&u)
                || (0x3000..=0x303F).contains(&u)
        }
        "Numbers" => c.is_numeric() || (0x2150..=0x218F).contains(&u),
        "Currency" => matches!(c, '$' | '¢' | '£' | '¤' | '¥') || (0x20A0..=0x20CF).contains(&u),
        "Symbols" => {
            matches!(c, '©' | '®' | '°' | '¦' | '¨' | '¯' | '´' | '¸' | '™' | '℠' | '№' | '℮' | '^' | '`' | '|' | '~')
                || (0x2100..=0x214F).contains(&u)
                || (0x2300..=0x23FF).contains(&u)
                || (0x2500..=0x25FF).contains(&u)
        }
        "Math Symbols" => {
            matches!(c, '+' | '<' | '=' | '>' | '±' | '×' | '÷' | '¬' | 'µ' | '¹' | '²' | '³' | '¼' | '½' | '¾')
                || (0x2070..=0x209F).contains(&u)
                || (0x2200..=0x22FF).contains(&u)
                || (0x27C0..=0x27EF).contains(&u)
                || (0x2980..=0x2AFF).contains(&u)
        }
        "Arrows" => (0x2190..=0x21FF).contains(&u) || (0x27F0..=0x27FF).contains(&u) || (0x2900..=0x297F).contains(&u) || (0x2B00..=0x2BFF).contains(&u),
        "Ornaments" => (0x2600..=0x27BF).contains(&u) || (0x1F300..=0x1FAFF).contains(&u) || (0xE000..=0xF8FF).contains(&u),
        _ => true,
    }
}

impl FontDb {
    /// Character coverage of the exact named face used by the type tool.
    pub fn charmap_for_style(&mut self, style: &CharStyle) -> Vec<char> {
        let mut style = style.clone();
        self.select_named_face(&mut style);
        self.charmap(&style.font_family, style.weight, style.italic)
    }

    /// Characters mapped by the face of `family` nearest to `weight`/`italic`, ascending
    /// (controls and whitespace other than the space excluded). Empty for an unknown family.
    pub fn charmap(&mut self, family: &str, weight: u16, italic: bool) -> Vec<char> {
        let Some(info) = self.fcx.collection.family_by_name(family) else {
            return Vec::new();
        };
        let fonts = info.fonts();
        let Some(font) = fonts.iter().min_by_key(|f| {
            let it = !matches!(f.style(), parley::fontique::FontStyle::Normal);
            (u32::from(it != italic) * 10_000) + (f.weight().value() - f32::from(weight)).abs() as u32
        }) else {
            return Vec::new();
        };
        let Some(blob) = font.load(Some(&mut self.fcx.source_cache)) else {
            return Vec::new();
        };
        let Ok(fr) = skrifa::FontRef::from_index(blob.as_ref(), font.index()) else {
            return Vec::new();
        };
        let mut out: Vec<char> = fr
            .charmap()
            .mappings()
            .filter(|(_, g)| g.to_u32() != 0)
            .filter_map(|(u, _)| char::from_u32(u))
            .filter(|c| *c == ' ' || !(c.is_control() || c.is_whitespace() || ('\u{FE00}'..='\u{FE0F}').contains(c)))
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }
}

/// A glyph may be reachable through several features. Prefer the named sets that
/// Photoshop can reapply on reflow, keeping indexed alternates for the other glyphs.
fn alternate_features() -> impl Iterator<Item = String> {
    (1..=20).map(|n| format!("ss{n:02}")).chain(["salt".to_string(), "aalt".to_string()])
}

/// Whether `tag` is one of the features [`FontDb::glyph_alternates`] reads.
pub fn is_alternate_feature(tag: &str) -> bool {
    alternate_features().any(|t| t == tag)
}

impl FontDb {
    /// The alternates of `c` in the face `style` selects: for each, the feature setting that shapes `c` as that
    /// alternate (`aalt`, `salt` or a stylistic set; an alternate substitution's value picks its n-th glyph). Each
    /// alternate glyph is listed once, under the first feature that reaches it, and never the glyph `c` maps to.
    /// Empty when the face has no alternates for `c`, does not map it, or cannot be read.
    pub fn glyph_alternates(&mut self, style: &CharStyle, c: char) -> Vec<FontFeature> {
        let mut style = style.clone();
        self.select_named_face(&mut style);
        let family = if style.font_family.is_empty() || !self.has_family(&style.font_family) { crate::fonts::DEFAULT_FAMILY } else { &style.font_family };
        let Some(info) = self.fcx.collection.family_by_name(family) else {
            return Vec::new();
        };
        let italic = if style.italic { FontStyle::Italic } else { FontStyle::Normal };
        let Some(font) = info.match_font(FontWidth::default(), italic, FontWeight::new(f32::from(style.weight.clamp(1, 1000))), true) else {
            return Vec::new();
        };
        let Some(blob) = font.load(Some(&mut self.fcx.source_cache)) else {
            return Vec::new();
        };
        let Ok(font) = skrifa::FontRef::from_index(blob.as_ref(), font.index()) else {
            return Vec::new();
        };
        alternates_in(&font, c)
    }
}

/// The alternates of `c` in `font` ([`FontDb::glyph_alternates`]).
fn alternates_in(font: &skrifa::FontRef<'_>, c: char) -> Vec<FontFeature> {
    let Some(glyph) = font.charmap().map(c).filter(|g| g.to_u32() != 0) else {
        return Vec::new();
    };
    let Ok(gsub) = font.gsub() else { return Vec::new() };
    let (Ok(features), Ok(lookups)) = (gsub.feature_list(), gsub.lookup_list()) else {
        return Vec::new();
    };
    let mut seen = vec![glyph.to_u32()];
    let mut out = Vec::new();
    for tag in alternate_features() {
        // A feature can have a record per script and language system; their lookups are read together, once each.
        let mut indices: Vec<u16> = features
            .feature_records()
            .iter()
            .filter(|record| record.feature_tag().to_string() == tag)
            .filter_map(|record| record.feature(features.offset_data()).ok())
            .flat_map(|feature| feature.lookup_list_indices().iter().map(|i| i.get()).collect::<Vec<_>>())
            .collect();
        indices.sort_unstable();
        indices.dedup();
        // The feature's lookups run in order, each on what the one before it left, as a shaper runs them: (the
        // feature value, once an alternate substitution has picked one, the glyph so far).
        let mut states: Vec<(Option<u16>, u32)> = vec![(None, glyph.to_u32())];
        for index in indices {
            let Ok(lookup) = lookups.lookups().get(usize::from(index)) else { continue };
            let mut next = Vec::new();
            for (value, g) in states {
                match (substitute(&lookup, GlyphId::new(g)), value) {
                    (Substitute::None, _) => next.push((value, g)),
                    (Substitute::Single(s), _) => next.push((value, s)),
                    // A value past the end of the set leaves the glyph as it is.
                    (Substitute::Alternates(set), Some(v)) => {
                        next.push((value, usize::from(v).checked_sub(1).and_then(|i| set.get(i)).copied().unwrap_or(g)));
                    }
                    (Substitute::Alternates(set), None) => {
                        next.extend(set.iter().enumerate().filter_map(|(n, a)| u16::try_from(n + 1).ok().map(|v| (Some(v), *a))));
                    }
                }
            }
            next.dedup();
            states = next;
        }
        for (value, g) in states {
            if !seen.contains(&g) {
                seen.push(g);
                // A single substitution applies at any value (1).
                out.push(FontFeature { tag: tag.clone(), value: value.unwrap_or(1) });
            }
        }
    }
    out
}

/// What one lookup does to a glyph.
enum Substitute {
    /// The lookup does not cover the glyph.
    None,
    /// A single substitution: the glyph it becomes.
    Single(u32),
    /// An alternate substitution: its alternates, the n-th picked by feature value n.
    Alternates(Vec<u32>),
}

/// What `lookup` substitutes for `glyph`.
fn substitute(lookup: &SubstitutionLookup<'_>, glyph: GlyphId) -> Substitute {
    match lookup.subtables() {
        Ok(SubstitutionSubtables::Single(tables)) => {
            for table in tables.iter().flatten() {
                let substitute = match &table {
                    SingleSubst::Format1(t) => {
                        t.coverage().ok().and_then(|c| c.get(glyph)).map(|_| (glyph.to_u32() as i32 + i32::from(t.delta_glyph_id())).rem_euclid(65_536) as u32)
                    }
                    SingleSubst::Format2(t) => t
                        .coverage()
                        .ok()
                        .and_then(|c| c.get(glyph))
                        .and_then(|i| t.substitute_glyph_ids().get(usize::from(i)))
                        .map(|g| u32::from(g.get().to_u16())),
                };
                if let Some(substitute) = substitute {
                    return Substitute::Single(substitute);
                }
            }
            Substitute::None
        }
        Ok(SubstitutionSubtables::Alternate(tables)) => {
            for table in tables.iter().flatten() {
                if let Some(set) = table.coverage().ok().and_then(|c| c.get(glyph)).and_then(|i| table.alternate_sets().get(usize::from(i)).ok()) {
                    return Substitute::Alternates(set.alternate_glyph_ids().iter().map(|g| u32::from(g.get().to_u16())).collect());
                }
            }
            Substitute::None
        }
        _ => Substitute::None,
    }
}

/// An 8-bit coverage preview of one character in a `px`-pixel em box, centred horizontally on
/// the baseline at 80 % of the box: (width = height = `px`, alpha bytes).
pub fn preview(engine: &mut crate::TextEngine, style: &CharStyle, c: char, px: u32) -> (u32, Vec<u8>) {
    let px = px.clamp(4, 512);
    let text = c.to_string();
    let mut st = style.clone();
    st.size_pt = px as f32 * 0.72;
    st.underline = false;
    st.emphasis = false;
    st.strikethrough = false;
    st.tracking = 0.0;
    st.baseline_shift_pt = 0.0;
    let layer = TextLayer { runs: vec![TextRun { len: text.len(), style: st }], text, ..Default::default() };
    let layout = engine.layout(&layer, 72.0);
    let w = layout.bounds().map_or(0.0, |b| b[2] - b[0]);
    let x0 = layout.bounds().map_or(0.0, |b| b[0]);
    let tx = (px as f32 - w) / 2.0 - x0;
    let fmt = PixelFormat::new(ColorMode::Rgb, SampleType::U8, true);
    let r = crate::render::rasterize_warped(
        &layout,
        &Affine::translate(f64::from(tx), f64::from(px as f32 * 0.78)),
        fmt,
        photocraft_doc::text::AntiAlias::Smooth,
        None,
    );
    let mut rgba = vec![[0u8; 4]; (px * px) as usize];
    r.surface.read_rgba8_into(photocraft_geom::Rect::new(0, 0, px as i32, px as i32), &mut rgba);
    (px, rgba.into_iter().map(|p| p[3]).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_charmap_and_categories() {
        let mut db = FontDb::new();
        let cm = db.charmap(crate::fonts::DEFAULT_FAMILY, 400, false);
        assert!(cm.len() > 500, "{}", cm.len());
        assert!(cm.contains(&'A') && cm.contains(&'€') && cm.contains(&' '));
        assert!(!cm.contains(&'\n'));
        assert!(db.charmap("No Such Family", 400, false).is_empty());
        let latin: Vec<char> = cm.iter().copied().filter(|c| in_category(*c, "Basic Latin")).collect();
        assert_eq!(latin.len(), 95);
        assert!(in_category('€', "Currency") && in_category('—', "Punctuation") && in_category('→', "Arrows"));
        assert!(!in_category('A', "Punctuation") && in_category('A', "Entire Font"));
    }

    #[test]
    fn equivalent_alternate_uses_the_editable_stylistic_set_once() {
        let mut db = FontDb::new();
        let st = CharStyle { font_family: crate::fonts::DEFAULT_FAMILY.into(), ..Default::default() };
        // Inter exposes Adieresis.ss07 through both ss07 and aalt.
        let features = db.glyph_alternates(&st, 'Ä');
        assert_eq!(features.len(), 1);
        assert_eq!((features[0].tag.as_str(), features[0].value), ("ss07", 1));
    }

    #[test]
    fn alternates_follow_a_substitution_into_later_lookups() {
        let mut db = FontDb::new();
        let st = CharStyle { font_family: crate::fonts::DEFAULT_FAMILY.into(), ..Default::default() };
        // The bundled face's `aalt` first substitutes U+015E with another glyph, and a later lookup holds that glyph's
        // alternates: the second one is reached only by following the first substitution.
        let chained = db.glyph_alternates(&st, '\u{015E}');
        assert!(chained.iter().any(|f| f.tag == "aalt" && f.value > 1), "{chained:?}");
        // A glyph whose alternates sit directly in an alternate substitution keeps them.
        assert!(!db.glyph_alternates(&st, '1').is_empty());
    }

    #[test]
    fn preview_draws_ink() {
        let mut eng = crate::TextEngine::new();
        let st = CharStyle { font_family: crate::fonts::DEFAULT_FAMILY.into(), ..Default::default() };
        let (n, a) = preview(&mut eng, &st, 'W', 32);
        assert_eq!((n, a.len()), (32, 32 * 32));
        let ink: u32 = a.iter().map(|&v| u32::from(v)).sum();
        assert!(ink > 20 * 255, "{ink}");
        let (_, sp) = preview(&mut eng, &st, ' ', 32);
        assert!(sp.iter().all(|&v| v == 0));
    }
}
