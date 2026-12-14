use photocraft_doc::TextLayer;
use photocraft_doc::text::{CharStyle, Digits, TextRun};

use crate::TextEngine;
use crate::digits::{Context, styled};

fn drawn(text: &str, d: Digits) -> String {
    let mut ctx = Context::default();
    text.chars()
        .map(|ch| {
            let out = styled(ch, d, ctx);
            ctx.see(ch);
            out
        })
        .collect()
}

#[test]
fn contextual_digits_follow_the_last_letter() {
    // After Gujarati letters, Gujarati digits; after a Latin letter, Western again; punctuation
    // and spaces between don't reset the context.
    assert_eq!(drawn("ક 12, A 3", Digits::Contextual), "ક ૧૨, A 3");
    // Digits typed in one Indic script follow the context too.
    assert_eq!(drawn("क ૩", Digits::Contextual), "क ३");
    assert_eq!(drawn("३ and ૪", Digits::Western), "3 and 4");
    assert_eq!(drawn("क 12", Digits::AsTyped), "क 12");
}

fn layer(text: &str, digits: Digits) -> TextLayer {
    let style = CharStyle { font_family: "Inter".into(), size_pt: 24.0, digits, ..Default::default() };
    TextLayer { text: text.into(), runs: vec![TextRun { len: text.len(), style }], ..Default::default() }
}

/// A digit drawn in an Indic script is three UTF-8 bytes for the one typed: glyphs, clusters and
/// carets must still point into the layer's own text.
#[test]
fn indic_digits_keep_text_offsets() {
    let mut e = TextEngine::new();
    let src = "No 12 x\n34 y";
    let typed = e.layout(&layer(src, Digits::AsTyped), 72.0);
    let deva = e.layout(&layer(src, Digits::Devanagari), 72.0);
    let ids = |l: &crate::TextLayout| l.glyphs.iter().map(|g| g.id).collect::<Vec<_>>();
    assert_ne!(ids(&typed), ids(&deva), "the digits are drawn differently");
    for r in deva.glyph_ranges.iter().chain(deva.clusters.iter().map(|c| &c.range)) {
        assert!(src.get(r.clone()).is_some(), "{r:?} is not a range of the layer text");
    }
    let x_after = |l: &crate::TextLayout| l.clusters.iter().find(|c| c.range.start == 5).map(|c| c.x);
    assert!(x_after(&deva).is_some(), "the space after the digits keeps its offset");
    assert!(deva.caret(5).0 > deva.caret(3).0, "the caret moves across the digits");
}

#[test]
fn devanagari_extended_letters_set_the_context() {
    assert_eq!(drawn("\u{A8FE}12", Digits::Contextual), "\u{A8FE}१२");
}

/// Drawn Indic digits are left-to-right letters to the bidi algorithm; a paragraph of automatic
/// direction that opens with them still takes its direction from the typed text.
#[test]
fn indic_digits_keep_an_rtl_paragraph_rtl() {
    let mut e = TextEngine::new();
    let src = "12 אב";
    let x = |l: &crate::TextLayout, at: usize| l.clusters.iter().find(|c| c.range.start == at).map(|c| c.x).unwrap();
    let typed = e.layout(&layer(src, Digits::AsTyped), 72.0);
    let deva = e.layout(&layer(src, Digits::Devanagari), 72.0);
    let hebrew = src.find('א').unwrap();
    assert_eq!(x(&typed, 0) > x(&typed, hebrew), x(&deva, 0) > x(&deva, hebrew), "the digits stay on the same side of the word");
}
