//! Digit style: the digits a style's 0–9 are drawn with (Western, or an Indic script's). The
//! layer's text keeps the digits as typed; only the shaped paragraph text changes.

use photocraft_doc::text::Digits;

/// The Indic blocks U+0900–U+0D7F are 128 code points each, with their digits at +0x66.
const INDIC_FIRST: u32 = 0x0900;
const INDIC_END: u32 = 0x0D80;
const DIGITS_AT: u32 = 0x66;

/// The block start of an Indic script's digits, for a style naming one.
fn block_of(d: Digits) -> Option<u32> {
    Some(match d {
        Digits::Devanagari => 0x0900,
        Digits::Bengali => 0x0980,
        Digits::Gurmukhi => 0x0A00,
        Digits::Gujarati => 0x0A80,
        Digits::Odia => 0x0B00,
        Digits::Tamil => 0x0B80,
        Digits::Telugu => 0x0C00,
        Digits::Kannada => 0x0C80,
        Digits::Malayalam => 0x0D00,
        Digits::AsTyped | Digits::Western | Digits::Contextual => return None,
    })
}

/// The value 0–9 of a Western or Indic digit.
fn digit_value(ch: char) -> Option<u32> {
    let c = ch as u32;
    if ch.is_ascii_digit() {
        return Some(c - '0' as u32);
    }
    let off = c.checked_sub(INDIC_FIRST)? % 0x80;
    ((INDIC_FIRST..INDIC_END).contains(&c) && (DIGITS_AT..DIGITS_AT + 10).contains(&off)).then(|| off - DIGITS_AT)
}

/// For a letter, `Some` of its Indic block (`None` inside for any other script's letter); `None`
/// for a non-letter (digit, punctuation, space), which leaves the context as it is.
fn letter_block(ch: char) -> Option<Option<u32>> {
    if !ch.is_alphabetic() {
        return None;
    }
    let c = ch as u32;
    if (0xA8E0..0xA900).contains(&c) {
        // Devanagari Extended.
        return Some(Some(0x0900));
    }
    Some((INDIC_FIRST..INDIC_END).contains(&c).then_some(c & !0x7F))
}

/// Whether the first letter of `text` is of a right-to-left script (Hebrew, Arabic and their
/// neighbours), as the bidi algorithm would find it in the typed text. Digits drawn in an Indic
/// script are left-to-right letters to it, so a paragraph that opens with them takes its
/// direction from the typed text instead.
pub(crate) fn starts_rtl(text: &str) -> bool {
    text.chars().find(|c| c.is_alphabetic()).is_some_and(|c| {
        let c = c as u32;
        (0x0590..0x0900).contains(&c)
            || (0xFB1D..0xFE00).contains(&c)
            || (0xFE70..0xFF00).contains(&c)
            || (0x10800..0x11000).contains(&c)
            || (0x1E800..0x1F000).contains(&c)
    })
}

/// The last letter's script, followed through a paragraph for [`Digits::Contextual`].
#[derive(Clone, Copy, Default)]
pub(crate) struct Context(Option<u32>);

impl Context {
    /// Notes `ch` (as typed), which may be a letter that sets the context.
    pub(crate) fn see(&mut self, ch: char) {
        if let Some(block) = letter_block(ch) {
            self.0 = block;
        }
    }
}

/// `ch` as style `d` draws it after the letters `ctx` has seen.
pub(crate) fn styled(ch: char, d: Digits, ctx: Context) -> char {
    if d == Digits::AsTyped {
        return ch;
    }
    let Some(v) = digit_value(ch) else {
        return ch;
    };
    let block = match d {
        Digits::Western => None,
        Digits::Contextual => ctx.0,
        _ => block_of(d),
    };
    let c = match block {
        Some(b) => b + DIGITS_AT + v,
        None => '0' as u32 + v,
    };
    char::from_u32(c).unwrap_or(ch)
}
