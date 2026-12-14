//! A caret's pending style is view state; inserted runs still travel through `type.edit`.
//! Styled Copy/Cut while editing keeps character runs in-app (#18251).
use craft::text::ui::editor::{EditKind, TextSelection};

use super::options_bar::styles_at;
use super::{LayerId, PhotocraftApp, json, text_layer};
use crate::state::{StyledTextClipboard, TypeInsertionStyle};

pub(super) fn pending(app: &PhotocraftApp) -> Option<&TypeInsertionStyle> {
    let ed = app.ui.text_edit.as_ref()?;
    let p = app.ui.type_insertion_style.as_ref()?;
    let st = app.session.active()?;
    (st.doc.id.0 == p.document && ed.layer == p.layer && ed.session == p.session && ed.caret == ed.anchor && ed.caret == p.caret && st.revision == p.revision)
        .then_some(p)
}

/// Backspace/Delete select the removed character before replacing it; the typing font survives that.
fn pending_across_deletion(app: &PhotocraftApp, start: usize, end: usize, kind: EditKind) -> Option<TypeInsertionStyle> {
    if kind != EditKind::Deleted {
        return None;
    }
    let ed = app.ui.text_edit.as_ref()?;
    let p = app.ui.type_insertion_style.as_ref()?;
    let st = app.session.active()?;
    (st.doc.id.0 == p.document && ed.layer == p.layer && ed.session == p.session && st.revision == p.revision && (p.caret == start || p.caret == end))
        .then(|| p.clone())
}

pub(super) fn shown(app: &PhotocraftApp, c: &mut photocraft_doc::text::CharStyle) {
    if let Some(p) = pending(app) {
        // The caret may now inherit from a different run, for example after Backspace.
        let (size, shift) = (c.size_pt, c.baseline_shift_pt);
        c.clone_from(&p.style);
        if !p.size_explicit {
            c.size_pt = size;
        }
        if !p.baseline_shift_explicit {
            c.baseline_shift_pt = shift;
        }
    }
}

fn update_caret_style(app: &mut PhotocraftApp, update: impl FnOnce(&mut TypeInsertionStyle, &photocraft_doc::TextLayer)) -> bool {
    if app.ui.text_edit.as_ref().is_none_or(|ed| ed.caret != ed.anchor) {
        return false;
    }
    crate::type_transform::finish(app);
    let Some(ed) = app.ui.text_edit.as_ref() else { return false };
    // Empty layers already have a persistent typing run; there are no earlier letters to protect.
    if app.session.active().and_then(|st| text_layer(&st.doc, LayerId(ed.layer))).is_some_and(|t| t.text.is_empty()) {
        return false;
    }
    let Some((style, _)) = styles_at(app) else { return false };
    let Some(st) = app.session.active() else { return false };
    let Some(t) = text_layer(&st.doc, LayerId(ed.layer)) else { return false };
    let (size_explicit, baseline_shift_explicit) = pending(app).map(|p| (p.size_explicit, p.baseline_shift_explicit)).unwrap_or_default();
    let mut next = TypeInsertionStyle {
        document: st.doc.id.0,
        layer: ed.layer,
        session: ed.session.clone(),
        revision: st.revision,
        caret: ed.caret,
        style,
        size_explicit,
        baseline_shift_explicit,
    };
    update(&mut next, t);
    app.ui.type_insertion_style = Some(next);
    true
}

pub(super) fn set_font(app: &mut PhotocraftApp, props: &serde_json::Value) -> bool {
    if props.get("font").is_none() && props.get("fontStyle").is_none() {
        return false;
    }
    update_caret_style(app, |next, _| {
        photocraft_engine::type_cmds::apply_char_props(&mut next.style, props);
        next.size_explicit |= props.get("size").is_some_and(serde_json::Value::is_number);
        next.baseline_shift_explicit |= props.get("baselineShift").is_some_and(serde_json::Value::is_number);
    })
}

/// ⇧⌘> / ⇧⌘< (with or without ⌥) at a bare caret in non-empty text (#17903): steps only the pending
/// typing size in layer-shown points, leaving existing characters untouched.
pub(super) fn step_size(app: &mut PhotocraftApp, by: f32) -> bool {
    update_caret_style(app, |next, t| {
        let m = t.transform.m;
        let scale = (m[0] * m[3] - m[1] * m[2]).abs().sqrt() as f32;
        let scale = if scale.is_finite() && scale > 1e-3 { scale } else { 1.0 };
        next.style.size_pt = (next.style.size_pt + by / scale)
            .clamp(photocraft_engine::type_cmds::TYPE_SIZE_MIN_PT as f32, photocraft_engine::type_cmds::TYPE_SIZE_MAX_PT as f32);
        next.size_explicit = true;
    })
}

/// ⇧⌥↑ / ⇧⌥↓ at a bare caret in non-empty text (#17903): steps only the pending baseline shift.
pub(super) fn step_baseline_shift(app: &mut PhotocraftApp, by: f32) -> bool {
    update_caret_style(app, |next, _| {
        let base = if next.style.baseline_shift_pt.is_finite() { next.style.baseline_shift_pt } else { 0.0 };
        next.style.baseline_shift_pt =
            (base + by).clamp(-photocraft_engine::type_cmds::BASELINE_SHIFT_MAX_PT, photocraft_engine::type_cmds::BASELINE_SHIFT_MAX_PT);
        next.baseline_shift_explicit = true;
    })
}

/// Keeps pending choices after a character change at the same caret. Metrics just written to the
/// document are inherited from it, and pending overrides for other metrics stay in the layer's own units.
pub(super) fn rebase(app: &mut PhotocraftApp, mut kept: TypeInsertionStyle, props: &serde_json::Value) {
    let Some((mut style, _)) = styles_at(app) else { return };
    let Some(st) = app.session.active() else { return };
    let chosen = &kept.style;
    style.font_family.clone_from(&chosen.font_family);
    style.weight = chosen.weight;
    style.italic = chosen.italic;
    style.postscript_name.clone_from(&chosen.postscript_name);
    style.variations.clone_from(&chosen.variations);
    if props.get("size").is_some() {
        kept.size_explicit = false;
    } else if kept.size_explicit {
        style.size_pt = chosen.size_pt;
    }
    if props.get("baselineShift").is_some() || props.get("baselineShiftBy").is_some() {
        kept.baseline_shift_explicit = false;
    } else if kept.baseline_shift_explicit {
        style.baseline_shift_pt = chosen.baseline_shift_pt;
    }
    // An axis the change set itself wins over the chosen font's saved value; the others stay as chosen.
    if let Some(axes) = props.get("variations").and_then(serde_json::Value::as_object) {
        for (axis, value) in axes {
            let Some(value) = value.as_f64() else { continue };
            match style.variations.iter_mut().find(|v| v.axis == *axis) {
                Some(v) => v.value = value as f32,
                None => style.variations.push(photocraft_doc::text::FontVariation { axis: axis.clone(), value: value as f32 }),
            }
        }
    }
    kept.style = style;
    kept.revision = st.revision;
    app.ui.type_insertion_style = Some(kept);
}

/// How many characters `text` adds once the engine stores it: a CRLF pair becomes one `\n` (a lone CR is one
/// character either way), so a pasted Windows line break moves the caret by one, not two.
pub(super) fn stored_chars(text: &str) -> usize {
    text.chars().count().saturating_sub(text.matches("\r\n").count())
}

/// Plain text as the engine stores it after a paste (`\r\n` and lone `\r` become `\n`).
fn normalised_plain(text: &str) -> String {
    text.replace("\r\n", "\n").replace('\r', "\n")
}

/// Remembers the character runs of `selection` for a later styled paste (#18251).
pub(super) fn remember_selection(app: &mut PhotocraftApp, selection: TextSelection) {
    let range = selection.range();
    if range.is_empty() {
        return;
    }
    remember_range(app, range.start, range.end);
}

fn remember_range(app: &mut PhotocraftApp, a: usize, b: usize) {
    let Some(layer) = app.ui.text_edit.as_ref().map(|ed| ed.layer) else { return };
    let Some(t) = app.session.active().and_then(|st| text_layer(&st.doc, LayerId(layer))) else { return };
    let n = t.text.chars().count();
    let (a, b) = (a.min(b).min(n), a.max(b).min(n));
    if a >= b {
        return;
    }
    let text: String = t.text.chars().skip(a).take(b - a).collect();
    let (ba, bb) = super::byte_range(&t.text, a, b);
    let mut at = 0usize;
    let mut runs = Vec::new();
    for r in t.char_runs() {
        let (rs, re) = (at, at.saturating_add(r.len));
        at = re;
        let start = rs.max(ba);
        let end = re.min(bb);
        if start < end {
            let len = t.text.get(start..end).map(|s| s.chars().count()).unwrap_or(0);
            if len > 0 {
                runs.push((len, r.style.clone()));
            }
        }
    }
    if runs.is_empty() {
        return;
    }
    app.ui.styled_text_clipboard = Some(StyledTextClipboard { text, runs });
}

/// When `text` still matches the in-app styled copy, its character runs for a paste at `start`.
fn matching_styled_runs(app: &PhotocraftApp, text: &str, start: usize) -> Option<Vec<serde_json::Value>> {
    let clip = app.ui.styled_text_clipboard.as_ref()?;
    if normalised_plain(text) != clip.text {
        return None;
    }
    let mut at = start;
    let mut out = Vec::with_capacity(clip.runs.len());
    for (len, style) in &clip.runs {
        let end = at.saturating_add(*len);
        out.push(run_props(at, end, style));
        at = end;
    }
    Some(out)
}

/// `type.edit` run keys for one character style over `start..end`.
fn run_props(start: usize, end: usize, style: &photocraft_doc::text::CharStyle) -> serde_json::Value {
    use photocraft_doc::text::{Caps, Digits, FontBaseline, Kerning};
    let rgb = style.color.to_rgb();
    let mut run = json!({
        "start": start,
        "end": end,
        "font": style.font_family,
        "weight": style.weight,
        "italic": style.italic,
        "size": style.size_pt,
        // The float channels and the alpha, not an 8-bit opaque hex; a CMYK or Lab colour arrives as its sRGB conversion.
        "color": [rgb[0], rgb[1], rgb[2], style.color.alpha],
        "tracking": style.tracking,
        "baselineShift": style.baseline_shift_pt,
        "horizontalScale": style.horizontal_scale * 100.0,
        "verticalScale": style.vertical_scale * 100.0,
        "underline": style.underline,
        "emphasis": style.emphasis,
        "verticalOrientation": style.vertical_orientation.map_or("auto", |mode| mode.key()),
        "strikethrough": style.strikethrough,
        "fauxBold": style.faux_bold,
        "fauxItalic": style.faux_italic,
        "ligatures": style.ligatures,
        "discretionaryLigatures": style.discretionary_ligatures,
    });
    if !style.font_style.is_empty() {
        run["fontStyle"] = json!(style.font_style);
    }
    if let Some(face) = &style.postscript_name {
        run["postscriptName"] = json!(face);
    }
    run["leading"] = match style.leading_pt {
        Some(pt) => json!(pt),
        None => json!("auto"),
    };
    run["kerning"] = match style.kerning {
        Kerning::Optical => json!("optical"),
        Kerning::Off => json!(style.kern),
        Kerning::Metrics => json!("metrics"),
    };
    run["caps"] = json!(match style.caps {
        Caps::AllCaps => "all",
        Caps::SmallCaps => "small",
        Caps::Normal => "normal",
    });
    run["baseline"] = json!(match style.baseline {
        FontBaseline::Superscript => "superscript",
        FontBaseline::Subscript => "subscript",
        FontBaseline::Normal => "normal",
    });
    run["features"] = style.features.iter().map(|f| (f.tag.clone(), json!(f.value))).collect::<serde_json::Map<_, _>>().into();
    run["variations"] = style.variations.iter().map(|v| (v.axis.clone(), json!(v.value))).collect::<serde_json::Map<_, _>>().into();
    // `null` clears a language the caret's own style carried, so a copied run without one pastes without one.
    run["language"] = style.language.as_ref().map_or(serde_json::Value::Null, |lang| json!(lang));
    run["digits"] = json!(match style.digits {
        Digits::AsTyped => "asTyped",
        Digits::Western => "western",
        Digits::Contextual => "contextual",
        Digits::Devanagari => "devanagari",
        Digits::Bengali => "bengali",
        Digits::Gurmukhi => "gurmukhi",
        Digits::Gujarati => "gujarati",
        Digits::Odia => "odia",
        Digits::Tamil => "tamil",
        Digits::Telugu => "telugu",
        Digits::Kannada => "kannada",
        Digits::Malayalam => "malayalam",
    });
    drop_out_of_limit_metrics(&mut run);
    run
}

/// Removes the metric keys `type.edit` would refuse (an imported size or a scaled leading outside its limits), so the
/// pasted run inherits that metric from the caret's style instead of the whole paste being refused.
fn drop_out_of_limit_metrics(run: &mut serde_json::Value) {
    for key in ["size", "tracking", "leading", "baselineShift", "horizontalScale", "verticalScale", "kerning"] {
        let Some(value) = run.get(key).cloned() else { continue };
        let probe = json!({ key: value });
        let refused = photocraft_engine::type_cmds::check_size_tracking(&probe).is_err() || photocraft_engine::type_cmds::check_kerning(&probe).is_err();
        if refused && let Some(object) = run.as_object_mut() {
            object.remove(key);
        }
    }
}

/// Replace and style the inserted characters atomically, including paste and a composition's marked text.
pub(super) fn replace(app: &mut PhotocraftApp, start: usize, end: usize, text: &str, kind: EditKind) -> bool {
    let Some(ed) = app.ui.text_edit.clone() else { return false };
    let styled_runs = (kind == EditKind::Pasted).then(|| matching_styled_runs(app, text, start)).flatten();
    let pending = pending(app).cloned().or_else(|| pending_across_deletion(app, start, end, kind));
    let caret = start.saturating_add(stored_chars(text));
    let mut params = json!({"layer": ed.layer, "replace": {"start": start, "end": end, "text": text}, "coalesce": ed.session});
    if let Some(runs) = &styled_runs {
        params["runs"] = json!(runs);
    } else if let Some(p) = &pending
        && !text.is_empty()
    {
        let mut run = json!({
            "start": start,
            "end": caret,
            "font": p.style.font_family,
            "weight": p.style.weight,
            "italic": p.style.italic,
        });
        // Inherited metrics are already copied by the text edit, including imported values
        // outside the command's limits for authored metrics.
        if p.size_explicit {
            run["size"] = json!(p.style.size_pt);
        }
        if p.baseline_shift_explicit {
            run["baselineShift"] = json!(p.style.baseline_shift_pt);
        }
        // Setting weight clears an inherited wght axis; restore the chosen font's axes last.
        run["variations"] = p.style.variations.iter().map(|v| (v.axis.clone(), json!(v.value))).collect::<serde_json::Map<_, _>>().into();
        if let Some(face) = &p.style.postscript_name {
            run["postscriptName"] = json!(face);
        }
        params["runs"] = json!([run]);
    }
    if let Err(e) = app.run("type.edit", params) {
        app.ui.status = e;
        app.ui.status_error = true;
        return false;
    }
    if let Some(ed) = app.ui.text_edit.as_mut() {
        ed.caret = caret;
        ed.anchor = caret;
    }
    app.ui.type_insertion_style = if styled_runs.is_some() {
        None
    } else {
        pending.and_then(|mut p| {
            p.caret = caret;
            p.revision = app.session.active()?.revision;
            Some(p)
        })
    };
    true
}

#[cfg(test)]
#[path = "styled_text_clipboard_tests.rs"]
mod styled_text_clipboard_tests;
