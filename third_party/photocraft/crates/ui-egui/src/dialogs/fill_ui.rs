//! Edit › Fill… (Shift+F5, Shift+Backspace): Photoshop's Fill dialog in front of `edit.fill`.
//!
//! Contents (Foreground, Background, Color, Content-Aware, Pattern, History, Black, 50% Gray,
//! White) with the content's own options, then Blending: Mode, Opacity and Preserve
//! Transparency. OK remembers the choices in the saved tier.

use craft::ui::contract::Bind;
use craft::ui::dialog::DialogId;
use craft::ui::patterns::form_dialogs::{DialogFields, FieldValue, Param, ParamDialog, ParamKind, ParamResult};
use craft::ui::runtime::env::Label;
use craft::ui::runtime::memory::{MemoryStage, SaveKey, saved_value, set_saved_value};
use photocraft_color::BlendMode;
use photocraft_engine::fill_cmds::REMEMBERED_COLOR;
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::dialogs::blend_options::{blending_params, blending_rows, forced_preserve_transparency, opening_fields, remember_blending};
use crate::dialogs::params::{captured, open_param};

/// The command of the dialog, which is also its dialog key.
pub const COMMAND: &str = "edit.fill";
const REMEMBER: &str = "photocraft.dialog.edit.fill";
const REMEMBER_INKS: &str = "photocraft.dialog.edit.fill.inks";

/// The Contents menu: (param, label), in Photoshop's order. Color… opens the Color Picker on every choice (#17470).
pub const CONTENTS: [(&str, &str); 9] = [
    ("foreground", "Foreground Color"),
    ("background", "Background Color"),
    ("color", "Color…"),
    ("contentAware", "Content-Aware"),
    ("pattern", "Pattern"),
    ("history", "History"),
    ("black", "Black"),
    ("gray", "50% Gray"),
    ("white", "White"),
];

/// The Contents Fill opens on and Alt+Reset restores.
const DEFAULT_CONTENTS: &str = "foreground";
/// The Contents that stands in for Content-Aware without a selection.
const NO_SELECTION_CONTENTS: &str = "foreground";

/// Whether the active document has a selection, which Content-Aware fills from around.
fn has_selection(app: &PhotocraftApp) -> bool {
    app.session.active().is_some_and(|st| st.doc.selection.is_some())
}

/// The Contents the dialog opens on when nothing is remembered, which Alt+Reset also restores: without a selection
/// Foreground Color, whatever the default is (#17461). A remembered Content-Aware is dropped there too, as the entry is
/// greyed; neither is saved, so the next open with a selection shows the remembered or default Contents again.
fn opening_contents(app: &PhotocraftApp) -> &'static str {
    if has_selection(app) { DEFAULT_CONTENTS } else { NO_SELECTION_CONTENTS }
}

/// Marks the Fill that Delete / Backspace opens with a selection on the Background (#18438).
fn delete_key_id() -> egui::Id {
    egui::Id::unique("photocraft.fill.deleteKeyBackground")
}

/// Runs `f`, which opens Fill for Delete / Backspace with a selection on the Background (#18438): that Fill starts on
/// Content-Aware, Color Adaptation on, Normal, 100 % and Preserve Transparency off, whatever an earlier Fill
/// remembered, and doesn't remember its own values. Edit › Fill and its other keys are unchanged.
pub(crate) fn opened_by_delete_key<R>(ctx: &egui::Context, f: impl FnOnce() -> R) -> R {
    ctx.data_mut(|d| d.insert_temp(delete_key_id(), true));
    let r = f();
    ctx.data_mut(|d| d.remove::<bool>(delete_key_id()));
    r
}

/// `#rrggbb` of an sRGB colour: the form the engine's colour params take.
pub(crate) fn hex(c: [f32; 3]) -> String {
    let b = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    format!("#{:02x}{:02x}{:02x}", b(c[0]), b(c[1]), b(c[2]))
}

/// The blend modes Fill greys on the Quick Mask channel (#17488): the colour-only modes, which a channel can't take,
/// and Behind and Clear.
const QUICK_MASK_GREYED_MODES: [BlendMode; 6] =
    [BlendMode::DarkerColor, BlendMode::LighterColor, BlendMode::Hue, BlendMode::Saturation, BlendMode::Color, BlendMode::Luminosity];

/// The target Fill edits: a layer mask or channel the panels target, else the paint target.
fn fill_target(app: &PhotocraftApp) -> Value {
    let target = app.with_mask_target(COMMAND, json!({}));
    target.get("target").cloned().unwrap_or_else(|| crate::canvas::paint_target(app))
}

/// Whether Fill opens on the Quick Mask channel.
fn quick_mask(app: &PhotocraftApp) -> bool {
    fill_target(app).as_str() == Some("quickMask")
}

/// The keys of the Mode entries greyed on the Quick Mask channel.
fn quick_mask_greyed_keys() -> impl Iterator<Item = String> {
    QUICK_MASK_GREYED_MODES.iter().map(|m| m.key().to_string()).chain(["behind".to_string(), "clear".to_string()])
}

/// The dialog's rows, with the Preserve Transparency the target forces.
fn rows(app: &PhotocraftApp, first_pattern: Option<String>, preserve: Option<bool>) -> Vec<Param> {
    let quick_mask = quick_mask(app);
    let contents = CONTENTS.iter().map(|(k, l)| (k.to_string(), Label::from(tl!(l)))).collect();
    let mut contents = Param::new("contents", tl!("Contents:"), ParamKind::choice(contents, Some(opening_contents(app).into())));
    // Content-Aware fills a selection from around it: without one it is listed greyed, as in the reference (#17462).
    // History is greyed whenever `edit.fill` would refuse its source, by the engine's own check (#17464). On the Quick
    // Mask channel the fill from surroundings and History are greyed too (#17488). Indexed Color and Bitmap documents
    // also grey the entries `edit.fill` refuses there (#17476).
    let st = app.session.active();
    let mut greyed = st.map_or(&[][..], |st| photocraft_engine::fill_cmds::greyed_contents(st.doc.mode)).to_vec();
    if quick_mask || !has_selection(app) {
        greyed.push("contentAware");
    }
    if quick_mask || st.is_none_or(|st| !photocraft_engine::history_source::fill_source_usable(st)) {
        greyed.push("history");
    }
    greyed.sort_unstable();
    greyed.dedup();
    if !greyed.is_empty() {
        contents = contents.disabled_options(greyed);
    }
    // Each choice of Color…, also while it is the current one, opens "Color Picker (Fill Color)" at the colour under
    // `color`, which has no row of its own (#17470).
    contents = contents.option_picks_color("color", "color", tl!("Fill Color"));
    let mut rows = vec![
        contents,
        Param::new("pattern", tl!("Custom Pattern:"), ParamKind::pattern(first_pattern)).visible_when("contents", "pattern"),
        // Script lays the pattern out tile by tile in the chosen script's own dialog, opened by OK (#17428).
        Param::new("script", tl!("Script"), ParamKind::bool(false)).visible_when("contents", "pattern"),
        Param::new("scriptName", tl!("Script"), ParamKind::choice(super::fill_script_ui::script_options(), Some("brickFill".into())))
            .visible_when("contents", "pattern")
            .enabled_when("script", true)
            .hide_caption()
            .beside_previous(),
        Param::new("colorAdaptation", tl!("Color Adaptation"), ParamKind::bool(true)).visible_when("contents", "contentAware"),
    ];
    rows.extend(blending_rows(app, preserve, true));
    if quick_mask {
        // The modes the document greys stay greyed; the channel adds its own (#17488).
        for row in rows.iter_mut().filter(|row| row.key == "mode") {
            let greyed: Vec<String> =
                BlendMode::LAYER_MODES.iter().map(|m| m.key().to_string()).filter(|k| !row.option_enabled(k)).chain(quick_mask_greyed_keys()).collect();
            *row = row.clone().disabled_options(greyed);
        }
    }
    rows
}

/// Photoshop's Fill defaults, which Alt+Reset restores instead of the last-used values; a forced Preserve Transparency
/// keeps its state.
fn defaults(foreground: [f32; 3], first_pattern: Option<String>, inks: Option<[f32; 4]>, preserve: Option<bool>) -> DialogFields {
    let mut f = DialogFields::new();
    f.set("contents", DEFAULT_CONTENTS);
    f.set("color", FieldValue::Color(foreground));
    f.set(crate::color_picker_ui::ink_field("color"), crate::color_picker_ui::ink_value(craft::theme::Srgba::from_rgb_array(foreground), inks));
    if let Some(id) = first_pattern {
        f.set("pattern", id);
    }
    f.set("colorAdaptation", true);
    f.set("mode", BlendMode::Normal.key().to_string());
    f.set("opacity", 100.0);
    f.set("preserveTransparency", preserve.unwrap_or(false));
    f
}

/// Open Fill with the current editing target captured, so live UI changes cannot redirect confirmation.
pub fn open(app: &mut PhotocraftApp) -> DialogId {
    let target = fill_target(app);
    // Alpha and Quick Mask belong to the document, independently of its active layer.
    let layer_bound = target.as_str() != Some("quickMask") && target.get("channel").is_none();
    // Preserve Transparency has no meaning on the Quick Mask channel: greyed off there (#17488).
    let preserve = if target.as_str() == Some("quickMask") { Some(false) } else { forced_preserve_transparency(app, &target) };
    let mut held = json!({ "target": target });
    if let Some(st) = app.session.active() {
        held["document"] = json!(st.doc.id.0);
        if layer_bound {
            held["layer"] = json!(st.active_layer);
        }
    }
    let [r, g, b, _] = app.session.tools.foreground;
    let first = app.session.patterns.items.first().map(|p| p.id.clone());
    let patterns = crate::panels::preset_browser::pattern_swatches(app);
    let rows = rows(app, first.clone(), preserve);
    let inks = crate::color_picker_ui::ink_value(craft::theme::Srgba::rgb(r, g, b), app.session.tools.picked_role_cmyk(0));
    let mut reset = defaults([r, g, b], first, app.session.tools.picked_role_cmyk(0), preserve);
    reset.set("contents", opening_contents(app));
    let delete_key = app.ctx().data(|d| d.get_temp::<bool>(delete_key_id())).unwrap_or(false);
    let mut fields = opening_fields(app.ctx(), COMMAND);
    // The picker starts on the remembered fill colour, which the dialog keeps over this one; the foreground until then.
    fields.set("color", FieldValue::Color([r, g, b]));
    let remembered: Option<DialogFields> = MemoryStage::peek_saved(app.ctx(), &SaveKey::named(REMEMBER_INKS));
    let remembered_inks = remembered.as_ref().and_then(|saved| saved.get(&crate::color_picker_ui::ink_field("color"))).cloned();
    fields.set(crate::color_picker_ui::ink_field("color"), remembered_inks.unwrap_or(inks));
    remembered_color(app, &mut fields);
    let title = Label::from(tl!("Fill"));
    if delete_key {
        fields.set("contents", "contentAware");
        fields.set("colorAdaptation", true);
        fields.set("mode", BlendMode::Normal.key().to_string());
        fields.set("opacity", 100.0);
        fields.set("preserveTransparency", preserve.unwrap_or(false));
        return crate::dialogs::params::open_param_unsaved(app, COMMAND, fields, held, move |fields| {
            ParamDialog::new(COMMAND, title.clone(), rows.clone())
                .values(Bind::bound(fields))
                .reset_to(reset.clone())
                .patterns(crate::panels::preset_browser::pattern_source(patterns.clone()))
        });
    }
    open_param(app, COMMAND, fields, held, move |fields| {
        ParamDialog::new(COMMAND, title.clone(), rows.clone())
            .values(Bind::bound(fields))
            .remember(SaveKey::named(REMEMBER))
            .reset_to(reset.clone())
            .patterns(crate::panels::preset_browser::pattern_source(patterns.clone()))
    })
}

/// The colour of the last successful Color fill, from the dialog or a script ([`REMEMBERED_COLOR`]): Color starts on it,
/// with its inks when the fill gave some (#17471). The dialog opens with its remembered values over `fields`, so the
/// colour goes into them; Contents and the other choices stay as remembered.
fn remembered_color(app: &PhotocraftApp, fields: &mut DialogFields) {
    let Some(entry) = app.session.prefs().dialogs.get(REMEMBERED_COLOR) else { return };
    let Some(color) = entry.get("color").and_then(Value::as_str).and_then(crate::color_picker_ui::parse_hex) else { return };
    // The opener's key, which replaces REMEMBER: the one the dialog reads and OK writes.
    let key = SaveKey::named(crate::dialogs::params::memory_scope(COMMAND));
    let mut saved = MemoryStage::peek_saved::<Option<DialogFields>>(app.ctx(), &key).unwrap_or_default();
    if saved.color("color") != Some(color) {
        saved.set("color", FieldValue::Color(color));
        set_saved_value(app.ctx(), &key, Some(saved));
    }
    fields.set("color", FieldValue::Color(color));
    // Always replaced: inks an earlier fill of the same RGB left behind must not ride along with an RGB-only fill.
    let inks: Option<[f32; 4]> = entry.get("colorCmyk").and_then(|v| serde_json::from_value(v.clone()).ok());
    fields.set(crate::color_picker_ui::ink_field("color"), crate::color_picker_ui::ink_value(craft::theme::Srgba::from_rgb_array(color), inks));
}

/// The `edit.fill` params of the dialog's fields: only the options of the chosen contents, and the captured target.
pub fn params(f: &DialogFields, held: &Value) -> Value {
    let contents = f.text("contents").unwrap_or("foreground");
    let mut p = blending_params(f);
    p.insert("contents".into(), json!(contents));
    match contents {
        "color" => {
            if let Some(c) = f.color("color") {
                p.insert("color".into(), json!(hex(c)));
                if let Some(inks) = crate::color_picker_ui::request_inks(f, "color", craft::theme::Srgba::from_rgb_array(c)) {
                    p.insert("colorCmyk".into(), json!(inks));
                }
            }
        }
        "pattern" => {
            if let Some(id) = f.text("pattern") {
                p.insert("pattern".into(), json!(id));
            }
            if f.bool("script") == Some(true) {
                p.insert("script".into(), json!(f.text("scriptName").unwrap_or("brickFill")));
            }
        }
        "contentAware" => {
            if let Some(on) = f.bool("colorAdaptation") {
                p.insert("colorAdaptation".into(), json!(on));
            }
        }
        _ => {}
    }
    if let Some(target) = held.get("target") {
        p.insert("target".into(), target.clone());
    }
    Value::Object(p)
}

/// Whether the dialog `key` is the Fill dialog.
pub(crate) fn owns(key: &str) -> bool {
    key == COMMAND
}

/// OK is held until the document and layer are the ones the dialog opened on.
pub(crate) fn check(app: &mut PhotocraftApp, result: &ParamResult) -> Result<(), Label> {
    let captured = &captured(app, &result.key);
    let st = app.session.active().ok_or_else(|| Label::from(tl!("The document is closed")))?;
    if captured.get("document").and_then(Value::as_u64) != Some(st.doc.id.0) || captured.get("layer").is_some_and(|layer| layer != &json!(st.active_layer)) {
        return Err(Label::from(tl!("The document or active layer changed. Open Fill again.")));
    }
    Ok(())
}

/// Fill with the confirmed choices; they are remembered only when the fill succeeded.
pub(crate) fn run(app: &mut PhotocraftApp, ctx: &egui::Context, result: ParamResult) {
    let captured = captured(app, &result.key);
    // The Mode entries the dialog greyed on the Quick Mask channel: the channel's and the document's.
    let greyed: Vec<String> = if captured.get("target").and_then(Value::as_str) == Some("quickMask") {
        let document = app.session.active().map_or(&[][..], |st| photocraft_engine::fill_cmds::greyed_modes(st.doc.mode, st.doc.depth));
        quick_mask_greyed_keys().chain(document.iter().map(|m| m.key().to_string())).collect()
    } else {
        Vec::new()
    };
    let p = params(&result.fields, &captured);
    // With Script on, OK opens the script's dialog, whose OK fills; Cancel there fills nothing. The choice of script is
    // remembered either way, as the reference application reopens on the last script.
    if let Some(script) = p.get("script").and_then(Value::as_str).map(str::to_owned) {
        remember_choices(ctx, &result, &greyed);
        if super::fill_script_ui::open(app, &script, p.clone(), &captured).is_some() {
            return;
        }
    }
    match app.run(COMMAND, p) {
        Ok(_) => {
            remember_choices(ctx, &result, &greyed);
            // The framework remembers visible parameter rows only; keep their ink companion in the same saved tier.
            let mut inks = DialogFields::new();
            if let Some(value) = result.fields.get(&crate::color_picker_ui::ink_field("color")) {
                inks.set(crate::color_picker_ui::ink_field("color"), value.clone());
            }
            set_saved_value(ctx, &SaveKey::named(REMEMBER_INKS), Some(inks));
        }
        Err(e) => report_error(app, e),
    }
}

/// Reports a failed `edit.fill` from the Fill dialog or its script dialog: a pattern Indexed Color can't take is an
/// alert with OK, as in the reference (#17476); anything else goes to the status notice.
pub(crate) fn report_error(app: &mut PhotocraftApp, e: String) {
    if e == photocraft_engine::fill_cmds::PATTERN_MODE_REFUSAL {
        let _ = crate::dialogs::alerts::alert(app, tl!(photocraft_engine::fill_cmds::PATTERN_MODE_REFUSAL));
    } else {
        crate::notices::error(app, e);
    }
}

/// Remembers the choices of `result`. A Mode remembered before that the Quick Mask dialog `greyed` is kept for the
/// next fill elsewhere (#17488).
fn remember_choices(ctx: &egui::Context, result: &ParamResult, greyed: &[String]) {
    let kept_mode = (!greyed.is_empty()).then(|| remembered_mode(ctx, &result.key)).flatten();
    remember_blending(ctx, result);
    if let Some(mode) = kept_mode.filter(|mode| greyed.contains(mode)) {
        keep_mode(ctx, &result.key, mode);
    }
}

/// The Mode the dialog `key` remembers.
fn remembered_mode(ctx: &egui::Context, key: &str) -> Option<String> {
    let saved = saved_value::<Option<DialogFields>>(ctx, &SaveKey::named(super::params::memory_scope(key)))?;
    saved.text("mode").map(str::to_owned)
}

/// Puts `mode` back as the Mode the dialog `key` remembers.
fn keep_mode(ctx: &egui::Context, key: &str, mode: String) {
    let save = SaveKey::named(super::params::memory_scope(key));
    if let Some(mut saved) = saved_value::<Option<DialogFields>>(ctx, &save) {
        saved.set("mode", mode);
        set_saved_value(ctx, &save, Some(saved));
    }
}

#[cfg(test)]
mod color_entry_tests;
#[cfg(test)]
mod content_aware_greyed_tests;
#[cfg(test)]
#[path = "fill_history_greyed_tests.rs"]
mod fill_history_greyed_tests;
#[cfg(test)]
#[path = "fill_quick_mask_greyed_tests.rs"]
mod fill_quick_mask_greyed_tests;
#[cfg(test)]
mod fill_threshold_mode_tests;
#[cfg(test)]
mod no_selection_fallback_tests;
#[cfg(test)]
mod opacity_alert_tests;
#[cfg(test)]
mod opacity_fraction_tests;
#[cfg(test)]
mod preserve_transparency_state_tests;
#[cfg(test)]
mod scripted_color_tests;
#[cfg(test)]
mod tests;
