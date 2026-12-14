//! The script dialog of Edit › Fill › Pattern with Script on (#17428): OK in Fill opens the chosen script's own dialog,
//! titled with the script's name. Every script shares one layout: a live preview of the current values with the chosen
//! pattern, a Preset row (Default, Load / Save / Delete greyed, Custom), a field and slider per value, and OK, Reset and
//! Cancel. Reset restores the values the dialog opened with; Preset › Default sets the factory values, and changing a
//! value turns Preset back to Custom. The values are remembered per script after OK. Cancel fills nothing.

use craft::ui::contract::Bind;
use craft::ui::dialog::{DialogId, StackDialog};
use craft::ui::patterns::form_dialogs::{DialogFields, FieldValue, HostedParamDialog, Param, ParamDialog, ParamKind, ParamResult, PreviewState};
use craft::ui::runtime::env::Label;
use craft::ui::runtime::memory::{MemoryStage, SaveKey};
use craft::ui::sections::{DialogRole, FooterButton};
use craft::ui::value_drag::SliderScale;
use photocraft_compose::scripted_pattern::{Area, Control, SCRIPTS, SYMMETRY_TYPES, controls, greyed_by, render, sample_curve, uses_path};
use serde_json::{Map, Value, json};

use crate::PhotocraftApp;
use crate::dialogs::params::{captured, memory_scope, open_param};

/// The dialog key of a script is this prefix and the script's parameter value (`edit.fill.script.brickFill`).
const PREFIX: &str = "edit.fill.script.";

/// The side of the preview's sample area, in pattern pixels.
const PREVIEW: u32 = 256;

/// The Preset entries: (value, label). Load, Save and Delete are listed greyed until presets can be filed.
const PRESETS: [(&str, &str); 5] =
    [("default", "Default"), ("load", "Load Preset..."), ("save", "Save Preset..."), ("delete", "Delete Preset..."), ("custom", "Custom")];

/// The dialog key of `script`.
pub(crate) fn key(script: &str) -> String {
    format!("{PREFIX}{script}")
}

/// Whether the dialog `key` is a script dialog.
pub(crate) fn owns(key: &str) -> bool {
    key.starts_with(PREFIX)
}

fn script_of(key: &str) -> &str {
    key.strip_prefix(PREFIX).unwrap_or_default()
}

/// The label of a script value.
fn label(key: &str) -> Label {
    Label::from(match key {
        "patternScale" => tl!("Pattern Scale"),
        "spacing" => tl!("Spacing"),
        "offsetBetweenRows" => tl!("Offset between rows"),
        "colorRandomness" => tl!("Color randomness"),
        "brightnessRandomness" => tl!("Brightness randomness"),
        "patternRotateAngle" => tl!("Pattern rotate angle"),
        "density" => tl!("Density"),
        "minimumScaleFactor" => tl!("Minimum scale factor"),
        "maximumScaleFactor" => tl!("Maximum scale factor"),
        "maxDistanceFromPath" => tl!("Max distance from path"),
        "rotatePattern" => tl!("Rotate pattern"),
        "ringSpacing" => tl!("Ring spacing"),
        "patternSpacing" => tl!("Pattern spacing"),
        "keepUpright" => tl!("Keep pattern upright"),
        "adjustSpacingToFit" => tl!("Adjust spacing to fit"),
        "angleFromPath" => tl!("Angle from path"),
        "distanceFromPath" => tl!("Distance from path"),
        "alternatePatterns" => tl!("Alternate patterns"),
        "scaleProgression" => tl!("Scale progression"),
        "skipSymbolRotation" => tl!("Skip symbol rotation"),
        "symmetryType" => tl!("Symmetry type"),
        "translationAlongWidth" => tl!("Pattern translation along width"),
        "translationAlongHeight" => tl!("Pattern translation along height"),
        _ => tl!("Value"),
    })
}

/// The unit shown after a value's field, if any.
fn unit(key: &str) -> Option<Label> {
    match key {
        "spacing" | "density" | "maxDistanceFromPath" | "ringSpacing" | "patternSpacing" | "distanceFromPath" => Some(Label::from(tl!("px"))),
        "offsetBetweenRows" | "scaleProgression" => Some(Label::from(tl!("%"))),
        "patternRotateAngle" | "angleFromPath" => Some(Label::from(tl!("°"))),
        "translationAlongWidth" => Some(Label::from(tl!("% of width"))),
        "translationAlongHeight" => Some(Label::from(tl!("% of height"))),
        _ => None,
    }
}

/// The title of a script's dialog: its name.
fn title(script: &str) -> Label {
    Label::from(match script {
        "brickFill" => tl!("Brick Fill"),
        "crossWeave" => tl!("Cross Weave"),
        "placeAlongPath" => tl!("Place Along Path"),
        "randomFill" => tl!("Random Fill"),
        "spiral" => tl!("Spiral"),
        "symmetryFill" => tl!("Symmetry Fill"),
        _ => tl!("Fill"),
    })
}

/// The Script list of the Fill dialog: (value, label), in the reference order.
pub(crate) fn script_options() -> Vec<(String, Label)> {
    SCRIPTS.iter().map(|(k, _)| (k.to_string(), title(k))).collect()
}

/// The values picked from a list instead of typed: Symmetry Fill's type, held as the entry's number ("1".."33").
fn is_choice(key: &str) -> bool {
    key == "symmetryType"
}

/// The Symmetry type list: the 33 types by number, in the reference order.
fn symmetry_types() -> Vec<(String, Label)> {
    SYMMETRY_TYPES.iter().enumerate().map(|(i, name)| ((i + 1).to_string(), Label::from(tl!(name)))).collect()
}

/// The dialog rows of `script`'s `controls`; Max distance from path is greyed without a selected path (`has_path`).
fn rows(script: &str, controls: &[Control], has_path: bool) -> Vec<Param> {
    let presets = PRESETS.iter().map(|(k, l)| (k.to_string(), Label::from(tl!(l)))).collect();
    let mut rows = vec![
        Param::new("preset", tl!("Preset:"), ParamKind::choice(presets, Some("default".into())))
            .disabled_options(["load", "save", "delete"])
            .separated_at(1)
            .separated_at(4),
    ];
    for c in controls {
        if is_choice(c.key) {
            let default = format!("{}", c.default as i64);
            rows.push(Param::new(c.key, label(c.key), ParamKind::choice(symmetry_types(), Some(default))));
            continue;
        }
        if c.toggle {
            rows.push(Param::new(c.key, label(c.key), ParamKind::bool(c.default >= 0.5)));
            continue;
        }
        let mut row = Param::new(c.key, label(c.key), ParamKind::range(c.min, c.max, c.default, SliderScale::Linear)).decimals(c.decimals);
        if let Some(unit) = unit(c.key) {
            row = row.unit_label(unit);
        }
        if c.key == "maxDistanceFromPath" && !has_path {
            row = row.disabled();
        }
        if let Some(by) = greyed_by(script, c.key) {
            row = row.enabled_when(by, false);
        }
        rows.push(row);
    }
    rows
}

/// The value of `c` in `f`, a check box as 1 (on) or 0 (off), a list entry as its number.
fn value(f: &DialogFields, c: &Control) -> Option<f64> {
    if c.toggle { f.bool(c.key).map(|on| f64::from(u8::from(on))) } else { f.number(c.key).or_else(|| f.text(c.key)?.parse().ok()) }
}

/// Sets `c` in `f` to `v`, a check box on from 0.5, a list entry by its number.
fn set_value(f: &mut DialogFields, c: &Control, v: f64) {
    if c.toggle {
        f.set(c.key, v >= 0.5);
    } else if is_choice(c.key) {
        f.set(c.key, format!("{}", c.clamp(v).round() as i64));
    } else {
        f.set(c.key, v);
    }
}

/// The factory values of `controls`, with Preset › Default.
fn factory(controls: &[Control]) -> DialogFields {
    let mut f = DialogFields::new();
    f.set("preset", "default");
    for c in controls {
        set_value(&mut f, c, c.default);
    }
    f
}

/// Whether the values of `f` are the factory values.
fn is_factory(f: &DialogFields, controls: &[Control]) -> bool {
    controls.iter().all(|c| value(f, c).is_some_and(|v| (v - c.default).abs() < 1e-9))
}

/// The values a script dialog opens with: the ones confirmed last time (each kept in its range), else the factory values.
fn opening(ctx: &egui::Context, key: &str, controls: &[Control]) -> DialogFields {
    let saved: Option<DialogFields> = MemoryStage::peek_saved(ctx, &SaveKey::named(memory_scope(key)));
    let mut f = factory(controls);
    if let Some(saved) = saved {
        if let Some(preset) = saved.text("preset").filter(|p| *p == "default" || *p == "custom") {
            f.set("preset", preset);
        }
        for c in controls {
            if let Some(v) = value(&saved, c) {
                set_value(&mut f, c, c.clamp(v));
            }
        }
    }
    f
}

/// Opens the dialog of `script` for the Fill whose `edit.fill` params are `fill`, on the document and layer `held`
/// names. A script without a dialog yet runs the fill as it is, so the engine reports it as not supported; so does
/// Place Along Path without a selected path, which the engine answers with "No path selected" (#17430). A script that
/// keeps to a path gets the Paths panel's selected path, when there is one.
pub(crate) fn open(app: &mut PhotocraftApp, script: &str, mut fill: Value, held: &Value) -> Option<DialogId> {
    if script == "placeAlongPath" {
        let path = app.ui.selected_path.clone().filter(|name| path_exists(app, name))?;
        fill["path"] = json!(path);
    }
    let pattern = fill.get("pattern").and_then(Value::as_str).and_then(|id| photocraft_engine::pattern_cmds::resolve(&app.session, id));
    let (w, h) = pattern.as_ref().map_or((1, 1), |p| (p.width, p.height));
    let controls = controls(script, w, h)?;
    let selected = app.ui.selected_path.clone().filter(|name| photocraft_engine::actions_edit_cmds::selected_recording_path(&app.session, name).is_ok());
    let path = selected.filter(|_| uses_path(script));
    if let (Some(name), Some(p)) = (&path, fill.as_object_mut()) {
        p.insert("path".into(), json!(name));
    }
    let key = key(script);
    let fields = opening(app.ctx(), &key, &controls);
    let mut opened = Map::new();
    for (k, v) in fields.iter() {
        opened.insert(k.to_string(), json!(v));
    }
    let mut captured = held.clone();
    captured["fill"] = fill;
    captured["opening"] = Value::Object(opened);
    captured["lastPreset"] = json!(fields.text("preset").unwrap_or("custom"));
    let rows = rows(script, &controls, path.is_some());
    let title = title(script);
    Some(open_param(app, &key.clone(), fields, captured, move |fields| {
        ParamDialog::new(key.clone(), title.clone(), rows.clone())
            .values(Bind::bound(fields))
            .previews(true)
            .alt_resets(false)
            .extra_buttons(vec![("reset".to_owned(), FooterButton::new(tl!("Reset").to_string(), DialogRole::Other).stays_open(true))])
    }))
}

/// The `edit.fill` params of a confirmed script dialog: the Fill's own, the script and its values.
pub fn params(script: &str, f: &DialogFields, fill: &Value) -> Value {
    let mut p = fill.as_object().cloned().unwrap_or_default();
    p.insert("contents".into(), json!("pattern"));
    p.insert("script".into(), json!(script));
    for c in controls(script, 1, 1).unwrap_or_default() {
        match value(f, &c) {
            Some(v) if c.toggle => p.insert(c.key.into(), json!(v >= 0.5)),
            Some(v) => p.insert(c.key.into(), json!(v)),
            None => None,
        };
    }
    Value::Object(p)
}

/// OK: fill with the script's values, remembered for the next time once the fill succeeded.
pub(crate) fn run(app: &mut PhotocraftApp, ctx: &egui::Context, result: ParamResult) {
    let held = captured(app, &result.key);
    let p = params(script_of(&result.key), &result.fields, held.get("fill").unwrap_or(&Value::Null));
    match app.run(super::fill_ui::COMMAND, p) {
        Ok(_) => result.remember(ctx),
        Err(e) => super::fill_ui::report_error(app, e),
    }
}

/// Reset puts back the values the dialog opened with.
pub(crate) fn footer(app: &mut PhotocraftApp, _ctx: &egui::Context, id: DialogId, action: &str) {
    if action != "reset" {
        return;
    }
    let Some(key) = app.framework.dialogs.get_by_id::<HostedParamDialog>(id).and_then(|d| d.key().map(str::to_owned)) else { return };
    let opening = captured(app, &key).get("opening").cloned().unwrap_or(Value::Null);
    let Some(dialog) = app.framework.dialogs.get_mut_by_id::<HostedParamDialog>(id) else { return };
    for (k, v) in opening.as_object().into_iter().flatten() {
        match v {
            Value::String(s) => dialog.set_field(k.clone(), FieldValue::Text(s.clone())),
            Value::Bool(on) => dialog.set_field(k.clone(), FieldValue::Bool(*on)),
            v => {
                if let Some(n) = v.as_f64() {
                    dialog.set_field(k.clone(), FieldValue::Number(n));
                }
            }
        }
    }
    if let Some(preset) = opening.get("preset").and_then(Value::as_str)
        && let Some(held) = app.framework.captured.get_mut(&key)
    {
        held["lastPreset"] = json!(preset);
    }
}

/// Each pass: Preset › Default sets the factory values and a changed value turns Preset to Custom; the preview follows
/// the values.
pub(crate) fn take(app: &mut PhotocraftApp, ctx: &egui::Context) {
    let ids: Vec<DialogId> = app.framework.dialogs.stack().ids().collect();
    for id in ids {
        let Some(dialog) = app.framework.dialogs.get_by_id::<HostedParamDialog>(id) else { continue };
        let Some(key) = dialog.key().filter(|k| owns(k)).map(str::to_owned) else { continue };
        let fields = dialog.fields().clone();
        let held = captured(app, &key);
        let pattern = held["fill"].get("pattern").and_then(Value::as_str).and_then(|p| photocraft_engine::pattern_cmds::resolve(&app.session, p));
        let (w, h) = pattern.as_ref().map_or((1, 1), |p| (p.width, p.height));
        let Some(controls) = controls(script_of(&key), w, h) else { continue };
        let preset = fields.text("preset").unwrap_or("custom").to_owned();
        let last = held.get("lastPreset").and_then(Value::as_str).unwrap_or("custom").to_owned();
        let Some(dialog) = app.framework.dialogs.get_mut_by_id::<HostedParamDialog>(id) else { continue };
        let mut shown = fields.clone();
        if preset == "default" && last != "default" {
            for (k, v) in factory(&controls).iter() {
                dialog.set_field(k.to_string(), v.clone());
                shown.set(k.to_string(), v.clone());
            }
        } else if preset == "default" && !is_factory(&fields, &controls) {
            dialog.set_field("preset", FieldValue::Text("custom".into()));
            shown.set("preset", "custom");
        }
        let now = shown.text("preset").unwrap_or("custom").to_owned();
        if let Some(held) = app.framework.captured.get_mut(&key) {
            held["lastPreset"] = json!(now);
        }
        let on_path = held["fill"].get("path").is_some_and(Value::is_string);
        let picture = pattern.and_then(|p| preview(ctx, id, (&p, script_of(&key)), &shown, &controls, on_path));
        if let Some(dialog) = app.framework.dialogs.get_mut_by_id::<HostedParamDialog>(id) {
            dialog.set_preview(Some(match picture {
                Some(texture) => PreviewState::Ready(egui::load::SizedTexture::from_handle(&texture)),
                None => PreviewState::Failed(Label::from(tl!("No pattern to preview"))),
            }));
        }
    }
}

/// The preview of the values `f`: `script` laid out over a sample area with pattern `p` (a spiral around its centre), on
/// white; a script that keeps to a path shows a built-in sample curve when the document has a selected path
/// (`on_path`), not the path itself. The texture is kept per dialog and drawn again only when the values or the pattern
/// change.
fn preview(
    ctx: &egui::Context,
    id: DialogId,
    (p, script): (&photocraft_doc::Pattern, &str),
    f: &DialogFields,
    controls: &[Control],
    on_path: bool,
) -> Option<egui::TextureHandle> {
    let values: Vec<f64> = controls.iter().map(|c| c.clamp(value(f, c).unwrap_or(c.default))).collect();
    let stamp = format!("{}:{script}:{on_path}:{values:?}", p.id);
    let cache = egui::Id::unique(("fill-script-preview", id.value()));
    if let Some((seen, texture)) = ctx.data(|d| d.get_temp::<(String, egui::TextureHandle)>(cache))
        && seen == stamp
    {
        return Some(texture);
    }
    let tile = photocraft_compose::pattern::Tile::new(p)?;
    let get = |k: &str| controls.iter().zip(&values).find(|(c, _)| c.key == k).map_or(0.0, |(_, v)| *v);
    let curve = (on_path && uses_path(script)).then(|| sample_curve(PREVIEW));
    let area = photocraft_geom::Rect::new(0, 0, PREVIEW as i32, PREVIEW as i32);
    let px = render(
        script,
        &get,
        1,
        &tile,
        (p.width, p.height),
        Area { rect: area, canvas: area, centre: (f64::from(PREVIEW) / 2.0, f64::from(PREVIEW) / 2.0), path: curve.as_deref() },
    )
    .ok()?;
    let level = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    let rgba: Vec<u8> = px.iter().flat_map(|q| [0, 1, 2].map(|c| level(q[c] * q[3] + (1.0 - q[3]))).into_iter().chain([255])).collect();
    let image = egui::ColorImage::from_rgba_unmultiplied([PREVIEW as usize, PREVIEW as usize], &rgba);
    let texture = ctx.load_texture("fill-script-preview", image, egui::TextureOptions::LINEAR);
    ctx.data_mut(|d| d.insert_temp(cache, (stamp, texture.clone())));
    Some(texture)
}

/// Whether the document has the path `name` the Paths panel selected ("work", "layer" or a saved path).
fn path_exists(app: &PhotocraftApp, name: &str) -> bool {
    let Some(st) = app.session.active() else { return false };
    match name {
        "work" => st.doc.work_path.is_some(),
        "layer" => st
            .active_layer
            .and_then(|id| st.doc.layer(id))
            .is_some_and(|l| matches!(l.content, photocraft_doc::LayerContent::Shape(_)) || l.vector_mask.is_some()),
        name => st.doc.paths.iter().any(|p| p.name == name),
    }
}

#[cfg(test)]
#[path = "fill_script_ui_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "fill_script_symmetry_ui_tests.rs"]
mod symmetry_tests;
