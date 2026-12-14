//! The Properties panel's editor of an adjustment layer: the layer's value over the kind's editor
//! closure, its live preview, its history steps and Reset.

use std::hash::{Hash as _, Hasher as _};

use craft::behavior::EditEvent;
use craft::color_ui::ui::ColorPickerDialog;
use craft::imaging::ui::adjust::{AdjustContext, AdjustDialogCx, AdjustSession, ColorBalanceTone, LevelsClip, TonePicker};
use craft::theme::Srgba;
use craft::ui::dialog::DialogId;
use photocraft_doc::{Adjustment, ColorMode, LayerId};
use photocraft_engine::adjust_params;
use serde_json::{Value, json};

use super::values::{self, ValueCx};
use super::{AdjustAsk, AdjustValue, EditorSetup, answer_color, black_white_auto, black_white_presets, editor, gradient_presets, is_gray, swatches};
use crate::PhotocraftApp;
use crate::color_picker_ui::PickWindow;
use crate::theme::Tokens;
use crate::tone::{self, HistSource};

/// What the Properties editor keeps for the layer it shows; built anew when another layer shows.
pub(crate) struct PropertiesAdjust {
    /// The layer the record belongs to.
    pub layer: LayerId,
    /// The settings the panel found, for Color Balance's Photoshop-style Reset.
    pub session: AdjustSession<AdjustValue>,
    /// The shown entry of the Channel select (an index into `values::tone_channels`).
    pub channel: usize,
    /// The Levels clipping display.
    pub clipping: Option<LevelsClip>,
    /// The tone Color Balance shows, as the editor last reported it; the Reset to defaults sets Midtones.
    pub tone: Option<ColorBalanceTone>,
    /// The Color Picker a colour well opened, while it is open.
    pub pick: Option<ColorPick>,
}

/// A colour well's open Color Picker.
pub(crate) struct ColorPick {
    dialog: DialogId,
    /// The key the editor asked with (`answer_color` finds the field by it).
    key: String,
    /// The colour the picker opened with: an OK that answers it is no edit (a colour the value holds in
    /// finer steps than the picker's would otherwise be rewritten).
    opened: Option<Srgba>,
    /// The value the colour is written into.
    before: AdjustValue,
}

impl PropertiesAdjust {
    fn new(layer: LayerId) -> Self {
        Self { layer, session: AdjustSession::new(), channel: 0, clipping: None, tone: None, pick: None }
    }
}

/// Color Balance's first Reset returns to the settings the panel found, before resetting to defaults.
fn uses_session_reset(kind: &str) -> bool {
    kind == "colorBalance"
}

/// Kinds whose Properties Reset is a history step of its own, "Reset <kind>", apart from the
/// layer's edit step (#19660, measured for Vibrance).
fn reset_is_own_step(kind: &str) -> bool {
    kind == "vibrance"
}

/// Kinds that draw a histogram behind their controls.
fn has_histogram(kind: &str) -> bool {
    matches!(kind, "levels" | "curves" | "threshold")
}

/// Consecutive field edits and Reset share one step. Color Balance keeps its existing per-layer
/// history; for other adjustments, showing a different target or leaving Properties ends the group.
fn layer_key(app: &PhotocraftApp, id: LayerId, kind: &str) -> String {
    let key = format!("properties-adjustment:layer-{}", id.0);
    if kind == "colorBalance" { key } else { format!("{key}:{}:{}", app.session.active_layer_changes(), app.properties_hidden) }
}

fn value_cx(mode: ColorMode, committed: &Value) -> ValueCx {
    ValueCx::new(mode, committed.clone())
}

/// The identity a session tracks: the document and the layer.
fn session_target(doc: u64, id: LayerId) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    (doc, id.0).hash(&mut hasher);
    hasher.finish()
}

/// The Color Balance value with every tone back to 0 (Preserve Luminosity kept).
fn zeroed(mut value: AdjustValue) -> AdjustValue {
    if let AdjustValue::ColorBalance { value, .. } = &mut value {
        value.reset();
    }
    value
}

/// The Properties panel's Reset for an adjustment layer: the `layer.setAdjustment` params. A kind
/// with a session Reset ([`uses_session_reset`]) goes back to the settings the panel
/// found if it edited them since (or since the last Reset), else to the defaults (Tone choice kept
/// in the first case, Midtones shown in the second); either way it is part of the layer's edit
/// step. Other kinds go to the defaults for the document's mode.
pub fn layer_reset(app: &mut PhotocraftApp, id: LayerId, adj: &Adjustment) -> Value {
    let kind = photocraft_engine::commands::adjustment_kind(adj);
    let mode = app.session.active().map_or(ColorMode::Rgb, |s| s.doc.mode);
    let committed = adjust_params::to_params(adj);
    let mut params = if uses_session_reset(kind) {
        let vcx = value_cx(mode, &committed);
        match values::from_params(kind, &committed, &vcx) {
            Ok(found) => {
                let record = app.adjust_session.as_mut().filter(|r| r.layer == id);
                let value = match record {
                    Some(record) => {
                        let was_edited = record.session.is_edited();
                        let value = record.session.reset(|| zeroed(found));
                        if !was_edited {
                            record.tone = Some(ColorBalanceTone::Midtones);
                        }
                        value
                    }
                    None => zeroed(found),
                };
                values::to_params(&value, &vcx, true)
            }
            Err(_) => committed,
        }
    } else if matches!(adj, Adjustment::ColorLookup { .. }) {
        // A new layer's state, as the reference application's reset: no LUT, Dither on, tetrahedral (#18364). The
        // kind's params hold no LUT, so its defaults alone would keep the one loaded.
        json!({"lut": "none", "interpolation": "tetrahedral", "dither": true})
    } else {
        adjust_params::default_for(kind, mode).map_or_else(|_| json!({}), |defaults| adjust_params::to_params(&defaults))
    };
    // The default point curve leaves `pencil` out, and the engine then keeps the layer's own mode: a pencil-drawn
    // layer has to go back to point curves too, as in `commit`.
    if matches!(adj, Adjustment::Curves { .. }) && params.get("pencil").is_none() {
        params["pencil"] = json!(false);
    }
    params["layer"] = json!(id.0);
    if reset_is_own_step(kind) {
        params["historyName"] = json!("Reset");
    // These kinds have no settings handled by this editor.
    } else if !matches!(adj, Adjustment::ColorLookup { .. } | Adjustment::Invert | Adjustment::Unsupported { .. }) {
        params["coalesce"] = json!(layer_key(app, id, kind));
    }
    params
}

/// The Properties-panel editor of an adjustment layer: previews live (`app.live_adjust`) while a
/// control moves and commits one `layer.setAdjustment` per gesture.
///
/// Each pass applies only the edit events its own editor run reports, so a second pass in the same
/// frame repeats nothing.
pub fn layer_editor(app: &mut PhotocraftApp, ui: &mut egui::Ui, id: LayerId, adj: &Adjustment) {
    let t = Tokens::get(ui.ctx());
    match adj {
        Adjustment::ColorLookup { .. } => return crate::adjust_ui::color_lookup_editor(app, ui, id, adj),
        Adjustment::Invert => {
            ui.label(egui::RichText::new(tl!("Invert has no settings.")).color(t.text_faint));
            return;
        }
        Adjustment::Unsupported { psd_key, .. } => {
            let template = "This adjustment ({key}) is kept as imported and can't be edited yet.";
            ui.label(egui::RichText::new(crate::i18n::fmt(tl!(template), &[("key", psd_key)])).color(t.text_faint));
            return;
        }
        _ => {}
    }
    let kind = photocraft_engine::commands::adjustment_kind(adj);
    let Some((doc, mode)) = app.session.active().map(|s| (s.doc.id.0, s.doc.mode)) else { return };
    let committed_params = adjust_params::to_params(adj);
    let vcx = value_cx(mode, &committed_params);
    let committed = match values::from_params(kind, &committed_params, &vcx) {
        Ok(value) => value,
        // A CMYK Channel Mixer has no framework editor yet (#8047): say so in the panel, like an unsupported adjustment
        // above, rather than in the status bar on every frame the layer is shown. The layer is kept as it is.
        Err(err) if err == values::CMYK_MIXER_UNAVAILABLE => {
            ui.label(egui::RichText::new(tl!(values::CMYK_MIXER_UNAVAILABLE)).color(t.text_faint));
            return;
        }
        Err(err) => {
            app.ui.status = err;
            return;
        }
    };

    let mut record = match app.adjust_session.take() {
        Some(record) if record.layer == id => record,
        other => {
            // A colour well's picker of the layer shown before has nothing to answer to.
            if let Some(ColorPick { dialog, .. }) = other.and_then(|r| r.pick) {
                app.framework.dialogs.cancel_by_id(ui.ctx(), dialog);
                app.live_adjust = None;
            }
            PropertiesAdjust::new(id)
        }
    };
    if uses_session_reset(kind) {
        // The panel's body is a memoized view, so a frame that replays it runs no pass of it: the session follows the
        // count of passes the panel showed something else or nothing (`PhotocraftApp::properties_hidden`), which stays
        // put while it shows this layer, replays included.
        record.session.track(session_target(doc, id), app.properties_hidden, &committed);
    }
    follow_color_pick(app, ui, id, &mut record, &committed, &vcx);
    let mut value = match &app.live_adjust {
        Some((layer, params)) if *layer == id => values::from_params(kind, params, &vcx).unwrap_or_else(|_| committed.clone()),
        _ => committed.clone(),
    };

    let gray = is_gray(mode);
    let space = adjust_params::default_space(mode);
    let dynamic = app.session.prefs().interface.dynamic_color_sliders;
    let setup = EditorSetup {
        channels: values::tone_channels(space, gray, None),
        histograms: if has_histogram(kind) {
            values::panel_histograms(&tone::histograms(app, HistSource::BelowLayer(id), space), space, gray, None)
        } else {
            Vec::new()
        },
        gradients: if kind == "gradientMap" { gradient_presets(app) } else { Vec::new() },
        swatches: swatches(app),
        tone: record.tone,
        white_balance: (kind == "vibrance" && app.session.active().is_some_and(|st| adjust_params::white_balance_applies(&st.doc)))
            .then(|| crate::layer_picker::white_balance_armed(app) == Some(id)),
        ..Default::default()
    };
    let armed = crate::layer_picker::armed(app).filter(|(layer, _)| *layer == id).map(|(_, picker)| picker);
    let mut picker: Option<TonePicker> = armed;
    let out = {
        let run = editor(kind, setup);
        let mut cx = AdjustDialogCx::new(AdjustContext::properties(dynamic).gray(gray), &mut picker, &mut record.channel, &mut record.clipping);
        run(ui, &mut value, &mut cx)
    };
    if picker != armed {
        crate::layer_picker::arm(app, id, picker);
    }
    if out.tone.is_some() {
        record.tone = out.tone;
    }

    for event in out.edit {
        match &event {
            EditEvent::Update { value: proposed, .. } => app.live_adjust = Some((id, values::to_params(proposed, &vcx, true))),
            EditEvent::Commit { after, .. } | EditEvent::Set { after, .. } => {
                // Choosing a named Black & White preset, or an editor's Auto button (the Levels
                // panel sends it as a `Set` labelled "Auto"), is a separate History action, just
                // like accepting a colour picker.
                let preset = kind == "blackWhite" && matches!(&event, EditEvent::Set { label, .. } if label.as_ref() == tl!("Preset"));
                let auto = matches!(&event, EditEvent::Set { label, .. } if label.as_ref() == "Auto");
                let key = (!(preset || auto)).then(|| layer_key(app, id, kind));
                commit(app, id, &mut record, &committed, after, &vcx, key);
            }
            EditEvent::Cancel { .. } => app.live_adjust = None,
            _ => {}
        }
    }
    match out.ask {
        Some(AdjustAsk::Auto) => match black_white_auto(app, Some(id), None) {
            Ok(Value::Object(weights)) => {
                let mut params = values::to_params(&value, &vcx, true);
                if let Some(target) = params.as_object_mut() {
                    target.extend(weights);
                }
                match values::from_params(kind, &params, &vcx) {
                    Ok(auto) => {
                        if auto != committed {
                            black_white_presets::mark_custom(ui, &auto);
                        }
                        commit(app, id, &mut record, &committed, &auto, &vcx, None);
                    }
                    Err(err) => app.ui.status = err,
                }
            }
            Ok(_) => {}
            Err(err) => app.ui.status = err,
        },
        Some(AdjustAsk::ImportGradients) => crate::preset_files_ui::import_gradients_dialog(app),
        Some(AdjustAsk::WhiteBalance(on)) => crate::layer_picker::arm_white_balance(app, id, on),
        Some(AdjustAsk::PickColor(request)) if record.pick.is_none() => {
            let (key, opened) = (request.key.clone(), request.color);
            // Properties has no parent dialog for `open_for_request`: the panel holds its picker itself.
            let dialog = crate::color_picker_ui::open_for_window(app, PickWindow::Properties, request);
            record.pick = Some(ColorPick { dialog, key, opened, before: value });
        }
        _ => {}
    }
    app.adjust_session = Some(record);
}

/// Runs one `layer.setAdjustment` for `value` unless it is the layer's committed value, and ends
/// the preview. `coalesce` joins the edit to the step before it.
fn commit(
    app: &mut PhotocraftApp,
    id: LayerId,
    record: &mut PropertiesAdjust,
    committed: &AdjustValue,
    value: &AdjustValue,
    vcx: &ValueCx,
    coalesce: Option<String>,
) {
    if value != committed {
        let rev = app.session.active().map(|s| s.revision);
        let mut params = values::to_params(value, vcx, true);
        // A point curve's params leave `pencil` out, and the engine then keeps the layer's own mode: say it, so Edit
        // points from the pencil turns the layer back to point curves.
        if matches!(value, AdjustValue::Curves { .. }) && params.get("pencil").is_none() {
            params["pencil"] = json!(false);
        }
        params["layer"] = json!(id.0);
        if let Some(key) = coalesce {
            params["coalesce"] = json!(key);
        }
        record.session.edited();
        if let Err(err) = app.run("layer.setAdjustment", params) {
            app.ui.status = err;
        }
        tone::keep_after_commit(app, id, rev);
    }
    app.live_adjust = None;
}

/// A colour well's Color Picker while it is open: its colour previews on the layer. Once it
/// closed, OK's colour is one edit and Cancel (or OK without a colour) leaves the layer as it was.
fn follow_color_pick(app: &mut PhotocraftApp, ui: &egui::Ui, id: LayerId, record: &mut PropertiesAdjust, committed: &AdjustValue, vcx: &ValueCx) {
    let Some(pick) = record.pick.take() else { return };
    match app.framework.dialogs.get_by_id::<ColorPickerDialog>(pick.dialog).map(ColorPickerDialog::current) {
        Some(current) => {
            if let Some(picked) = current {
                let mut preview = pick.before.clone();
                if answer_color(&mut preview, &pick.key, picked.color) {
                    app.live_adjust = Some((id, values::to_params(&preview, vcx, true)));
                }
            }
            record.pick = Some(pick);
        }
        None => match crate::color_picker_ui::answer_for_window(app, PickWindow::Properties) {
            Some((key, color)) if key == pick.key && Some(color) != pick.opened => {
                let mut answered = pick.before;
                if answer_color(&mut answered, &key, color) {
                    if answered != *committed {
                        black_white_presets::mark_custom(ui, &answered);
                    }
                    commit(app, id, record, committed, &answered, vcx, None);
                } else {
                    app.live_adjust = None;
                }
            }
            _ => app.live_adjust = None,
        },
    }
}
