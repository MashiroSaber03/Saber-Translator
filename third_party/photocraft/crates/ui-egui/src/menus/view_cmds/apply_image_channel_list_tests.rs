//! #14484: Image > Apply Image. The Channel dropdown lists the channels of the chosen source layer: the
//! composite, the colour channels, that layer's Layer Mask (only when it has one) and Transparency (a layer, not
//! Merged), then the alpha channels, in that order. "selection" is not offered. The list follows the Layer row; each
//! layer has its own row, and the chosen one decides the channel the command reads.
//!
//! A rule separates the alpha channels from the preceding entries when alpha channels are offered (#21335).

use craft::ui::dialog::DialogId;
use craft::ui::patterns::form_dialogs::{DialogFields, FieldValue, Param, ParamKind};
use egui::accesskit::Role;
use egui_kittest::{Harness, kittest::Queryable};
use serde_json::json;

use super::*;
use crate::PhotocraftApp;

/// RGB 8 bit with a Background, a layer "Top" without a mask, a layer "Masked" with a layer mask and the alpha
/// channel "Alpha 1".
fn target() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 16, "height": 12})).unwrap();
    app.run("layer.new.layer", json!({"name": "Top"})).unwrap();
    app.run("layer.new.layer", json!({"name": "Masked"})).unwrap();
    app.run("layer.layerMask.revealAll", json!({})).unwrap();
    app.run("channel.new", json!({"name": "Alpha 1", "fill": "white"})).unwrap();
    app.sync_views();
    app
}

fn rows(app: &PhotocraftApp) -> Vec<Param> {
    crate::i18n::with_language(crate::i18n::Lang::EN, || channel_form(app, "image.applyImage").expect("Apply Image has a form").0)
}

/// The Channel row shown while the Layer row holds `layer`: `sourceChannel` for the layer the dialog opens on,
/// else the layer's own.
fn channel_row<'a>(rows: &'a [Param], layer: &str) -> &'a Param {
    let own = target_channel_key(layer);
    let default = rows.iter().find(|p| p.key == "sourceLayer").and_then(|p| match &p.kind {
        ParamKind::Choice { default, .. } => default.clone(),
        _ => None,
    });
    let key = if default.as_deref() == Some(layer) { "sourceChannel" } else { own.as_str() };
    rows.iter().find(|p| p.key == key).unwrap_or_else(|| panic!("a Channel row for {layer}"))
}

/// `(id, label)` of the row's options.
fn entries(row: &Param) -> Vec<(String, String)> {
    match &row.kind {
        ParamKind::Choice { options, .. } => options.iter().map(|(id, label)| (id.clone(), label.as_str().to_owned())).collect(),
        other => panic!("{} is {other:?}", row.key),
    }
}

fn ids(row: &Param) -> Vec<String> {
    entries(row).into_iter().map(|(id, _)| id).collect()
}

fn labels(row: &Param) -> Vec<String> {
    entries(row).into_iter().map(|(_, label)| label).collect()
}

#[test]
fn the_channel_list_is_the_chosen_layers_in_the_reference_order() {
    let rows = rows(&target());
    let merged = channel_row(&rows, "merged");
    assert_eq!(labels(merged), ["RGB", "Red", "Green", "Blue", "Alpha 1"], "Merged has no Transparency");
    let top = channel_row(&rows, "Top");
    assert_eq!(labels(top), ["RGB", "Red", "Green", "Blue", "Transparency", "Alpha 1"], "a layer without a mask");
    let masked = channel_row(&rows, "Masked");
    assert_eq!(labels(masked), ["RGB", "Red", "Green", "Blue", "Layer Mask", "Transparency", "Alpha 1"], "a layer with a mask");
}

type ChannelHarness = Harness<'static, Box<PhotocraftApp>>;

fn source_channel_harness(app: Box<PhotocraftApp>) -> (ChannelHarness, DialogId) {
    let ctx = app.ctx().clone();
    let mut h = Harness::builder().with_context(ctx.clone()).with_size(egui::vec2(1400.0, 900.0)).with_max_steps(64).build_eframe(move |_| app);
    h.run_steps(3);
    let reply = crate::menus::invoke(h.state_mut(), &ctx, "image.applyImage", json!({})).unwrap();
    let want = reply["dialog"].as_str().expect("the reply names a dialog");
    let id =
        h.state().framework.dialogs.open_dialogs().into_iter().map(|dialog| dialog.id).find(|id| id.value().to_string() == want).expect("Apply Image is open");
    h.run_steps(4);
    (h, id)
}

fn source_channel_positions<const N: usize>(h: &mut ChannelHarness, dialog: DialogId, layer: &str, choices: [&str; N]) -> [f32; N] {
    let ctx = h.ctx.clone();
    h.state_mut().framework.dialogs.set_json_field(&ctx, dialog, "sourceLayer", json!(layer)).unwrap();
    h.run_steps(3);
    h.get_by_role_and_label(Role::ComboBox, "Channel").click();
    h.run_steps(3);
    let positions = choices.map(|choice| h.get_by_role_and_label(Role::ListBoxOption, choice).rect().center().y);
    h.key_press(egui::Key::Escape);
    h.run_steps(2);
    positions
}

#[test]
fn a_rule_separates_alpha_channels_in_every_source_layer_popup() {
    let (mut h, dialog) = source_channel_harness(target());
    for (layer, preceding) in [("merged", "Blue"), ("Top", "Transparency"), ("Masked", "Transparency"), ("Background", "Blue")] {
        let [red, green, before_alpha, alpha] = source_channel_positions(&mut h, dialog, layer, ["Red", "Green", preceding, "Alpha 1"]);
        assert!(alpha - before_alpha > green - red + 1.0, "{layer}: a separator before the alpha channel");
    }
    let mut app = target();
    app.run("channel.delete", json!({"channel": "Alpha 1"})).unwrap();
    let (mut h, dialog) = source_channel_harness(app);
    let [red, green, blue, transparency] = source_channel_positions(&mut h, dialog, "Top", ["Red", "Green", "Blue", "Transparency"]);
    assert!((blue - green - (green - red)).abs() < 0.5 && (transparency - blue - (green - red)).abs() < 0.5, "a list without alpha is consecutive");
}

/// The ids the command reads are the ones it read before.
#[test]
fn the_ids_sent_for_the_entries_that_stay_are_unchanged() {
    let rows = rows(&target());
    assert_eq!(ids(channel_row(&rows, "Masked")), ["RGB", "Red", "Green", "Blue", "mask", "transparency", "Alpha 1"]);
}

#[test]
fn selection_is_not_offered_and_the_layer_mask_follows_the_source_layer_not_the_active_one() {
    let app = target();
    // The active layer is "Masked", which has a mask: "Top" and Merged still do not list one.
    let rows = rows(&app);
    for layer in ["merged", "Top", "Masked"] {
        assert!(!ids(channel_row(&rows, layer)).contains(&"selection".to_owned()), "{layer}");
    }
    assert!(!ids(channel_row(&rows, "Top")).contains(&"mask".to_owned()));
    assert!(!ids(channel_row(&rows, "merged")).contains(&"mask".to_owned()));
}

#[test]
fn a_grayscale_source_lists_only_gray() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 16, "height": 12, "mode": "grayscale"})).unwrap();
    app.sync_views();
    let rows = rows(&app);
    // A one-layer document lists that layer alone.
    let layer = rows.iter().find(|p| p.key == "sourceChannel").expect("a Channel row");
    assert_eq!(labels(layer), ["Gray"]);
}

/// Only the chosen layer's row is shown, and the channel it holds is the one sent.
#[test]
fn the_chosen_layers_row_decides_the_channel() {
    let mut fields = DialogFields::new();
    fields.set("sourceLayer", "Masked");
    fields.set("sourceChannel", "RGB");
    fields.set(target_channel_key("Masked"), "mask");
    fields.set(target_channel_key("Top"), "transparency");
    apply_image_source_derive(&mut fields);
    assert_eq!(fields.bool(&target_channel_shown_key("Masked")), Some(true));
    assert_eq!(fields.bool(&target_channel_shown_key("Top")), Some(false));
    assert_eq!(fields.bool(DEFAULT_CHANNEL_SHOWN), Some(false), "the opening layer's row is hidden");
    let Some(FieldValue::Json(source)) = fields.get("source") else { panic!("the layer sends its own channel") };
    assert_eq!(source["channel"], json!("mask"));
    assert_eq!(source["layer"], json!("Masked"));

    // Back on the layer the dialog opens on, its row decides and the flat keys carry the choice, as before.
    fields.set("sourceLayer", "merged");
    apply_image_source_derive(&mut fields);
    assert_eq!(fields.bool(DEFAULT_CHANNEL_SHOWN), Some(true));
    assert_eq!(fields.bool(&target_channel_shown_key("Masked")), Some(false));
    assert!(fields.get("source").is_none(), "Merged with a plain channel sends the flat keys");
}

/// A Grayscale document lists Gray alone for every source, whatever alpha channels or masks it holds.
#[test]
fn a_grayscale_source_with_alpha_and_a_mask_still_lists_only_gray() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 16, "height": 12, "mode": "grayscale"})).unwrap();
    app.run("layer.new.layer", json!({"name": "Masked"})).unwrap();
    app.run("layer.layerMask.revealAll", json!({})).unwrap();
    app.run("channel.new", json!({"name": "Alpha 1", "fill": "white"})).unwrap();
    app.sync_views();
    let rows = rows(&app);
    for layer in ["merged", "Masked"] {
        assert_eq!(labels(channel_row(&rows, layer)), ["Gray"], "{layer}");
    }
}

/// A layer inside a group was not measured: it keeps the shared list (which has Selection and no Layer Mask), not
/// the top-level layer's own.
#[test]
fn a_layer_inside_a_group_keeps_the_shared_list() {
    let mut app = target();
    app.run("layer.groupLayers", json!({})).unwrap();
    app.sync_views();
    let rows = rows(&app);
    assert!(app.session.active().unwrap().doc.layers.iter().all(|l| l.name != "Masked"), "Masked is inside the group");
    let nested = channel_row(&rows, "Masked");
    let ids = ids(nested);
    assert!(!ids.contains(&"mask".to_owned()) && ids.contains(&"selection".to_owned()), "{ids:?}");
}
