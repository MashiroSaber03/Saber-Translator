//! #14919: a new Inner Glow starts with the values of the last Inner Glow committed with OK, also on another
//! document; Cancel doesn't change them, and Reset to Default still gives the factory values.

use craft::imaging::layer_style::{EffectKind, StyleValue};
use craft::theme::Srgba;
use serde_json::{Value, json};

use super::tests::{app_with_layer, cancel, draft, edit, first_of, ok};
use super::{DialogId, open, reset_to_default, style_params_json};
use crate::PhotocraftApp;

/// Opens the dialog on a new Inner Glow of the active layer.
fn new_glow(app: &mut PhotocraftApp) -> DialogId {
    open(app, Some(EffectKind::InnerGlow.key())).unwrap()
}

fn values(app: &PhotocraftApp, id: DialogId) -> Value {
    let glow = first_of(app, id, EffectKind::InnerGlow);
    style_params_json(&draft(app, id).style.effect(glow).unwrap().params)
}

/// OK on a new Inner Glow with Normal, Opacity 100, black and Size 10; returns the committed values.
fn commit_glow(app: &mut PhotocraftApp) -> Value {
    let id = new_glow(app);
    let glow = first_of(app, id, EffectKind::InnerGlow);
    edit(app, id, |d| {
        d.set_param(glow, "blend", StyleValue::Text("Normal".into()));
        d.set_param(glow, "opacity", StyleValue::Number(100.0));
        d.set_param(glow, "color", StyleValue::Color(Srgba::from_rgb_array([0.0; 3])));
        d.set_param(glow, "size", StyleValue::Number(10.0));
    });
    let committed = values(app, id);
    ok(app, id);
    committed
}

/// A new document with a layer.
fn other_document(app: &mut PhotocraftApp) {
    app.run("file.new", json!({"width": 48, "height": 48})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
}

#[test]
fn a_new_inner_glow_starts_with_the_last_committed_values_on_another_document() {
    let mut app = app_with_layer(48);
    let first = new_glow(&mut app);
    let factory = values(&app, first);
    cancel(&mut app, first);
    let committed = commit_glow(&mut app);
    assert_ne!(committed, factory, "the committed glow differs from the factory one");
    other_document(&mut app);
    let id = new_glow(&mut app);
    assert_eq!(values(&app, id), committed);
}

#[test]
fn cancel_does_not_change_the_starting_values() {
    let mut app = app_with_layer(48);
    let committed = commit_glow(&mut app);
    other_document(&mut app);
    let id = new_glow(&mut app);
    let glow = first_of(&app, id, EffectKind::InnerGlow);
    edit(&mut app, id, |d| d.set_param(glow, "opacity", StyleValue::Number(40.0)));
    cancel(&mut app, id);
    let id = new_glow(&mut app);
    assert_eq!(values(&app, id), committed, "the cancelled 40 is not reused");
}

/// The values Reset to Default gives a new Inner Glow; the dialog stays open.
fn reset_values(app: &mut PhotocraftApp) -> Value {
    let id = new_glow(app);
    let glow = first_of(app, id, EffectKind::InnerGlow);
    reset_to_default(app, id, glow);
    let reset = values(app, id);
    cancel(app, id);
    reset
}

#[test]
fn reset_to_default_still_gives_the_factory_values() {
    let mut before = app_with_layer(48);
    let factory = reset_values(&mut before);
    let mut app = app_with_layer(48);
    let committed = commit_glow(&mut app);
    other_document(&mut app);
    let reset = reset_values(&mut app);
    assert_ne!(reset, committed);
    assert_eq!(reset, factory, "the last OK does not change what Reset to Default gives");
}

#[test]
fn reset_to_a_partial_saved_default_replaces_every_remembered_field() {
    let mut before = app_with_layer(48);
    let mut want = reset_values(&mut before);
    want["opacity"] = json!(18.0);
    let mut app = app_with_layer(48);
    commit_glow(&mut app);
    app.run("layer.layerStyle.makeDefault", json!({"kind": "innerGlow", "params": {"opacity": 18.0}})).unwrap();
    other_document(&mut app);
    assert_eq!(reset_values(&mut app), want, "the saved Opacity over the factory values, none of the last OK's");
}
