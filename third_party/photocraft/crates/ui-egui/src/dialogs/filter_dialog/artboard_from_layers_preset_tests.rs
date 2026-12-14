//! #14575: Artboard from Layers' Preset menu fills Width and Height, editing either shows Custom again, and OK stores
//! the preset's name on the board.

use craft::ui::patterns::form_dialogs::HostedParamDialog;
use serde_json::json;

use crate::{PhotocraftApp, Services};

const CMD: &str = "layer.new.artboardFromLayers";

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
    app.run("file.new", json!({"width": 800, "height": 600})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("select.rect", json!({"x": 100, "y": 100, "width": 200, "height": 150})).unwrap();
    app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
    app.run("select.deselect", json!({})).unwrap();
    app
}

fn passes(app: &mut PhotocraftApp) {
    for _ in 0..3 {
        crate::dialogs::testing::show(app);
    }
}

fn set(app: &mut PhotocraftApp, id: craft::ui::dialog::DialogId, key: &str, value: serde_json::Value) {
    crate::new_layer_ui::testing::set(app, id, key, value).unwrap();
    passes(app);
}

fn value(app: &PhotocraftApp, id: craft::ui::dialog::DialogId, key: &str) -> (Option<String>, Option<i64>) {
    let fields = app.framework.dialogs.get_by_id::<HostedParamDialog>(id).unwrap().fields();
    (fields.text(key).map(str::to_owned), fields.int(key))
}

#[test]
fn a_picked_preset_fills_the_size_and_an_edit_shows_custom_again() {
    let mut app = app();
    let id = crate::filter_dialog::open(&mut app, CMD).unwrap();
    passes(&mut app);
    assert_eq!(value(&app, id, "preset").0.as_deref(), Some(""), "the dialog opens on Custom");
    set(&mut app, id, "preset", json!("iPhone 14"));
    let (w, h) = (value(&app, id, "width").1, value(&app, id, "height").1);
    assert!(w.is_some() && h.is_some() && w != Some(200), "the size follows the preset: {w:?} x {h:?}");
    set(&mut app, id, "width", json!(w.unwrap() + 7));
    assert_eq!(value(&app, id, "preset").0.as_deref(), Some(""), "a hand-edited size is Custom");
    assert_eq!(value(&app, id, "width").1, w.map(|w| w + 7), "the typed width stays");
}

#[test]
fn ok_stores_the_preset_name_and_the_preset_size_on_the_board() {
    let mut app = app();
    let id = crate::filter_dialog::open(&mut app, CMD).unwrap();
    passes(&mut app);
    set(&mut app, id, "preset", json!("iPhone 14"));
    let ctx = app.ctx().clone();
    crate::dialogs::confirm(&mut app, &ctx, id).unwrap();
    passes(&mut app);
    let st = app.session.active().unwrap();
    let board = st.doc.artboards().into_iter().next().expect("a board").2.clone();
    assert_eq!(board.preset, "iPhone 14");
    assert_eq!((board.rect.width(), board.rect.height()), (390, 844));
}

#[test]
fn custom_stores_no_name_and_an_unknown_preset_is_an_error_not_a_panic() {
    let mut app = app();
    app.run(CMD, json!({"preset": "Custom", "width": 300, "height": 200})).unwrap();
    assert_eq!(app.session.active().unwrap().doc.artboards().into_iter().next().unwrap().2.preset, "");
    let mut app = self::app();
    assert!(app.run(CMD, json!({"preset": "No such board"})).is_err());
    assert!(app.run(CMD, json!({"preset": 5})).is_err());
    assert!(app.session.active().unwrap().doc.artboards().is_empty(), "nothing was made");
}

#[test]
fn without_a_preset_the_command_behaves_as_before() {
    let mut app = app();
    app.run(CMD, json!({"width": 300, "height": 200})).unwrap();
    let board = app.session.active().unwrap().doc.artboards().into_iter().next().unwrap().2.clone();
    assert_eq!((board.rect.width(), board.rect.height(), board.preset.as_str()), (300, 200, ""));
}

#[test]
fn preset_set_before_first_pass_is_applied_and_reopening_starts_on_custom() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
    app.run("file.new", json!({"width": 1000, "height": 1000})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("select.rect", json!({"x": 0, "y": 0, "width": 200, "height": 150})).unwrap();
    app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
    app.run("select.deselect", json!({})).unwrap();

    // Setting `preset` right after `open` (before any UI pass) still fills Width and Height and survives subsequent passes.
    let id = crate::filter_dialog::open(&mut app, CMD).unwrap();
    crate::new_layer_ui::testing::set(&mut app, id, "preset", json!("iPhone 14")).unwrap();
    let ctx = app.ctx().clone();
    crate::dialogs::take_results(&mut app, &ctx);
    passes(&mut app);
    assert_eq!(value(&app, id, "preset").0.as_deref(), Some("iPhone 14"));
    assert_eq!((value(&app, id, "width").1, value(&app, id, "height").1), (Some(390), Some(844)));
    crate::dialogs::confirm(&mut app, &ctx, id).unwrap();
    passes(&mut app);

    // Reopening on a top-level layer whose bounds match the last preset's size still opens on Custom (`""`).
    app.run("layer.new.layer", json!({})).unwrap();
    let top = app.session.active().unwrap().doc.layers.first().unwrap().id;
    app.session
        .edit(" lift ", |doc, _| {
            if let Some(aid) = doc.artboard_of(top)
                && let Some(pos) = doc.layer(aid).and_then(|a| a.children().and_then(|cs| cs.iter().position(|l| l.id == top)))
            {
                let layer = doc.layer_mut(aid).unwrap().children_mut().unwrap().remove(pos);
                doc.layers.push(layer);
            }
            Ok(())
        })
        .unwrap();
    app.run("layer.select", json!({"layer": top.0})).unwrap();
    app.run("select.rect", json!({"x": 0, "y": 0, "width": 390, "height": 844})).unwrap();
    app.run("edit.fill", json!({"color": "#00ff00"})).unwrap();
    app.run("select.deselect", json!({})).unwrap();

    let id2 = crate::filter_dialog::open(&mut app, CMD).unwrap();
    assert_eq!(value(&app, id2, "preset").0.as_deref(), Some(""), "preset is not remembered across openings");
    passes(&mut app);
    assert_eq!(value(&app, id2, "preset").0.as_deref(), Some(""), "stays Custom even when bounds match the previous preset");
}
