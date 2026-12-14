//! #18167: in the desktop app a `layer.new.layerFromBackground` request with a mode greyed in a Grayscale or Lab
//! document opens the reduced New Layer dialog with Mode Normal and the request's other values. OK converts with
//! Normal; Cancel leaves the Background and History and says it was cancelled; a valid mode converts at once, and
//! `engine.execute` (programmatic, never a dialog) refuses the greyed mode as the headless command does.

use craft::automation::{ControlRequest, Reply};
use photocraft_doc::{BlendMode, LabelColor, Layer};
use serde_json::{Value, json};

use super::COMMAND;
use crate::PhotocraftApp;
use crate::new_layer_ui::testing::{fields, set, top};

fn app(mode: &str, depth: u32) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 16, "height": 16, "mode": mode, "depth": depth})).unwrap();
    assert!(has_background(&app), "the fixture starts with a Background");
    app
}

fn invoke(app: &mut PhotocraftApp, params: Value) -> Result<Value, String> {
    let ctx = app.ctx().clone();
    crate::menus::invoke(app, &ctx, COMMAND, params)
}

fn control(app: &mut PhotocraftApp, method: &str, params: Value) -> Value {
    let ctx = app.ctx().clone();
    let (req, _rx) = ControlRequest::new(method, params);
    match crate::control::handle(app, &ctx, &req) {
        Reply::Done(v) => v,
        _ => panic!("{method}: expected an immediate reply"),
    }
}

fn has_background(app: &PhotocraftApp) -> bool {
    app.session.active().unwrap().doc.background().is_some()
}

fn bottom(app: &PhotocraftApp) -> &Layer {
    app.session.active().unwrap().doc.layers.first().unwrap()
}

fn steps(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

fn dialog_open(app: &PhotocraftApp) -> bool {
    app.framework.dialogs.stack().top().is_some()
}

#[test]
fn a_greyed_mode_opens_the_dialog_with_normal_and_the_other_values() {
    for (mode, depth, blend) in [("grayscale", 8, "Hue"), ("grayscale", 32, "Screen"), ("lab", 8, "Darken"), ("lab", 16, "Divide")] {
        let mut app = app(mode, depth);
        let before = steps(&app);
        let reply = invoke(&mut app, json!({"mode": blend, "opacity": 0.4, "name": "Base", "color": "red"})).unwrap();
        assert!(reply["dialog"].is_string(), "{mode} {depth}: {reply}");
        assert_eq!(reply["greyedMode"], blend, "{mode} {depth}: the reply says why it asks");
        assert!(has_background(&app), "{mode} {depth}: nothing converts until OK");
        assert_eq!(steps(&app), before, "{mode} {depth}");
        let id = top(&app);
        let f = fields(&app, id);
        assert_eq!(f.text("mode"), Some(BlendMode::Normal.key()), "{mode} {depth}: Mode Normal");
        assert_eq!(f.number("opacity"), Some(40.0), "{mode} {depth}: Opacity 40%");
        assert_eq!(f.text("name"), Some("Base"), "{mode} {depth}");
        assert_eq!(f.text("color"), Some(LabelColor::Red.id()), "{mode} {depth}");
        // The dialog's Mode list greys the same mode.
        let greyed = photocraft_engine::commands::parse_blend(blend).unwrap();
        assert!(set(&mut app, id, "mode", json!(greyed.key())).is_err(), "{mode} {depth}: {blend} is greyed in the list");
    }
}

#[test]
fn ok_converts_with_normal_in_one_step() {
    let mut app = app("grayscale", 8);
    invoke(&mut app, json!({"mode": "Luminosity", "opacity": 0.4})).unwrap();
    let before = steps(&app);
    let id = top(&app);
    crate::dialogs::testing::confirm(&mut app, id).unwrap();
    assert!(!has_background(&app), "the Background became a layer");
    assert_eq!(steps(&app), before + 1, "in one History step");
    let l = bottom(&app);
    assert_eq!((l.name.as_str(), l.blend), ("Layer 0", BlendMode::Normal));
    assert!((l.opacity - 0.4).abs() < 1e-6, "{}", l.opacity);
    assert!(!app.ui.status.contains("cancelled"), "{}", app.ui.status);
}

#[test]
fn cancel_leaves_the_background_and_says_it_was_cancelled() {
    let mut app = app("lab", 8);
    let before = steps(&app);
    invoke(&mut app, json!({"mode": "Difference", "opacity": 0.4})).unwrap();
    let id = top(&app);
    crate::dialogs::testing::cancel(&mut app, id).unwrap();
    assert!(!dialog_open(&app));
    assert!(has_background(&app), "the Background stays");
    assert_eq!(steps(&app), before, "History unchanged");
    assert!(app.ui.status.contains("cancelled"), "the cancel is reported: {}", app.ui.status);

    // A plain menu Cancel reports nothing.
    let mut plain = self::app("lab", 8);
    invoke(&mut plain, json!({})).unwrap();
    let id = top(&plain);
    crate::dialogs::testing::cancel(&mut plain, id).unwrap();
    assert!(!plain.ui.status.contains("cancelled"), "{}", plain.ui.status);
}

#[test]
fn a_valid_mode_converts_at_once() {
    let mut app = app("grayscale", 8);
    invoke(&mut app, json!({"mode": "Multiply", "opacity": 0.4})).unwrap();
    assert!(!dialog_open(&app), "no dialog");
    assert!(!has_background(&app));
    assert_eq!(bottom(&app).blend, BlendMode::Multiply);
}

#[test]
fn documents_it_was_not_measured_in_and_engine_execute_keep_the_refusal() {
    // RGB 32-bit greys Screen, but its scripted conversion was not measured: the request is refused, no dialog.
    let mut rgb32 = app("rgb", 32);
    let err = invoke(&mut rgb32, json!({"mode": "Screen"})).unwrap_err();
    assert!(err.contains("Screen"), "{err}");
    assert!(!dialog_open(&rgb32) && has_background(&rgb32));

    // `engine.execute` never opens a dialog: it refuses the mode by name, as headless.
    let mut gray = app("grayscale", 8);
    let r = control(&mut gray, "engine.execute", json!({"command": COMMAND, "params": {"mode": "Hue"}}));
    assert_eq!(r["ok"], false, "{r}");
    assert!(r.to_string().contains("Hue"), "{r}");
    assert!(!dialog_open(&gray) && has_background(&gray));
    // `ui.menu.invoke` behaves like the menu: it asks.
    let r = control(&mut gray, "ui.menu.invoke", json!({"id": COMMAND, "params": {"mode": "Hue"}}));
    assert_eq!(r["ok"], true, "{r}");
    assert!(dialog_open(&gray), "{r}");
}
