//! #17471: a Color fill run without the dialog (control channel, action playback, a headless session) becomes the
//! colour the Fill dialog starts on next time, as a dialog fill does. Fills with other contents and fills that fail
//! leave the remembered colour and Contents alone; the colour outlives a restart.

use craft::automation::actions::{Action, ActionStep};
use craft::automation::{ControlRequest, Reply};
use craft::ui::patterns::form_dialogs::HostedParamDialog;
use photocraft_engine::actions_cmds::ActionsExt;
use serde_json::{Value, json};

use super::*;
use crate::smart_filter_dialog::tests::{cancel, confirm, set};

const GREEN: [f32; 3] = [0x33 as f32 / 255.0, 0xcc as f32 / 255.0, 0x66 as f32 / 255.0];
const BLUE: [f32; 3] = [0.0, 0.0, 1.0];

/// A 40×30 document with a pixel layer, after a dialog Color fill with #33cc66.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 40, "height": 30, "background": "white"})).unwrap();
    app.run("layer.new.layer", json!({"name": "Paint"})).unwrap();
    app.run("tools.setColors", json!({"foreground": "#ff0000", "background": "#ffffff"})).unwrap();
    let id = open(&mut app);
    set(&mut app, id, "contents", json!("color"));
    set(&mut app, id, "color", json!(hex(GREEN)));
    confirm(&mut app, id);
    assert_eq!(shown(&mut app), ("color".to_string(), GREEN), "the dialog remembers its own fill");
    app
}

/// The Contents and Color the Fill dialog opens with (the colour its picker starts on), closing it again.
fn shown(app: &mut PhotocraftApp) -> (String, [f32; 3]) {
    let id = open(app);
    let fields = app.framework.dialogs.get_by_id::<HostedParamDialog>(id).expect("the Fill dialog").fields().clone();
    cancel(app, id);
    (fields.text("contents").expect("Contents").to_string(), fields.color("color").expect("Color"))
}

fn close(a: [f32; 3], b: [f32; 3]) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() < 0.5 / 255.0)
}

/// `edit.fill` with `params` through the control channel, as a script sends it.
fn control_fill(app: &mut PhotocraftApp, params: Value) -> Value {
    let ctx = app.ctx().clone();
    let (req, _rx) = ControlRequest::new("engine.execute", json!({"command": "edit.fill", "params": params}));
    match crate::control::handle(app, &ctx, &req) {
        Reply::Done(v) => v,
        _ => panic!("expected an immediate reply"),
    }
}

#[test]
fn a_control_channel_color_fill_becomes_the_dialogs_color() {
    let mut app = app();
    control_fill(&mut app, json!({"contents": "color", "color": "#0000ff"}));
    let (contents, color) = shown(&mut app);
    assert!(close(color, BLUE), "{color:?}");
    assert_eq!(contents, "color");
}

#[test]
fn a_played_action_color_fill_becomes_the_dialogs_color() {
    let mut app = app();
    let step = ActionStep::new("edit.fill", json!({"contents": "color", "color": "#0000ff"}));
    app.session.actions_mut().list.push(Action::new("Blue fill", vec![step])).unwrap();
    app.run("actions.play", json!({"action": "Blue fill"})).unwrap();
    assert!(close(shown(&mut app).1, BLUE));
}

#[test]
fn the_dialog_starts_on_a_color_filled_in_the_session_directly() {
    let mut app = app();
    app.session.execute("edit.fill", json!({"contents": "color", "color": "#0000ff"})).unwrap();
    assert!(close(shown(&mut app).1, BLUE));
    // A later dialog fill wins again.
    let id = open(&mut app);
    set(&mut app, id, "color", json!(hex(GREEN)));
    confirm(&mut app, id);
    assert!(close(shown(&mut app).1, GREEN));
}

#[test]
fn other_contents_leave_the_remembered_color_and_contents_alone() {
    let mut app = app();
    app.run("edit.fill", json!({"contents": "color", "color": "#0000ff"})).unwrap();
    for contents in ["foreground", "background", "black", "gray", "white", "pattern"] {
        app.run("edit.fill", json!({"contents": contents})).unwrap_or_else(|e| panic!("{contents}: {e}"));
        let (shown_contents, color) = shown(&mut app);
        assert!(close(color, BLUE), "{contents}: {color:?}");
        assert_eq!(shown_contents, "color", "{contents}");
    }
    // The old form without `color` fills with the foreground: it is not a picked colour.
    app.run("edit.fill", json!({})).unwrap();
    assert!(close(shown(&mut app).1, BLUE));
}

#[test]
fn a_failed_color_fill_remembers_nothing() {
    let mut app = app();
    for bad in [
        json!({"contents": "color", "color": "#0000ff", "mode": "nope"}),
        json!({"contents": "color", "color": "#0000ff", "opacity": "half"}),
        json!({"contents": "color", "color": "#0000ff", "layer": 9999}),
        json!({"contents": "color", "color": "#0000ff80", "colorCmyk": [0.0, 0.0, 0.0, 1.0]}),
    ] {
        assert!(app.run("edit.fill", bad.clone()).is_err(), "{bad}");
        assert!(close(shown(&mut app).1, GREEN), "{bad}");
    }
    app.run("file.close", json!({"save": false})).unwrap();
    assert!(app.run("edit.fill", json!({"contents": "color", "color": "#0000ff"})).is_err(), "no document");
    assert_eq!(app.session.prefs().dialogs.get(photocraft_engine::fill_cmds::REMEMBERED_COLOR), Some(&json!({"color": hex(GREEN)})));
}

#[test]
fn the_scripted_color_and_its_inks_outlive_a_restart() {
    use craft::theme::Srgba;
    let mut app = app();
    let inks = [0.25, 0.5, 0.75, 0.0];
    app.run("edit.fill", json!({"contents": "color", "color": "#0000ff", "colorCmyk": inks})).unwrap();
    let prefs = app.session.prefs().clone();

    let mut restarted = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    restarted.session.edit_prefs(|p| *p = prefs);
    restarted.framework.move_memories(&mut restarted.session);
    restarted.run("file.new", json!({"width": 8, "height": 8})).unwrap();
    let id = open(&mut restarted);
    let fields = restarted.framework.dialogs.get_by_id::<HostedParamDialog>(id).unwrap().fields().clone();
    cancel(&mut restarted, id);
    let color = fields.color("color").unwrap();
    assert!(close(color, BLUE), "{color:?}");
    assert_eq!(crate::color_picker_ui::request_inks(&fields, "color", Srgba::from_rgb_array(color)), Some(inks));
}

#[test]
fn an_rgb_only_scripted_fill_drops_the_inks_an_earlier_fill_of_that_rgb_kept() {
    use craft::theme::Srgba;
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 4, "height": 4, "mode": "cmyk"})).unwrap();
    let inks = [0.5, 0.5, 0.5, 1.0];
    app.run("tools.setColors", json!({"foreground": "#000000", "foregroundCmyk": inks})).unwrap();
    // A dialog fill of black with the foreground's inks keeps them for the next open.
    let id = open(&mut app);
    set(&mut app, id, "contents", json!("color"));
    confirm(&mut app, id);
    app.run("tools.setColors", json!({"foreground": "#ffffff"})).unwrap();
    let ink_request = |app: &mut PhotocraftApp| {
        let id = open(app);
        let fields = app.framework.dialogs.get_by_id::<HostedParamDialog>(id).unwrap().fields().clone();
        cancel(app, id);
        crate::color_picker_ui::request_inks(&fields, "color", Srgba::rgb(0.0, 0.0, 0.0))
    };
    assert_eq!(ink_request(&mut app), Some(inks), "the dialog fill's inks are remembered");
    // The latest fill of the same RGB gave no inks: the dialog sends none.
    app.run("edit.fill", json!({"contents": "color", "color": "#000000"})).unwrap();
    assert_eq!(ink_request(&mut app), None);
}

#[test]
fn a_grayscale_color_fill_remembers_the_picked_color_not_its_grey() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 40, "height": 20, "mode": "grayscale", "background": "white"})).unwrap();
    let red = [200.0 / 255.0, 30.0 / 255.0, 30.0 / 255.0];
    app.run("layer.new.layer", json!({"name": "Paint"})).unwrap();
    app.run("edit.fill", json!({"contents": "color", "color": "#c81e1e"})).unwrap();
    let color = shown(&mut app).1;
    assert!(close(color, red), "layer pixels: {color:?}");
    app.run("select.editInQuickMaskMode", json!({"on": true})).unwrap();
    app.run("edit.fill", json!({"contents": "color", "color": "#1ec81e", "target": "quickMask"})).unwrap();
    let color = shown(&mut app).1;
    assert!(close(color, [red[1], red[0], red[2]]), "Quick Mask: {color:?}");
}
