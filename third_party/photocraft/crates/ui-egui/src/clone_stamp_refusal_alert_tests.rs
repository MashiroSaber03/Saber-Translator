//! #12608: a Clone Stamp press that can't paint opens the reference application's alert with OK and paints nothing: a
//! hidden target layer, a layer with Lock All, and a group active with Sample: Current Layer. A group with Sample:
//! Current & Below or All Layers keeps today's alert, and the Brush keeps its own group text.

use egui::Modifiers;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::control::{ControlRequest, Reply, handle};
use crate::state::Tool;
use crate::tools::brush_refusal::brush_refusal_alert_tests::{active, alerts, app, refused, steps, stroke};

const HIDDEN: &str = "Could not use the clone stamp tool because the target layer is hidden.";
const LOCKED: &str = "Could not use the clone stamp tool because the layer is locked.";
const GROUP: &str = "Could not use the clone stamp tool because the source is a group.";
/// Today's group alert (`refuse_group`), kept where the reference was not measured.
const TODAY_GROUP: &str = "Could not use the Clone Stamp Tool because the target layer is a group.";

/// An Alt-click: the clone source.
fn set_source(app: &mut PhotocraftApp, x: f64, y: f64) {
    tool_event(app, ToolEvent::Down { x, y, pressure: 1.0 }, Modifiers::ALT);
    tool_event(app, ToolEvent::Up { x, y }, Modifiers::ALT);
}

/// The Clone Stamp on the painted layer, with a source set.
fn clone_stamp() -> Box<PhotocraftApp> {
    let mut app = app(Tool::CloneStamp);
    set_source(&mut app, 50.0, 32.0);
    app
}

#[test]
fn a_hidden_target_layer() {
    let mut app = clone_stamp();
    let id = active(&app);
    app.run("layer.setProps", json!({"layer": id, "visible": false})).unwrap();
    refused(&mut app, HIDDEN);
    assert!(app.ui.status.is_empty() || !app.ui.status_error, "no status-bar error as well: {:?}", app.ui.status);
}

#[test]
fn lock_all() {
    let mut app = clone_stamp();
    app.run("layer.lockLayers", json!({"all": true})).unwrap();
    refused(&mut app, LOCKED);
}

#[test]
fn a_group_with_sample_current_layer() {
    let mut app = clone_stamp();
    assert_eq!(app.ui.tool_options.clone_sample, "current", "the default Sample");
    app.run("layer.new.group", json!({})).unwrap();
    refused(&mut app, GROUP);
}

#[test]
fn a_group_with_the_other_sample_settings_keeps_todays_alert() {
    for sample in ["currentAndBelow", "all"] {
        let mut app = clone_stamp();
        app.ui.tool_options.clone_sample = sample.into();
        app.run("layer.new.group", json!({})).unwrap();
        let before = steps(&app);
        stroke(&mut app);
        assert_eq!(alerts(&app), [TODAY_GROUP], "{sample}");
        assert_eq!(steps(&app), before, "{sample}: no History step");
    }
}

#[test]
fn the_brush_keeps_its_own_group_text() {
    let mut app = app(Tool::Brush);
    app.run("layer.new.group", json!({})).unwrap();
    refused(&mut app, "Could not use the brush tool because the pixels in a group cannot be edited without merging the group.");
}

#[test]
fn the_alerts_are_listed_in_ui_inspect_and_dismissed_by_ui_dialog_confirm() {
    let cases: [(&str, &str); 3] = [("hidden", HIDDEN), ("lock all", LOCKED), ("group", GROUP)];
    for (case, want) in cases {
        let mut app = clone_stamp();
        match case {
            "hidden" => {
                let id = active(&app);
                app.run("layer.setProps", json!({"layer": id, "visible": false})).unwrap();
            }
            "lock all" => {
                app.run("layer.lockLayers", json!({"all": true})).unwrap();
            }
            _ => {
                app.run("layer.new.group", json!({})).unwrap();
            }
        }
        stroke(&mut app);
        let ctx = app.ctx().clone();
        let mut call = |method: &str, params: serde_json::Value| {
            let (req, _rx) = ControlRequest::new(method, params);
            match handle(&mut app, &ctx, &req) {
                Reply::Done(v) => v,
                _ => panic!("{method}: expected an immediate reply"),
            }
        };
        let inspect = call("ui.inspect", json!({}));
        let dialog = &inspect["result"]["dialogs"][0];
        assert_eq!(dialog["fields"]["message"], want, "{case}: {inspect}");
        assert_eq!(call("ui.dialog.confirm", json!({"dialog": dialog["id"]}))["ok"], true, "{case}");
        assert!(alerts(&app).is_empty(), "{case}: ui.dialog.confirm closed it");
    }
}

#[test]
fn an_alt_click_on_a_hidden_or_locked_layer_only_sets_the_source() {
    for lock in [false, true] {
        let mut app = app(Tool::CloneStamp);
        let id = active(&app);
        if lock {
            app.run("layer.lockLayers", json!({"all": true})).unwrap();
        } else {
            app.run("layer.setProps", json!({"layer": id, "visible": false})).unwrap();
        }
        let before = steps(&app);
        set_source(&mut app, 50.0, 32.0);
        assert!(alerts(&app).is_empty(), "lock {lock}: {:?}", alerts(&app));
        assert_eq!(steps(&app), before, "lock {lock}: no history step");
    }
}

#[test]
fn a_shown_unlocked_layer_still_clones() {
    let mut app = clone_stamp();
    let before = steps(&app);
    stroke(&mut app);
    assert!(alerts(&app).is_empty(), "{:?}", alerts(&app));
    assert_eq!(steps(&app), before + 1, "one History step");
}
