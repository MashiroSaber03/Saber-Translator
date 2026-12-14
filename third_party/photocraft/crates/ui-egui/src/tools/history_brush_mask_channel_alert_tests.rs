use egui::Modifiers;
use photocraft_engine::retouch_cmds::{HISTORY_BRUSH_MISSING_CHANNEL, HISTORY_BRUSH_MISSING_LAYER};
use serde_json::{Value, json};

use crate::canvas::{ToolEvent, tool_event};
use crate::control::{ControlRequest, Reply, handle};
use crate::tools::brush_refusal::brush_refusal_alert_tests::{alerts, app, steps};
use crate::{PhotocraftApp, Tool};

fn assert_canvas_alert(app: &mut PhotocraftApp, expected: &str) {
    let before = steps(app);
    tool_event(app, ToolEvent::Down { x: 24.0, y: 32.0, pressure: 1.0 }, Modifiers::NONE);
    tool_event(app, ToolEvent::Up { x: 24.0, y: 32.0 }, Modifiers::NONE);
    assert_eq!(alerts(app), [expected]);
    assert!(!app.ui.status_error);
    assert_eq!(steps(app), before);

    let ctx = app.ctx().clone();
    let mut call = |method: &str, params: Value| {
        let (request, _reply) = ControlRequest::new(method, params);
        let Reply::Done(result) = handle(app, &ctx, &request) else { panic!("{method}: expected immediate reply") };
        result
    };
    let inspect = call("ui.inspect", json!({}));
    let dialog = &inspect["result"]["dialogs"][0];
    assert_eq!(dialog["fields"]["message"], expected);
    assert_eq!(call("ui.dialog.confirm", json!({"dialog": dialog["id"]}))["ok"], true);
    assert!(alerts(app).is_empty());
}

#[test]
fn history_brush_alert_names_the_missing_mask_source() {
    for (state, expected) in [(0, HISTORY_BRUSH_MISSING_LAYER), (2, HISTORY_BRUSH_MISSING_CHANNEL)] {
        let mut app = app(Tool::HistoryBrush);
        app.run("history.setSource", json!({"state": state})).unwrap();
        app.run("layer.layerMask.revealAll", json!({})).unwrap();
        app.session.active_mut().unwrap().channel_view.target = photocraft_engine::channel_cmds::ChannelTarget::LayerMask;
        assert_canvas_alert(&mut app, expected);
    }
}

#[test]
fn history_brush_alert_for_a_missing_alpha_or_quick_mask() {
    let mut alpha = app(Tool::HistoryBrush);
    alpha.run("history.setSource", json!({"state": 2})).unwrap();
    alpha.run("channel.new", json!({"fill": "white"})).unwrap();
    alpha.run("channel.target", json!({"channel": 0})).unwrap();
    assert_canvas_alert(&mut alpha, HISTORY_BRUSH_MISSING_CHANNEL);

    let mut quick_mask = app(Tool::HistoryBrush);
    quick_mask.run("history.setSource", json!({"state": 2})).unwrap();
    quick_mask.run("select.editInQuickMaskMode", json!({"on": true})).unwrap();
    assert_canvas_alert(&mut quick_mask, HISTORY_BRUSH_MISSING_CHANNEL);
}
