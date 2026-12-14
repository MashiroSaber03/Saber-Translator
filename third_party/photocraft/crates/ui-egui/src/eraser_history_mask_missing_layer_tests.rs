//! #17709: a missing mask layer in the History Eraser source is an OK alert, without an edit.

use egui::accesskit::Role;
use egui::{Modifiers, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_engine::retouch_cmds::{HISTORY_BRUSH_MISSING_LAYER, LiveRetouch};
use serde_json::{Value, json};
use std::sync::Arc;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::control::{ControlRequest, Reply, handle};
use crate::state::Tool;

const MESSAGE: &str = "Cannot erase to history because the source history state has no matching layer.";
const GENERIC: &str = "the target did not exist (as pixels, a mask or a channel) in that history state";
type H = Harness<'static, Box<PhotocraftApp>>;

#[derive(Clone, Copy)]
enum Source {
    MissingLayer,
    MissingMask,
    MatchingMask,
}

fn snapshot(app: &mut PhotocraftApp) -> u64 {
    app.run("history.newSnapshot", json!({"name": "Source"})).unwrap()["snapshot"].as_u64().unwrap()
}

fn window(source: Source) -> H {
    let mut h = Harness::builder().with_size(vec2(1000.0, 760.0)).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 64, "height": 64, "background": "white"})).unwrap();
        let mut origin = matches!(source, Source::MissingLayer).then(|| snapshot(&mut app));
        app.run("layer.new.layer", json!({"name": "Top"})).unwrap();
        app.run("edit.fill", json!({"contents": "color", "color": "#ff0000"})).unwrap();
        if matches!(source, Source::MissingMask) {
            origin = Some(snapshot(&mut app));
        }
        app.run("layer.layerMask.revealAll", json!({})).unwrap();
        if matches!(source, Source::MatchingMask) {
            app.run("edit.fill", json!({"contents": "black", "target": "mask"})).unwrap();
            origin = Some(snapshot(&mut app));
            app.run("edit.fill", json!({"contents": "white", "target": "mask"})).unwrap();
        }
        app.run("history.setSource", json!({"snapshot": origin.unwrap()})).unwrap();
        app.session.active_mut().unwrap().channel_view.target = photocraft_engine::channel_cmds::ChannelTarget::LayerMask;
        app.ui.tool = Tool::Eraser;
        app.ui.tool_options.erase_to_history = true;
        app.run("tools.setBrush", json!({"brush": {"size": 8, "hardness": 1.0, "opacity": 1.0, "flow": 1.0}})).unwrap();
        app.sync_views();
        app
    });
    h.run_steps(4);
    h
}

fn layer(app: &PhotocraftApp) -> &photocraft_doc::Layer {
    let state = app.session.active().unwrap();
    state.doc.layer(state.active_layer.unwrap()).unwrap()
}

fn mask(app: &PhotocraftApp) -> Vec<f32> {
    let surface = &layer(app).mask.as_ref().unwrap().surface;
    (0..64).flat_map(|y| (0..64).map(move |x| surface.sample_channel(x, y, 0))).collect()
}

fn pixels(app: &PhotocraftApp) -> Vec<[f32; 4]> {
    let surface = layer(app).surface().unwrap();
    (0..64).flat_map(|y| (0..64).map(move |x| surface.rgba(x, y))).collect()
}

fn stroke(h: &mut H) {
    tool_event(h.state_mut(), ToolEvent::Down { x: 20.0, y: 32.0, pressure: 1.0 }, Modifiers::NONE);
    tool_event(h.state_mut(), ToolEvent::Move { x: 28.0, y: 32.0, pressure: 1.0 }, Modifiers::NONE);
    tool_event(h.state_mut(), ToolEvent::Up { x: 28.0, y: 32.0 }, Modifiers::NONE);
    h.run_steps(4);
}

fn inspect(h: &mut H) -> Value {
    let ctx = h.ctx.clone();
    let (request, _) = ControlRequest::new("ui.inspect", json!({}));
    match handle(h.state_mut(), &ctx, &request) {
        Reply::Done(value) => value["result"].clone(),
        _ => panic!("inspection must reply immediately"),
    }
}

#[test]
fn a_missing_mask_layer_refuses_the_engine_and_live_preview_without_an_edit() {
    let mut h = window(Source::MissingLayer);
    let before = Arc::clone(&h.state().session.active().unwrap().doc);
    let history = h.state().session.active().unwrap().history.past_len();
    let before_mask = mask(h.state());
    let before_pixels = pixels(h.state());
    let params = json!({"points": [[20, 32]], "size": 8, "target": "mask", "eraseToHistory": true});
    let error = h.state_mut().session.execute("paint.historyBrush", params.clone()).unwrap_err();
    assert_eq!(error.to_string(), MESSAGE);
    let error = LiveRetouch::begin(&h.state().session, "paint.historyBrush", &params).err().expect("the live preview refuses too");
    assert_eq!(error.to_string(), MESSAGE);
    assert!(Arc::ptr_eq(&before, &h.state().session.active().unwrap().doc));
    assert_eq!(mask(h.state()), before_mask);
    assert_eq!(pixels(h.state()), before_pixels);
    assert_eq!(h.state().session.active().unwrap().history.past_len(), history);
}

#[test]
fn a_missing_mask_layer_opens_one_inspectable_ok_alert_without_painting() {
    let mut h = window(Source::MissingLayer);
    let before_mask = mask(h.state());
    let before_pixels = pixels(h.state());
    let history = h.state().session.active().unwrap().history.past_len();
    stroke(&mut h);
    let inspected = inspect(&mut h);
    let dialogs = inspected["dialogs"].as_array().unwrap();
    assert_eq!(dialogs.len(), 1, "one refusal alert: {inspected}");
    assert_eq!(dialogs[0]["fields"]["message"], MESSAGE);
    let alert = h.get_by_role(Role::AlertDialog);
    // The title bar's Close control is window chrome. OK is the only answer.
    let answers: Vec<_> =
        alert.query_all_by_role(Role::Button).map(|button| button.accesskit_node().label()).filter(|label| label.as_deref() != Some("Close")).collect();
    assert_eq!(answers, [Some("OK".to_owned())]);
    alert.get_by_label("OK").click();
    h.run_steps(4);
    assert!(inspect(&mut h)["dialogs"].as_array().unwrap().is_empty());
    assert_eq!(mask(h.state()), before_mask);
    assert_eq!(pixels(h.state()), before_pixels);
    assert_eq!(h.state().session.active().unwrap().history.past_len(), history);
    assert!(!h.state().ui.status_error, "the alert replaces the status-only refusal");
}

#[test]
fn a_matching_history_mask_still_restores_the_mask_in_one_history_step() {
    let mut h = window(Source::MatchingMask);
    let before_pixels = pixels(h.state());
    let history = h.state().session.active().unwrap().history.past_len();
    let before = layer(h.state()).mask.as_ref().unwrap().surface.sample_channel(20, 32, 0);
    stroke(&mut h);
    let after = layer(h.state()).mask.as_ref().unwrap().surface.sample_channel(20, 32, 0);
    assert!(after < before, "the black history mask replaces the white current mask under the stroke");
    assert_eq!(h.state().session.active().unwrap().history.past_len(), history + 1);
    assert_eq!(pixels(h.state()), before_pixels);
    assert!(inspect(&mut h)["dialogs"].as_array().unwrap().is_empty());
}

#[test]
fn the_history_eraser_and_history_brush_report_their_own_mask_source_refusals() {
    for (source, tool, alert) in [(Source::MissingMask, Tool::Eraser, None), (Source::MissingLayer, Tool::HistoryBrush, Some(HISTORY_BRUSH_MISSING_LAYER))] {
        let mut h = window(source);
        h.state_mut().ui.tool = tool;
        let before_mask = mask(h.state());
        let before_pixels = pixels(h.state());
        let history = h.state().session.active().unwrap().history.past_len();
        stroke(&mut h);
        let inspected = inspect(&mut h);
        let dialogs = inspected["dialogs"].as_array().unwrap();
        if let Some(message) = alert {
            assert_eq!(dialogs.len(), 1, "one History Brush alert: {inspected}");
            assert_eq!(dialogs[0]["fields"]["message"], message);
            assert!(!h.state().ui.status_error);
        } else {
            assert!(dialogs.is_empty(), "the History Eraser refusal remains in the status bar: {inspected}");
            assert!(h.state().ui.status_error);
            assert_eq!(h.state().ui.status, GENERIC);
        }
        assert_eq!(mask(h.state()), before_mask);
        assert_eq!(pixels(h.state()), before_pixels);
        assert_eq!(h.state().session.active().unwrap().history.past_len(), history);
    }
}
