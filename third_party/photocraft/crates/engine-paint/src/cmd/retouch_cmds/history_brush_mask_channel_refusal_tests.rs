use serde_json::{Value, json};

use super::super::LiveRetouch;
use super::{HISTORY_BRUSH_MISSING_CHANNEL, HISTORY_BRUSH_MISSING_LAYER, Session};

const COMMAND: &str = "paint.historyBrush";

fn document() -> Session {
    let mut session = crate::session();
    session.execute("file.new", json!({"width": 64, "height": 64, "mode": "rgb", "depth": 8})).unwrap();
    session
}

fn stroke(target: Value, state: usize) -> Value {
    json!({"points": [[32, 32]], "size": 24, "hardness": 100, "state": state, "target": target})
}

fn assert_refused(session: &mut Session, target: Value, state: usize, expected: &str) {
    let before = session.active().unwrap().history.past_len();
    let params = stroke(target, state);
    let Err(live) = LiveRetouch::begin(session, COMMAND, &params) else { panic!("live stroke must be refused") };
    assert_eq!(live.to_string(), expected);
    assert_eq!(session.execute(COMMAND, params).unwrap_err().to_string(), expected);
    assert_eq!(session.active().unwrap().history.past_len(), before);
}

#[test]
fn distinguishes_a_layer_without_a_mask_from_a_missing_layer() {
    let mut session = document();
    session.execute("layer.new.layer", json!({})).unwrap();
    let before_mask = session.active().unwrap().history.past_len();
    session.execute("layer.layerMask.revealAll", json!({})).unwrap();
    assert_refused(&mut session, json!("mask"), before_mask, HISTORY_BRUSH_MISSING_CHANNEL);
    assert_refused(&mut session, json!("mask"), 0, HISTORY_BRUSH_MISSING_LAYER);
}

#[test]
fn distinguishes_missing_alpha_and_quick_mask_sources() {
    let mut session = document();
    session.execute("channel.new", json!({"fill": "white"})).unwrap();
    let first_channel = session.active().unwrap().history.past_len();
    session.execute("channel.new", json!({"fill": "white"})).unwrap();
    assert_refused(&mut session, json!({"channel": 0}), 0, HISTORY_BRUSH_MISSING_CHANNEL);
    assert_refused(&mut session, json!({"channel": 1}), first_channel, HISTORY_BRUSH_MISSING_CHANNEL);
    session.execute("select.editInQuickMaskMode", json!({"on": true})).unwrap();
    assert_refused(&mut session, json!("quickMask"), first_channel, HISTORY_BRUSH_MISSING_CHANNEL);
}

#[test]
fn existing_gray_surfaces_still_paint_from_history() {
    for (command, options, target) in [
        ("layer.layerMask.revealAll", json!({}), json!("mask")),
        ("channel.new", json!({"fill": "white"}), json!({"channel": 0})),
        ("select.editInQuickMaskMode", json!({"on": true}), json!("quickMask")),
    ] {
        let mut session = document();
        session.execute("layer.new.layer", json!({})).unwrap();
        session.execute(command, options).unwrap();
        let params = stroke(target, session.active().unwrap().history.past_len());
        let value = |session: &Session| {
            let state = session.active().unwrap();
            crate::channel_cmds::read_target_surface(&state.doc, state.active_layer, &params).unwrap().pixel(32, 32)[0]
        };
        let source = value(&session);
        let changed = if source < 0.5 { 1.0 } else { 0.0 };
        session
            .edit("Change the targeted surface", |doc, active| {
                let (surface, _) = crate::channel_cmds::target_surface(doc, *active, &params)?;
                surface.write_pixel(32, 32, &[changed]);
                Ok(())
            })
            .unwrap();
        assert_eq!(value(&session), changed);
        session.execute(COMMAND, params.clone()).unwrap();
        assert_eq!(value(&session), source, "{command}");
    }
}
