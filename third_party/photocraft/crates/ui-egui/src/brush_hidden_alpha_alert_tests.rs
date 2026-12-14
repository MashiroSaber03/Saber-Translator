//! The canvas Brush refusal follows the targeted alpha channel's eye.

use photocraft_engine::channel_cmds::ChannelTarget;
use serde_json::json;

use super::Tool;
use super::brush_refusal_alert_tests::{alerts, app, refused, steps, stroke};

#[test]
fn brush_press_on_a_hidden_alpha_alerts_without_painting_or_adding_history() {
    let mut app = app(Tool::Brush);
    app.run("channel.new", json!({"name": "Alpha 1", "fill": "white"})).unwrap();
    app.run("channel.target", json!({"channel": "Alpha 1"})).unwrap();
    app.run("tools.setColors", json!({"foreground": "#000000"})).unwrap();
    app.run("channel.setVisible", json!({"channel": "Alpha 1", "visible": false})).unwrap();
    app.run("channel.setVisible", json!({"channel": "composite", "visible": true})).unwrap();
    app.sync_views();

    let st = app.session.active().unwrap();
    assert_eq!(st.channel_view.target, ChannelTarget::Alpha(0));
    assert!(!st.channel_view.alpha_shown(0));
    assert_eq!(st.channel_view.visible_colors(3), 3);
    let before = st.doc.channels[0].surface.read_region(st.doc.bounds());

    refused(&mut app, "Could not use the brush tool because the target channel is hidden.");
    let doc = &app.session.active().unwrap().doc;
    assert_eq!(doc.channels[0].surface.read_region(doc.bounds()), before, "the hidden channel stays unchanged");

    app.run("channel.setVisible", json!({"channel": "Alpha 1", "visible": true})).unwrap();
    app.sync_views();
    let history = steps(&app);
    stroke(&mut app);
    assert!(alerts(&app).is_empty());
    let st = app.session.active().unwrap();
    assert_eq!(st.channel_view.target, ChannelTarget::Alpha(0));
    assert_eq!(steps(&app), history + 1, "the visible target gets one Brush History step");
    assert_ne!(st.doc.channels[0].surface.read_region(st.doc.bounds()), before, "the visible channel is painted");
}
