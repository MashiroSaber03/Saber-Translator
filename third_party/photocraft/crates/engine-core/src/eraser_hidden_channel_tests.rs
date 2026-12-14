//! #17707: the Eraser follows the eye of the ordinary alpha channel the command would edit.

use serde_json::json;

use super::{ERASER_ALPHA_HIDDEN, refusal};
use crate::{Result, Session};

fn scene() -> Result<Session> {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 48, "height": 32, "depth": 8}))?;
    s.execute("channel.new", json!({"name": "Hidden", "fill": "black"}))?;
    s.execute("channel.new", json!({"name": "Visible", "fill": "white"}))?;
    s.execute("channel.target", json!({"channel": "Hidden"}))?;
    s.execute("channel.setVisible", json!({"channel": "Hidden", "visible": false}))?;
    s.execute("channel.setVisible", json!({"channel": "Visible", "visible": true}))?;
    s.execute("channel.setVisible", json!({"channel": "composite", "visible": true}))?;
    Ok(s)
}

#[test]
fn erasing_strokes_refuse_their_injected_or_explicit_hidden_alpha_only() -> Result<()> {
    let mut s = scene()?;
    for command in ["paint.stroke", "paint.pencil"] {
        assert_eq!(refusal(&s, command, &json!({"erase": true})), Some(ERASER_ALPHA_HIDDEN), "{command}: use the selected alpha");
        assert_eq!(refusal(&s, command, &json!({"erase": true, "target": {"channel": 0}})), Some(ERASER_ALPHA_HIDDEN));
        assert_eq!(refusal(&s, command, &json!({"erase": true, "target": {"channel": 1}})), None, "the explicit alpha is visible");
        assert_eq!(refusal(&s, command, &json!({"erase": true, "target": "pixels"})), None, "the explicit target overrides the hidden alpha");
    }

    s.execute("channel.target", json!({"channel": "Visible"}))?;
    assert_eq!(refusal(&s, "paint.stroke", &json!({"erase": true})), None);
    assert_eq!(refusal(&s, "paint.stroke", &json!({"erase": true, "target": {"channel": 0}})), Some(ERASER_ALPHA_HIDDEN));
    s.execute("channel.setVisible", json!({"channel": "Hidden", "visible": true}))?;
    assert_eq!(refusal(&s, "paint.stroke", &json!({"erase": true, "target": {"channel": 0}})), None);
    Ok(())
}

#[test]
fn ordinary_brush_pencil_auto_erase_and_other_channel_types_keep_their_admission() -> Result<()> {
    let mut s = scene()?;
    assert_eq!(refusal(&s, "paint.stroke", &json!({})), None);
    assert_eq!(refusal(&s, "paint.stroke", &json!({"erase": true, "mode": "Clear"})), None);
    assert_eq!(refusal(&s, "paint.pencil", &json!({"autoErase": true})), None);

    s.execute("channel.options", json!({"channel": "Hidden", "indicates": "spot"}))?;
    s.execute("channel.target", json!({"channel": "Hidden"}))?;
    s.execute("channel.setVisible", json!({"channel": "Hidden", "visible": false}))?;
    assert_eq!(refusal(&s, "paint.stroke", &json!({"erase": true})), None);
    assert_eq!(refusal(&s, "paint.stroke", &json!({"erase": true, "target": "quickMask"})), None);

    s.execute("channel.target", json!({"channel": "red"}))?;
    s.execute("channel.setVisible", json!({"channel": "red", "visible": false}))?;
    assert_eq!(refusal(&s, "paint.stroke", &json!({"erase": true})), None);
    Ok(())
}
