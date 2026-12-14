//! #19800: `\` (`layer.toggleMaskOverlay`) cycles normal > overlay > normal, so from the black and
//! white mask view it returns to the normal composite first and a second `\` shows the overlay.
//! Before, the first `\` jumped from the black and white view straight to the overlay.
//!
//! `view.layerMask {mode:"toggleOverlay"}` (the ⇧⌥-click on a mask thumbnail) keeps switching the
//! black and white view to the overlay: that gesture was not measured, so it is unchanged.

use serde_json::json;

use crate::Session;

/// A 300 x 200 RGB 8-bit document with a layer that has a layer mask revealing the rectangle
/// 100,50 - 200,150, that layer active. Only the view state is under test, so the mask is written
/// on the document directly (the paint commands are not installed in this crate's session).
fn session() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 300, "height": 200, "mode": "rgb", "depth": 8, "background": "white"})).unwrap();
    s.execute("layer.new.layer", json!({"name": "Green"})).unwrap();
    s.execute("layer.layerMask.revealAll", json!({})).unwrap();
    let doc = std::sync::Arc::make_mut(s.active_mut().unwrap().doc_mut());
    let layer = doc.layers.last_mut().expect("the new layer");
    let mask = layer.mask.as_mut().expect("the layer mask");
    for y in 0..200 {
        for x in 0..300 {
            let shown = (100..200).contains(&x) && (50..150).contains(&y);
            mask.surface.write_pixel(x, y, &[if shown { 1.0 } else { 0.0 }]);
        }
    }
    s
}

/// The shown mask view's mode; `None` is the normal composite.
fn mode(s: &Session) -> Option<&'static str> {
    let st = s.active().unwrap();
    let shown = crate::cmd::mask_view_cmds::current(st)?;
    Some(match shown.mode {
        crate::cmd::mask_view_cmds::MaskViewMode::Gray => "gray",
        crate::cmd::mask_view_cmds::MaskViewMode::Overlay => "overlay",
    })
}

const KEY: &str = "layer.toggleMaskOverlay";

#[test]
fn backslash_from_the_black_and_white_view_returns_to_the_normal_composite() {
    let mut s = session();
    let steps = s.active().unwrap().history.past_len();

    s.execute("view.layerMask", json!({"mode": "gray"})).unwrap();
    assert_eq!(mode(&s), Some("gray"));

    s.execute(KEY, json!({})).unwrap();
    assert_eq!(mode(&s), None, "the first `\\` leaves the black and white view for the normal composite");
    assert_eq!(s.active().unwrap().history.past_len(), steps, "a view change adds no history step");

    s.execute(KEY, json!({})).unwrap();
    assert_eq!(mode(&s), Some("overlay"), "a second `\\` shows the overlay");
    assert_eq!(s.active().unwrap().history.past_len(), steps, "a view change adds no history step");
}

#[test]
fn backslash_from_the_normal_view_and_the_overlay_keeps_todays_cycle() {
    let mut s = session();
    assert_eq!(mode(&s), None);
    s.execute(KEY, json!({})).unwrap();
    assert_eq!(mode(&s), Some("overlay"));
    s.execute(KEY, json!({})).unwrap();
    assert_eq!(mode(&s), None, "`\\` from the overlay goes back to the normal view");
    s.execute(KEY, json!({})).unwrap();
    assert_eq!(mode(&s), Some("overlay"));
}

#[test]
fn backslash_ignores_a_mode_parameter() {
    // `layer.toggleMaskOverlay` takes a `layer` only; a `mode` on it changes nothing.
    let mut s = session();
    s.execute("view.layerMask", json!({"mode": "gray"})).unwrap();
    assert_eq!(s.execute(KEY, json!({"mode": "gray"})).unwrap()["mode"], "off", "`mode` is ignored");
    assert_eq!(mode(&s), None);
}

/// From each view, `view.layerMask {mode: MODE}` twice: the first then the second result.
fn twice(mode_name: &str, start: &str) -> (Option<&'static str>, Option<&'static str>) {
    let mut s = session();
    s.execute("view.layerMask", json!({"mode": start})).unwrap();
    s.execute("view.layerMask", json!({"mode": mode_name})).unwrap();
    let first = mode(&s);
    s.execute("view.layerMask", json!({"mode": mode_name})).unwrap();
    (first, mode(&s))
}

#[test]
fn the_backslash_mode_of_the_view_command_runs_the_keys_cycle() {
    // Automation drives the same cycle with `view.layerMask {mode:"backslash"}`.
    for (start, after_first, after_second) in [("gray", None, Some("overlay")), ("overlay", None, Some("overlay")), ("off", Some("overlay"), None)] {
        assert_eq!(twice("backslash", start), (after_first, after_second), "from {start}");
    }
}

#[test]
fn the_thumbnail_clicks_toggle_keeps_switching_the_black_and_white_view_to_the_overlay() {
    // ⇧⌥-click on a mask thumbnail (`toggleOverlay`) was not measured: it keeps today's cycle,
    // which from the black and white view goes straight to the overlay.
    for (start, after_first, after_second) in [("gray", Some("overlay"), None), ("overlay", None, Some("overlay")), ("off", Some("overlay"), None)] {
        assert_eq!(twice("toggleOverlay", start), (after_first, after_second), "from {start}");
    }
}

#[test]
fn toggle_gray_is_unchanged() {
    let mut s = session();
    s.execute("view.layerMask", json!({"mode": "toggleGray"})).unwrap();
    assert_eq!(mode(&s), Some("gray"));
    s.execute("view.layerMask", json!({"mode": "toggleGray"})).unwrap();
    assert_eq!(mode(&s), None);
    // From the overlay, toggleGray shows the black and white view (it only asks about gray).
    s.execute("view.layerMask", json!({"mode": "overlay"})).unwrap();
    s.execute("view.layerMask", json!({"mode": "toggleGray"})).unwrap();
    assert_eq!(mode(&s), Some("gray"));
}
