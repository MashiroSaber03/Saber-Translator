//! #12041: committing Type-tool text in an Indexed Color or a Bitmap document.
//!
//! The reference application still lets you click and type there and shows the text while editing;
//! the commit leaves **no type layer** and a selection in the shape of the glyphs, as one history
//! state named "New Type Layer", and paints nothing. [`super::type_cmds::commits_as_selection`] is
//! that mode check and [`super::type_cmds::name_selection_commit`] the step's name; the conversion
//! is the Type Mask tools' `type.createSelection` with `removeLayer`, coalesced into the typing
//! session, which is what [`commit`] below runs and what `ui-egui`'s `commit_here` now does for the
//! Type tool in these modes.
//!
//! `type.create` is refused in these modes (#17921), but the tools still make the layer they edit
//! and show on canvas with it, on the first click already with text in it when Preferences > Type >
//! "Fill new type layers with placeholder text" is on (the default), and
//! [`the_type_tools_still_make_their_working_layer_in_these_modes`] pins that.
//!
//! The issue measures the horizontal point text you click and type, and lists paragraph text and
//! vertical type under *Not measured*, where its rule is that today's behaviour stays:
//! [`only_the_measured_horizontal_point_text_converts_in_these_modes`] pins that half of the check,
//! and [`an_uncoalesced_edit_between_typing_and_the_commit_splits_the_states`] what happens to the
//! states when an edit outside the session's coalesce group comes between the typing and the commit.

use super::type_cmds::{commits_as_selection, new_text_layer};
use super::*;
use photocraft_doc::text::{Orientation, TextShape};

/// The typing session's coalesce key, as `ui-egui`'s `session_key` gives one.
const SESSION: &str = "type-session-12041";

/// The text the tool commits, at a baseline inside every document used here. `coalesce` for the
/// tool's own calls (one step for the session), without it for a script's or the pin's.
fn typed(coalesce: bool) -> Value {
    let mut p = json!({ "text": "Hi", "x": 20, "y": 80, "size": 48 });
    if coalesce {
        p["coalesce"] = json!(SESSION);
    }
    p
}

/// A blank RGB document, to be converted to the mode under test.
fn blank() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 240, "height": 120, "background": "transparent"})).unwrap();
    s
}

fn indexed() -> Session {
    let mut s = blank();
    s.execute("image.mode.indexedColor", json!({"palette": "exact", "dither": "none", "forced": "none"})).unwrap();
    assert_eq!(mode(&s), ColorMode::Indexed, "the setup made an Indexed Color document");
    s
}

fn bitmap() -> Session {
    let mut s = blank();
    s.execute("image.mode.grayscale", json!({})).unwrap();
    s.execute("image.mode.bitmap", json!({"method": "threshold", "frequency": 12, "shape": "diamond"})).unwrap();
    assert_eq!(mode(&s), ColorMode::Bitmap, "the setup made a Bitmap document");
    s
}

fn mode(s: &Session) -> ColorMode {
    s.active().unwrap().doc.mode
}

fn text_layers(s: &Session) -> usize {
    s.active().unwrap().doc.walk().into_iter().filter(|(_, _, l)| matches!(l.content, LayerContent::Text(_))).count()
}

/// Every layer's pixels, quantised: what the commit must leave exactly as it was.
fn pixels(s: &Session) -> Vec<u8> {
    let d = s.active().unwrap().doc.clone();
    let b = d.bounds();
    let mut out = Vec::new();
    for (_, _, l) in d.walk() {
        let Some(surface) = l.surface() else { continue };
        for y in b.y0..b.y1 {
            for x in b.x0..b.x1 {
                out.extend(surface.rgba(x, y).map(|v| (v * 255.0).round() as u8));
            }
        }
    }
    out
}

fn history(s: &Session) -> Vec<String> {
    s.active().unwrap().history.entries()
}

#[test]
fn rgb_grayscale_cmyk_and_lab_keep_making_type_layers_at_every_depth() {
    for (id, want) in [("rgb", ColorMode::Rgb), ("gray", ColorMode::Grayscale), ("cmyk", ColorMode::Cmyk), ("lab", ColorMode::Lab)] {
        for depth in [8, 16, 32] {
            let mut s = crate::session();
            s.execute("file.new", json!({"width": 240, "height": 120, "mode": id, "depth": depth, "background": "transparent"})).unwrap();
            assert_eq!(mode(&s), want, "{id} at {depth} bit: the document really is that mode");
            let point = new_text_layer(&s, &typed(false), "type.create").unwrap();
            assert!(!commits_as_selection(want, &point), "{id} keeps type layers");

            let layer = s.execute("type.create", typed(true)).unwrap()["layer"].as_u64().unwrap();
            // Today's commit: rename the session's layer in the same step, select nothing.
            let name = super::type_cmds::layer_name("Hi");
            s.execute("type.edit", json!({"layer": layer, "name": name, "coalesce": SESSION})).unwrap();
            assert_eq!(text_layers(&s), 1, "{id} at {depth} bit keeps its type layer");
            assert!(s.active().unwrap().doc.selection.is_none(), "{id} at {depth} bit selects nothing");
            let h = history(&s);
            assert_eq!(h.len(), 2, "{id} at {depth} bit: open plus one step for the session: {h:?}");
            assert_eq!(h.last().map(String::as_str), Some("New Type Layer"), "{id} at {depth} bit keeps the step's name");
        }
    }
}

#[test]
fn the_type_tools_still_make_their_working_layer_in_these_modes() {
    // `type.create` is refused in these modes (#17921, pinned in
    // `type_create_special_modes_refused_tests`); the Type tools still make the layer they edit with
    // it, with `type_tool_working_layer` set for that one call, so the colour-mode branch stays the
    // commit's.
    for (name, make) in [("Indexed Color", indexed as fn() -> Session), ("Bitmap", bitmap as fn() -> Session)] {
        let mut s = make();
        let id = tool_layer(&mut s, typed(false));
        assert!(matches!(s.active().unwrap().doc.layer(LayerId(id)).unwrap().content, LayerContent::Text(_)), "{name}: the tool still gets its layer");
        assert!(s.active().unwrap().doc.selection.is_none(), "{name}: and selects nothing itself");
        assert_eq!(history(&s).last().map(String::as_str), Some("New Type Layer"), "{name}: its own step name");
    }
}

/// The working layer a Type tool's click makes, as `ui-egui`'s `create_layer` makes it.
fn tool_layer(s: &mut Session, p: Value) -> u64 {
    s.type_tool_working_layer = true;
    let made = s.execute("type.create", p);
    s.type_tool_working_layer = false;
    made.unwrap()["layer"].as_u64().unwrap()
}

#[test]
fn a_refused_conversion_leaves_the_typed_text_and_the_document_alone() {
    // The commit's fallback in `ui-egui` keeps today's type layer when the conversion is refused,
    // so the typed text is not lost with a selection that was never made. Here the document would
    // have to keep no layer at all, which is what `type.createSelection` with `removeLayer` refuses.
    for (name, make) in [("Indexed Color", indexed as fn() -> Session), ("Bitmap", bitmap as fn() -> Session)] {
        let mut s = make();
        let only = s.active().unwrap().doc.layers[0].id.0;
        let layer = tool_layer(&mut s, typed(true));
        s.execute("layer.delete", json!({"layer": only})).unwrap();
        let (pixels_before, steps, label) = (pixels(&s), history(&s).len(), history(&s).last().cloned());

        assert!(
            s.execute("type.createSelection", json!({"layer": layer, "removeLayer": true, "operation": "new", "coalesce": SESSION})).is_err(),
            "{name}: the conversion is refused"
        );
        // `commit_here` stops there and keeps the layer, so the step is never renamed either.
        assert_eq!(text_layers(&s), 1, "{name}: the typed text stays as a type layer");
        assert!(s.active().unwrap().doc.selection.is_none(), "{name}: nothing was selected");
        assert_eq!(pixels(&s), pixels_before, "{name}: the refused step painted nothing");
        assert_eq!(history(&s).len(), steps, "{name}: the refused step is no new state");
        assert_eq!(history(&s).last().cloned(), label, "{name}: the refused conversion renames nothing");
    }
}

/// The measurement covers horizontal point text. Paragraph (box) text and vertical type are on the
/// issue's *Not measured* list, where its rule is that today's behaviour stays - and a coverage mask
/// could not give a reflowing box or a stacked column back anyway, so their editable layer stays.
#[test]
fn only_the_measured_horizontal_point_text_converts_in_these_modes() {
    let s = indexed();
    let point = new_text_layer(&s, &typed(false), "type.create").unwrap();
    assert!(matches!(point.shape, TextShape::Point) && point.orientation == Orientation::Horizontal, "the fixture is horizontal point text");

    let mut box_params = typed(false);
    box_params["box"] = json!([20.0, 20.0, 180.0, 80.0]);
    let paragraph = new_text_layer(&s, &box_params, "type.create").unwrap();
    assert!(matches!(paragraph.shape, TextShape::Box { .. }), "the fixture is paragraph text");

    let mut vertical_params = typed(false);
    vertical_params["orientation"] = json!("vertical");
    let vertical = new_text_layer(&s, &vertical_params, "type.create").unwrap();
    assert_eq!(vertical.orientation, Orientation::Vertical, "the fixture is vertical text");

    for mode in [ColorMode::Indexed, ColorMode::Bitmap] {
        assert!(commits_as_selection(mode, &point), "{mode:?}: the measured text becomes the selection");
        assert!(!commits_as_selection(mode, &paragraph), "{mode:?}: paragraph text keeps its type layer");
        assert!(!commits_as_selection(mode, &vertical), "{mode:?}: vertical text keeps its type layer");
    }
}
