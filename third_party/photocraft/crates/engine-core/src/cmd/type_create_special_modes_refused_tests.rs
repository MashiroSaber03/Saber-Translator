//! #17921: New Type Layer (`type.create`) is refused in Indexed Color, Bitmap and Multichannel
//! documents, which keep no type layers in the reference application. The refusal names the colour
//! mode and changes nothing: no layer, no history state. The menu entry is greyed, and an action
//! step or an MCP call (both run the command through `execute`) is refused the same way.
//!
//! The Type tools still make the working layer they edit in these modes (their commit decides what
//! it becomes, #12041): `ui-egui`'s `create_layer` sets `Session::type_tool_working_layer` for that
//! one call. RGB, Grayscale, CMYK and Lab keep making type layers, and Duotone, which was not
//! measured, keeps today's behaviour.

use photocraft_color::{Color, ColorMode, SampleType};
use photocraft_doc::{Document, LayerContent, Size};
use serde_json::{Value, json};

use crate::actions_cmds::{Action, ActionStep, ActionsExt};
use crate::{EngineError, Session};

const CMD: &str = "type.create";

fn params() -> Value {
    json!({"x": 60, "y": 200, "text": "Hi"})
}

/// A 320x240 document converted to `mode` (`indexed`, `bitmap` or `multichannel`), with the label
/// its refusal must name.
fn special(mode: &str) -> (Session, &'static str) {
    let mut s = crate::session();
    let (want, label) = match mode {
        "indexed" => {
            s.execute("file.new", json!({"width": 320, "height": 240, "mode": "rgb", "depth": 8, "background": "white"})).unwrap();
            s.execute("image.mode.indexedColor", json!({"palette": "exact", "dither": "none", "forced": "none"})).unwrap();
            (ColorMode::Indexed, "Indexed Color")
        }
        "bitmap" => {
            s.execute("file.new", json!({"width": 320, "height": 240, "mode": "bitmap", "background": "white"})).unwrap();
            (ColorMode::Bitmap, "Bitmap")
        }
        _ => {
            s.execute("file.new", json!({"width": 320, "height": 240, "mode": "cmyk", "depth": 8, "background": "white"})).unwrap();
            s.execute("image.mode.multichannel", json!({})).unwrap();
            (ColorMode::Multichannel, "Multichannel")
        }
    };
    assert_eq!(s.active().unwrap().doc.mode, want, "the setup made a {label} document");
    (s, label)
}

fn text_layers(s: &Session) -> usize {
    s.active().unwrap().doc.walk().into_iter().filter(|(_, _, l)| matches!(l.content, LayerContent::Text(_))).count()
}

/// Run `f` and check it left the document and its History exactly as they were.
fn unchanged(s: &mut Session, what: &str, f: impl FnOnce(&mut Session)) {
    let doc = s.active().unwrap().doc.clone();
    let history = s.active().unwrap().history.entries();
    f(s);
    assert!(std::sync::Arc::ptr_eq(&doc, &s.active().unwrap().doc), "{what}: the document changed");
    assert_eq!(s.active().unwrap().history.entries(), history, "{what}: History changed");
    assert_eq!(text_layers(s), 0, "{what}: a type layer was made");
}

#[test]
fn type_create_is_refused_naming_the_mode_in_indexed_bitmap_and_multichannel() {
    for mode in ["indexed", "bitmap", "multichannel"] {
        let (mut s, label) = special(mode);
        // The menu entry (Layer › New) is greyed, with the mode as its reason.
        assert!(!s.is_enabled(CMD), "{label}: New Type Layer stays enabled");
        let why = s.disabled_reason(CMD).unwrap_or_default();
        assert!(why.contains(label), "{label}: the reason names the mode: {why:?}");

        // A script's or an agent's call (MCP and the control channel run `execute`).
        unchanged(&mut s, label, |s| {
            let err = s.execute(CMD, params()).unwrap_err();
            assert!(matches!(err, EngineError::Disabled(..)), "{label}: {err:?}");
            assert!(err.to_string().contains(label), "{label}: the error names the mode: {err}");
        });

        // Paragraph and vertical text are refused too: the document keeps no type layer at all.
        for extra in [json!({"box": [20, 20, 200, 100]}), json!({"orientation": "vertical"})] {
            let mut p = params();
            p.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            unchanged(&mut s, label, |s| assert!(s.execute(CMD, p).is_err(), "{label}: {extra} is refused"));
        }
    }
}

#[test]
fn an_action_step_making_a_type_layer_fails_in_these_modes() {
    for mode in ["indexed", "bitmap", "multichannel"] {
        let (mut s, label) = special(mode);
        s.actions_mut().list.push(Action::new("T", vec![ActionStep::new(CMD, params())])).unwrap();
        unchanged(&mut s, label, |s| {
            let played = s.execute("actions.play", json!({"action": "T"})).unwrap();
            let failed = &played["failed"];
            assert_eq!(failed["id"], CMD, "{label}: the step fails: {played}");
            assert!(failed["error"].as_str().is_some_and(|e| e.contains(label)), "{label}: naming the mode: {played}");
        });
    }
}

#[test]
fn the_type_tools_working_layer_is_still_made_in_these_modes() {
    for mode in ["indexed", "bitmap", "multichannel"] {
        let (mut s, label) = special(mode);
        s.type_tool_working_layer = true;
        let made = s.execute(CMD, params());
        s.type_tool_working_layer = false;
        let id = made.unwrap()["layer"].as_u64();
        assert!(id.is_some(), "{label}: the tool gets its working layer");
        assert_eq!(text_layers(&s), 1, "{label}: one working layer");
        // The flag is the tool's for that one call: the command is refused again after it.
        assert!(s.execute(CMD, params()).is_err(), "{label}: refused again once the tool's call is over");
    }
}

#[test]
fn rgb_grayscale_cmyk_lab_and_duotone_keep_making_type_layers() {
    let modes: &[(&str, &[u32])] = &[("rgb", &[8, 16, 32]), ("gray", &[8, 16, 32]), ("cmyk", &[8, 16, 32]), ("lab", &[8, 16])];
    for &(mode, depths) in modes {
        for &depth in depths {
            let mut s = crate::session();
            s.execute("file.new", json!({"width": 320, "height": 240, "mode": mode, "depth": depth, "background": "white"})).unwrap();
            assert!(s.is_enabled(CMD), "{mode} {depth}-bit: {:?}", s.disabled_reason(CMD));
            let states = s.active().unwrap().history.entries().len();
            s.execute(CMD, params()).unwrap();
            assert_eq!(text_layers(&s), 1, "{mode} {depth}-bit keeps making type layers");
            assert_eq!(s.active().unwrap().history.entries().len(), states + 1, "{mode} {depth}-bit: one step");
        }
    }
    // Duotone was not measured and keeps today's behaviour.
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 320, "height": 240, "mode": "gray", "depth": 8, "background": "white"})).unwrap();
    s.execute("image.mode.duotone", json!({"type": "monotone"})).unwrap();
    assert_eq!(s.active().unwrap().doc.mode, ColorMode::Duotone);
    s.execute(CMD, params()).unwrap();
    assert_eq!(text_layers(&s), 1, "Duotone keeps today's type layer");
}

/// Hostile params in these modes and with no document: an error, never a panic, and nothing changes.
#[test]
fn bad_params_and_no_document_are_errors_not_panics() {
    let hostile = [
        json!(null),
        json!([]),
        json!("text"),
        json!({"x": "a", "y": [], "text": 5}),
        json!({"x": 1e308, "y": -1e308, "text": "Hi", "size": -4}),
        json!({"box": [0, 0, -1, -1], "text": "Hi"}),
        json!({"orientation": "diagonal"}),
        json!({"unknownKey": true}),
    ];
    for mode in ["indexed", "bitmap", "multichannel"] {
        let (mut s, label) = special(mode);
        for p in &hostile {
            unchanged(&mut s, label, |s| assert!(s.execute(CMD, p.clone()).is_err(), "{label}: {p} is refused"));
        }
    }
    // A Multichannel document built with a pixel layer, as a PSD can open one.
    let mut layered = crate::session();
    layered.add_document(Document::with_background("mc", Size::new(32, 32), ColorMode::Multichannel, SampleType::U8, Color::BLACK), None);
    unchanged(&mut layered, "layered Multichannel", |s| assert!(s.execute(CMD, params()).is_err()));

    let mut empty = crate::session();
    for p in &hostile {
        assert!(empty.execute(CMD, p.clone()).is_err(), "no document: {p} is refused");
    }
    assert!(empty.execute(CMD, params()).is_err(), "no document: refused");
}
