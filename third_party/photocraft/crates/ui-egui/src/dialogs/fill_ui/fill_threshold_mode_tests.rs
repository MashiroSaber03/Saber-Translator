//! #17476: in Indexed Color and Bitmap documents the Fill dialog's Mode list names its first entry Threshold and
//! enables only the modes those documents take; Contents greys fill from surroundings and History, and 50% Gray too
//! in Bitmap. OK on a Pattern from another colour mode in Indexed Color shows an alert and changes nothing. RGB keeps
//! Normal and its lists.

use photocraft_color::BlendMode;
use serde_json::json;

use super::*;
use crate::smart_filter_dialog::tests::{confirm, newest, pass, set};

/// A white 16×12 document of `mode` with a selection, so Content-Aware is greyed only by the colour mode.
fn app(mode: &str) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    let (new_mode, depth) = match mode {
        "bitmap" => ("bitmap", 1),
        _ => ("rgb", 8),
    };
    app.run("file.new", json!({"width": 16, "height": 12, "mode": new_mode, "depth": depth, "background": "white"})).unwrap();
    if mode == "indexed" {
        app.run("image.mode.indexedColor", json!({})).unwrap();
    }
    app.run("select.rect", json!({"x": 2, "y": 2, "width": 8, "height": 6})).unwrap();
    app
}

fn row(app: &PhotocraftApp, key: &str) -> Param {
    rows(app, None, None).into_iter().find(|r| r.key == key).expect("the row")
}

/// The Mode row's entries as (key, label), and the labels of the enabled ones.
fn modes(app: &PhotocraftApp) -> (Vec<(String, String)>, Vec<String>) {
    let row = row(app, "mode");
    let ParamKind::Blend { modes, .. } = &row.kind else { panic!("Mode is a blend row") };
    let all: Vec<(String, String)> = modes.iter().map(|(e, l)| (e.key.clone(), l.as_str().to_string())).collect();
    let enabled = all.iter().filter(|(k, _)| row.option_enabled(k)).map(|(_, l)| l.clone()).collect();
    (all, enabled)
}

fn greyed_contents(app: &PhotocraftApp) -> Vec<&'static str> {
    let row = row(app, "contents");
    CONTENTS.iter().map(|(k, _)| *k).filter(|k| !row.option_enabled(k)).collect()
}

#[test]
fn indexed_and_bitmap_list_threshold_first_with_only_their_modes_enabled() {
    for (mode, want) in [("indexed", &["Threshold", "Dissolve"][..]), ("bitmap", &["Threshold", "Dissolve", "Darken", "Lighten"][..])] {
        let (all, enabled) = modes(&app(mode));
        assert_eq!(all.len(), BlendMode::LAYER_MODES.len(), "{mode}: every mode stays listed");
        assert_eq!(all[0], (BlendMode::Normal.key().to_string(), "Threshold".to_string()), "{mode}");
        assert_eq!(enabled, want, "{mode}");
    }
}

#[test]
fn indexed_and_bitmap_grey_the_contents_they_cannot_fill() {
    assert_eq!(greyed_contents(&app("indexed")), ["contentAware", "history"]);
    assert_eq!(greyed_contents(&app("bitmap")), ["contentAware", "history", "gray"]);
}

#[test]
fn rgb_keeps_normal_and_every_entry() {
    let app = app("rgb");
    let (all, enabled) = modes(&app);
    assert_eq!(all[0].1, "Normal");
    assert_eq!(enabled.len(), all.len());
    assert!(greyed_contents(&app).is_empty());
}

#[test]
fn ok_on_a_pattern_from_another_colour_mode_alerts_and_changes_nothing() {
    let mut app = app("indexed");
    let (doc, steps) = (app.session.active().unwrap().doc.clone(), app.session.active().unwrap().history.past_len());
    let id = open(&mut app);
    set(&mut app, id, "contents", json!("pattern"));
    confirm(&mut app, id);
    assert_refused(&app, &doc, steps);
}

/// With Script on, the script dialog's OK runs the fill: the same alert, nothing changed.
#[test]
fn ok_in_the_script_dialog_on_a_pattern_from_another_colour_mode_alerts_too() {
    let mut app = app("indexed");
    let (doc, steps) = (app.session.active().unwrap().doc.clone(), app.session.active().unwrap().history.past_len());
    let id = open(&mut app);
    set(&mut app, id, "contents", json!("pattern"));
    set(&mut app, id, "script", json!(true));
    set(&mut app, id, "scriptName", json!("brickFill"));
    confirm(&mut app, id);
    pass(&mut app);
    let script = newest(&app);
    confirm(&mut app, script);
    assert_refused(&app, &doc, steps);
}

/// The refusal alert is the one open alert, and the document and History are as they were.
fn assert_refused(app: &PhotocraftApp, doc: &std::sync::Arc<photocraft_doc::Document>, steps: usize) {
    let alerts: Vec<String> = crate::dialogs::alerts::alerts(app)
        .into_iter()
        .filter_map(|id| app.framework.dialogs.open_dialogs().into_iter().find(|d| d.id == id)?.fields?.get("message")?.as_str().map(str::to_string))
        .collect();
    assert_eq!(alerts, [photocraft_engine::fill_cmds::PATTERN_MODE_REFUSAL]);
    assert!(std::sync::Arc::ptr_eq(doc, &app.session.active().unwrap().doc), "document unchanged");
    assert_eq!(app.session.active().unwrap().history.past_len(), steps, "no history state");
}
