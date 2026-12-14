//! The open-time dialog with several raws selected in its filmstrip: an edit reaches each selected raw, one undo
//! takes it back on each, and Open opens only the selected raws.

use craft::imaging::raw::RawDevelopSettings as CameraRaw;
use serde_json::{Value, json};

use super::{PhotocraftApp, filmstrip, menu};

/// Three raws in the filmstrip, the first shown.
fn three_raws() -> (Box<PhotocraftApp>, egui::Context) {
    // The other raw-open tests' fixture: it takes their turn at the process-wide decode cache.
    let (mut app, dng) = super::tests::raw_app();
    let ctx = app.ctx().clone();
    for name in ["one.dng", "two.dng", "three.dng"] {
        app.open_bytes(name, &dng).unwrap();
    }
    assert_eq!(app.raw_shelf.len(), 3);
    filmstrip::open_held(&mut app, &ctx, 0).unwrap();
    (app, ctx)
}

/// A RAW Develop control request, then frames so the workspace reports what it did and the app takes it.
fn ui(app: &mut PhotocraftApp, ctx: &egui::Context, request: Value) -> Value {
    let reply = menu(app, ctx, "filter.cameraRaw", &json!({ "ui": request })).expect("RAW Develop answers").expect("the request applies");
    for _ in 0..3 {
        crate::canvas::testing::frame(app);
    }
    reply
}

/// The settings filmstrip raw `index` keeps.
fn kept(app: &PhotocraftApp, index: usize) -> Option<CameraRaw> {
    app.raw_shelf.get(index).and_then(|held| held.kept.as_ref()).map(|(settings, _)| settings.clone())
}

#[test]
fn an_edit_with_several_selected_reaches_each_and_one_undo_takes_it_back() {
    let (mut app, ctx) = three_raws();
    ui(&mut app, &ctx, json!({"set": {"select": [1]}}));
    let before = picture(&app, 1);
    ui(&mut app, &ctx, json!({"set": {"exposure": 2.0}}));
    assert_eq!(kept(&app, 1).map(|s| s.exposure), Some(2.0), "the selected raw takes the edit");
    assert_eq!(kept(&app, 2), None, "the raw not selected is left alone");
    assert!(picture(&app, 1).is_some() && picture(&app, 1) != before, "its tile shows a new picture");

    ui(&mut app, &ctx, json!({"undo": true}));
    assert_eq!(kept(&app, 1).map(|s| s.exposure), Some(0.0), "one undo takes it back on the other raw too");
    ui(&mut app, &ctx, json!({"redo": true}));
    assert_eq!(kept(&app, 1).map(|s| s.exposure), Some(2.0));

    // Shown, the raw has the settings the edit gave it.
    ui(&mut app, &ctx, json!({"set": {"show": 1}}));
    let shown = super::settings(&app).cloned().expect("RAW Develop is open");
    assert_eq!(shown.exposure, 2.0);
}

#[test]
fn open_opens_only_the_selected_raws_with_the_edit() {
    let (mut app, ctx) = three_raws();
    let names: Vec<String> = app.raw_shelf.iter().map(|held| held.raw.name.clone()).collect();
    ui(&mut app, &ctx, json!({"set": {"select": [2]}}));
    // The edit and Open in one request: Open reads the other raw's settings before any frame reports them.
    let reply = ui(&mut app, &ctx, json!({"set": {"exposure": 1.0}, "commit": true}));
    let opened = reply.pointer("/result/opened").or_else(|| reply.get("opened")).and_then(Value::as_array).map(Vec::len);
    assert_eq!(opened, Some(2), "{reply}");
    assert!(app.raw_shelf.is_empty() && app.raw.is_none());
    let open: Vec<String> = app.session.documents().iter().map(|st| st.doc.name.clone()).collect();
    assert_eq!(open.len(), 2, "the raw not selected is closed: {open:?}");
    assert!(!open.iter().any(|name| name.contains(names[1].trim_end_matches(".dng"))), "{open:?}");
    let third = app.session.documents().iter().find(|st| st.doc.name.contains("three")).expect("the selected third raw opened");
    let first = app.session.documents().iter().find(|st| st.doc.name.contains("one")).expect("the shown raw opened");
    assert!(mean(&third.doc) > 0.0 && (mean(&third.doc) - mean(&first.doc)).abs() < 1e-3, "both open with the same Exposure");
}

/// The picture filmstrip tile `index` shows.
fn picture(app: &PhotocraftApp, index: usize) -> Option<egui::TextureId> {
    super::hosted(app)?.workspace().filmstrip().get(index)?.picture.map(|picture| picture.id)
}

/// The mean of the red channel of a document's first pixel layer.
fn mean(doc: &photocraft_doc::Document) -> f32 {
    let Some(surf) = doc.layers.iter().find_map(|l| l.surface()) else { return 0.0 };
    let area = doc.bounds();
    let mut sum = 0.0f32;
    let mut n = 0.0f32;
    for y in (area.y0..area.y1).step_by(4) {
        for x in (area.x0..area.x1).step_by(4) {
            sum += surf.rgba(x, y)[0];
            n += 1.0;
        }
    }
    sum / n.max(1.0)
}

/// An Open where every selected raw fails closes nothing: the raw not selected stays, and each tile still names the raw
/// at its place in the filmstrip, so a retry opens and keeps the same raws.
#[test]
fn an_open_where_every_selected_raw_fails_keeps_the_others_in_place() {
    let (mut app, ctx) = three_raws();
    let ids: Vec<_> = app.raw_shelf.iter().map(|held| held.raw.document).collect();
    ui(&mut app, &ctx, json!({"set": {"select": [2]}}));
    ui(&mut app, &ctx, json!({"set": {"exposure": 1.0}}));
    let bad = Some(std::sync::Arc::new(b"not a raw file".to_vec()));
    app.raw_shelf[2].raw.bytes = bad.clone();
    if let Some(raw) = app.raw.as_mut().and_then(|session| session.raw_open.as_mut()) {
        raw.bytes = bad;
    }
    let refused = menu(&mut app, &ctx, "filter.cameraRaw", &json!({"ui": {"commit": true}})).expect("RAW Develop answers");
    assert!(refused.is_err(), "both selected raws fail: {refused:?}");
    let left: Vec<_> = app.raw_shelf.iter().map(|held| held.raw.document).collect();
    assert_eq!(left, ids, "every raw stays at its place, the one not selected too");
    assert_eq!(app.session.documents().len(), 3, "nothing is closed");
    assert!(app.raw.is_some(), "the dialog stays open");
}

/// Open's reply names the opened raw's tab as it is after the raws not selected closed.
#[test]
fn open_replies_with_the_tab_the_raw_has_after_the_others_close() {
    let (mut app, ctx) = three_raws();
    ui(&mut app, &ctx, json!({"set": {"show": 2}}));
    let third = app.raw_shelf[2].raw.document;
    let reply = menu(&mut app, &ctx, "filter.cameraRaw", &json!({"ui": {"commit": true}})).expect("RAW Develop answers").expect("Open");
    let index = reply.pointer("/result/document").or_else(|| reply.get("document")).and_then(Value::as_u64).expect("a document index");
    assert_eq!(app.session.documents().len(), 1, "the two raws not selected closed");
    assert_eq!(app.session.documents().get(index as usize).map(|st| st.doc.id), Some(third), "{reply}");
}
