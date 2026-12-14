use serde_json::{Value, json};

use super::{Row, rows};
use crate::PhotocraftApp;
use crate::panels::QUICK_MASK;

fn app_with(mode: &str) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 200, "height": 100, "mode": mode})).unwrap();
    app
}

fn indexed_app() -> Box<PhotocraftApp> {
    let mut app = app_with("rgb");
    app.run("image.mode.indexedColor", json!({"palette": "exact", "forced": "none", "dither": "none"})).unwrap();
    app
}

fn row_names(app: &PhotocraftApp) -> Vec<String> {
    rows(app).into_iter().map(|row| row.name).collect()
}

fn inspect(app: &mut PhotocraftApp) -> Value {
    app.run("document.inspect", json!({})).unwrap()
}

#[test]
fn indexed_quick_mask_adds_one_row_and_round_trips_the_selection() {
    let mut app = indexed_app();
    assert_eq!(row_names(&app), ["Index"]);
    assert!(!app.session.is_enabled("channel.target.slot3"));
    app.run("select.rect", json!({"x": 50, "y": 25, "width": 100, "height": 50})).unwrap();
    let before = inspect(&mut app)["selectionBounds"].clone();
    assert_eq!(before, json!([50, 25, 100, 50]));

    app.run(QUICK_MASK, json!({})).unwrap();
    assert_eq!(row_names(&app), ["Index", "Quick Mask"]);
    let targeted: Vec<_> = rows(&app).into_iter().filter(|row| row.targeted).map(|row| row.key).collect();
    assert_eq!(targeted, [Row::QuickMask]);
    let document = inspect(&mut app);
    assert_eq!(document["channels"]["composite"], "Index");
    assert_eq!(document["channels"]["colors"], json!([{"name": "Index", "visible": true}]));

    app.run(QUICK_MASK, json!({})).unwrap();
    assert_eq!(row_names(&app), ["Index"]);
    assert_eq!(inspect(&mut app)["selectionBounds"], before);
}

#[test]
fn indexed_saved_alpha_and_existing_channel_references_still_work() {
    let mut app = indexed_app();
    let inspected_name = inspect(&mut app)["channels"]["composite"].clone();
    app.run("channel.target", json!({"channel": inspected_name})).unwrap();
    assert!(rows(&app)[0].targeted);

    app.run("channel.new", json!({"name": "Index"})).unwrap();
    let keys: Vec<_> = rows(&app).into_iter().map(|row| row.key).collect();
    assert_eq!(keys, [Row::Composite, Row::Alpha(0)]);
    app.run("channel.target", json!({"channel": "RGB"})).unwrap();
    assert!(rows(&app)[0].targeted);
    assert!(rows(&app)[0].visible);

    app.run("channel.setVisible", json!({"channel": "blue", "visible": false})).unwrap();
    let channel_view = inspect(&mut app)["channels"].clone();
    assert_eq!(channel_view["colors"], json!([{"name": "Index", "visible": false}]));
    assert!(!rows(&app)[0].visible);

    app.run("channel.target.slot3", json!({})).unwrap();
    assert!(rows(&app)[1].targeted);
    assert!(!app.session.is_enabled("channel.target.slot4"));
    app.run("channel.target", json!({"channel": {"color": "Index"}})).unwrap();
    assert!(rows(&app)[0].targeted);
    app.run("channel.target", json!({"channel": "Index"})).unwrap();
    assert!(rows(&app)[1].targeted, "an existing alpha name still resolves to that alpha");
}

#[test]
fn neighboring_document_modes_keep_their_channel_rows() {
    for (mode, names) in [
        ("rgb", &["RGB", "Red", "Green", "Blue"][..]),
        ("grayscale", &["Gray"][..]),
        ("cmyk", &["CMYK", "Cyan", "Magenta", "Yellow", "Black"][..]),
        ("lab", &["Lab", "Lightness", "a", "b"][..]),
    ] {
        assert_eq!(row_names(&app_with(mode)), names, "{mode}");
    }

    let mut app = app_with("rgb");
    app.run("image.mode.multichannel", json!({})).unwrap();
    assert_eq!(row_names(&app), ["Cyan", "Magenta", "Yellow"]);
}
