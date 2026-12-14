//! #18533: View › Show › Guides masters Canvas Guides and Artboard Guides.

use serde_json::{Value, json};

use super::invoke;
use super::state::checked;
use crate::PhotocraftApp;

const GUIDES: &str = "view.show.guides";
const CANVAS: &str = "view.show.canvasGuides";
const ARTBOARD: &str = "view.show.artboardGuides";

fn flags(app: &PhotocraftApp) -> (bool, bool, Option<bool>) {
    (app.ui.view.show.canvas_guides, app.ui.view.show.artboard_guides, checked(app, GUIDES))
}

fn restored(saved: Value) -> Box<PhotocraftApp> {
    let mut session = photocraft_engine::Session::new();
    session.edit_prefs(|p| p.view_extras = saved);
    PhotocraftApp::new(session, Default::default())
}

#[test]
fn a_saved_master_off_hides_both_guide_kinds_until_the_first_click() {
    for saved in [json!({"guides": false}), json!({"guides": false, "show": {"canvasGuides": true, "artboardGuides": true}})] {
        let mut app = restored(saved);
        let ctx = app.ctx().clone();
        assert_eq!(flags(&app), (false, false, Some(false)));
        assert!(!app.ui.extras.guides && !crate::guide_select::interactive(&app));

        assert_eq!(invoke(&mut app, &ctx, GUIDES, json!({})).unwrap(), json!(true));
        assert_eq!(flags(&app), (true, false, Some(true)));
        assert!(app.ui.extras.guides && crate::guide_select::interactive(&app));
    }
}

#[test]
fn restored_guide_kinds_drive_the_master_and_keep_other_extras_and_snap_settings() {
    let app = restored(json!({"show": {"canvasGuides": false}}));
    assert_eq!(flags(&app), (false, true, Some(true)));
    assert!(app.ui.extras.guides);
    assert!(!crate::guide_select::interactive(&app), "Canvas Guides are hidden");

    let app = restored(json!({"guides": true, "show": {"artboardGuides": false}}));
    assert_eq!(flags(&app), (true, false, Some(true)));
    assert!(app.ui.extras.guides && crate::guide_select::interactive(&app));

    let app = restored(json!({
        "guides": true, "extras": false, "grid": true, "snap": false,
        "show": {"canvasGuides": false, "artboardGuides": false, "smartGuides": false},
        "snapTo": {"guides": false, "layers": false},
    }));
    assert_eq!(flags(&app), (false, false, Some(false)));
    assert!(!app.ui.extras.guides && !crate::guide_select::interactive(&app));
    assert!(!app.ui.view.extras && app.ui.extras.grid && !app.ui.view.show.smart_guides);
    assert!(!app.ui.extras.snap && !app.ui.view.snap_to.guides && !app.ui.view.snap_to.layers && app.ui.view.snap_to.grid);
}

#[test]
fn absent_or_malformed_saved_guide_settings_keep_the_defaults() {
    for saved in [Value::Null, json!([false]), json!({"guides": "false", "show": {"canvasGuides": "false", "artboardGuides": null}})] {
        let app = restored(saved);
        assert_eq!(flags(&app), (true, true, Some(true)));
        assert!(app.ui.extras.guides && crate::guide_select::interactive(&app));
    }
}

#[test]
fn guides_is_checked_when_any_guide_kind_is_on() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.ui.view.show.canvas_guides = false;
    app.ui.view.show.artboard_guides = false;
    assert_eq!(checked(&app, GUIDES), Some(false));

    app.ui.view.show.canvas_guides = true;
    assert_eq!(checked(&app, GUIDES), Some(true));

    app.ui.view.show.canvas_guides = false;
    app.ui.view.show.artboard_guides = true;
    assert_eq!(checked(&app, GUIDES), Some(true));
}

#[test]
fn clicking_guides_follows_the_measured_transitions() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    let ctx = app.ctx().clone();

    app.ui.view.show.canvas_guides = true;
    app.ui.view.show.artboard_guides = true;
    assert_eq!(invoke(&mut app, &ctx, GUIDES, json!({})).unwrap(), json!(false));
    assert_eq!(flags(&app), (false, false, Some(false)));

    assert_eq!(invoke(&mut app, &ctx, GUIDES, json!({})).unwrap(), json!(true));
    assert_eq!(flags(&app), (true, false, Some(true)));

    assert_eq!(invoke(&mut app, &ctx, GUIDES, json!({})).unwrap(), json!(true));
    assert_eq!(flags(&app), (true, true, Some(true)));

    app.ui.view.show.canvas_guides = false;
    app.ui.view.show.artboard_guides = true;
    assert_eq!(invoke(&mut app, &ctx, GUIDES, json!({})).unwrap(), json!(true));
    assert_eq!(flags(&app), (true, false, Some(true)));
}

#[test]
fn with_only_canvas_guides_guides_toggles_canvas_guides() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    let ctx = app.ctx().clone();
    // No artboard kind in play: both Show flags off, then Guides on/off moves Canvas Guides only.
    app.ui.view.show.canvas_guides = false;
    app.ui.view.show.artboard_guides = false;

    assert_eq!(invoke(&mut app, &ctx, GUIDES, json!({})).unwrap(), json!(true));
    assert_eq!(flags(&app), (true, false, Some(true)));
    assert_eq!(checked(&app, CANVAS), Some(true));

    // Through the measured cycle back to both off (Canvas unchecked).
    assert_eq!(invoke(&mut app, &ctx, GUIDES, json!({})).unwrap(), json!(true));
    assert_eq!(flags(&app), (true, true, Some(true)));
    assert_eq!(invoke(&mut app, &ctx, GUIDES, json!({})).unwrap(), json!(false));
    assert_eq!(flags(&app), (false, false, Some(false)));
    assert_eq!(checked(&app, CANVAS), Some(false));
}

#[test]
fn canvas_and_artboard_guides_stay_plain_toggles() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    let ctx = app.ctx().clone();
    app.ui.view.show.canvas_guides = true;
    app.ui.view.show.artboard_guides = true;

    assert_eq!(invoke(&mut app, &ctx, CANVAS, json!({})).unwrap(), json!(false));
    assert!(!app.ui.view.show.canvas_guides);
    assert!(app.ui.view.show.artboard_guides);
    assert_eq!(checked(&app, GUIDES), Some(true));

    assert_eq!(invoke(&mut app, &ctx, ARTBOARD, json!({})).unwrap(), json!(false));
    assert_eq!(flags(&app), (false, false, Some(false)));
}

#[test]
fn canvas_guides_turned_on_after_guides_off_take_clicks() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    let ctx = app.ctx().clone();
    app.ui.view.show.canvas_guides = true;
    app.ui.view.show.artboard_guides = true;
    invoke(&mut app, &ctx, GUIDES, json!({})).unwrap();
    assert!(!crate::guide_select::interactive(&app));

    invoke(&mut app, &ctx, CANVAS, json!({})).unwrap();
    assert!(app.ui.view.show.canvas_guides);
    assert!(crate::guide_select::interactive(&app), "shown canvas guides must take clicks and snap");
}
