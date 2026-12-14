//! View menu with no document open (#19551): the items the reference application greys are greyed, they change
//! nothing when run anyway, and the rest of the menu keeps its state.

use serde_json::json;

use crate::PhotocraftApp;

/// Greyed with no document open.
const NEEDS_DOCUMENT: [&str; 7] = [
    "view.rulers",
    "view.flipHorizontal",
    "view.patternPreview",
    "view.extras",
    "view.pixelAspectRatioCorrection",
    "view.pixelAspectRatio.square",
    "view.pixelAspectRatio.custom",
];

/// Reachable with no document open, as today.
const KEPT: [&str; 4] = ["view.show.grid", "view.snap", "view.snapTo.guides", "view.lockGuides"];

fn app_without_document() -> Box<PhotocraftApp> {
    PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default())
}

fn enabled(app: &PhotocraftApp, id: &str) -> bool {
    let rows = crate::menus::menu_rows(app);
    crate::menus::row(&rows, id).unwrap_or_else(|| panic!("{id} is in the menu")).enabled
}

fn checked(app: &PhotocraftApp, id: &str) -> Option<bool> {
    let rows = crate::menus::menu_rows(app);
    crate::menus::row(&rows, id).and_then(|row| row.kind.checked())
}

#[test]
fn view_items_that_need_a_document_are_greyed_until_one_opens() {
    let mut app = app_without_document();
    for id in NEEDS_DOCUMENT {
        assert!(!enabled(&app, id), "{id} is greyed with no document");
    }
    let kept: Vec<bool> = KEPT.iter().map(|id| enabled(&app, id)).collect();
    let extras_without_document = checked(&app, "view.extras");
    app.run("file.new", json!({"width": 40, "height": 30})).unwrap();
    app.sync_views();
    for id in NEEDS_DOCUMENT {
        assert!(enabled(&app, id), "{id} is live with a document");
    }
    // Nothing else moved: the other items keep their state and Extras keeps its check mark.
    assert_eq!(KEPT.iter().map(|id| enabled(&app, id)).collect::<Vec<_>>(), kept);
    assert_eq!(checked(&app, "view.extras"), extras_without_document);
}

#[test]
fn running_them_with_no_document_changes_nothing_and_the_next_document_opens_plain() {
    let mut app = app_without_document();
    let ctx = app.ctx().clone();
    let before = (app.ui.view.flip_horizontal, app.ui.view.pattern_preview, app.ui.view.extras, app.ui.view.pixel_aspect.clone(), app.ui.extras.rulers);
    for id in NEEDS_DOCUMENT {
        let error = crate::menus::invoke(&mut app, &ctx, id, json!({})).unwrap_err();
        assert!(error.to_lowercase().contains("no document"), "{id}: {error}");
    }
    let after = (app.ui.view.flip_horizontal, app.ui.view.pattern_preview, app.ui.view.extras, app.ui.view.pixel_aspect.clone(), app.ui.extras.rulers);
    assert_eq!(after, before);
    app.run("file.new", json!({"width": 40, "height": 30})).unwrap();
    app.sync_views();
    assert!(!app.ui.view.flip_horizontal && !app.ui.view.pattern_preview);
}
