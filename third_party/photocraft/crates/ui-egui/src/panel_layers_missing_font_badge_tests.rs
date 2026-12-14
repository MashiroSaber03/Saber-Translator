//! #18326: a type layer whose font is not installed carries a warning on its Layers panel row; other layers carry
//! none. Replacing the font clears it and undo brings it back.

use craft::layers::ui::tree::LayerTree;
use photocraft_doc::LayerId;
use serde_json::json;

use crate::PhotocraftApp;
use crate::panels::layers_tree::PhotoLayers;

const MISSING: &str = "NoSuchFamily18326";

fn type_layer(app: &mut PhotocraftApp, font: Option<&str>) -> LayerId {
    let mut p = json!({"text": "Hi", "x": 2, "y": 12, "size": 10});
    if let Some(font) = font {
        p["font"] = json!(font);
    }
    app.run("type.create", p).unwrap();
    app.session.active().unwrap().active_layer().unwrap()
}

/// The warning the Layers panel shows on `id`'s row now.
fn warning(app: &PhotocraftApp, id: LayerId) -> Option<String> {
    PhotoLayers::new(app, app.session.active().unwrap(), &Default::default(), false, None).info(&id).warning
}

#[test]
fn only_a_type_layer_with_a_missing_font_warns_until_the_font_is_replaced() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 40, "height": 20})).unwrap();
    let pixels = app.session.active().unwrap().active_layer().unwrap();
    let installed = type_layer(&mut app, None);
    let missing = type_layer(&mut app, Some(MISSING));

    assert!(warning(&app, missing).is_some(), "the type layer with a missing font warns");
    assert_eq!(warning(&app, installed), None, "a type layer with an installed font does not");
    assert_eq!(warning(&app, pixels), None, "a pixel layer does not");

    app.run("type.replaceAllMissingFonts", json!({})).unwrap();
    assert_eq!(warning(&app, missing), None, "the warning goes once the font is replaced");

    app.run("edit.undo", json!({})).unwrap();
    assert!(warning(&app, missing).is_some(), "undo brings the missing font and its warning back");
}
