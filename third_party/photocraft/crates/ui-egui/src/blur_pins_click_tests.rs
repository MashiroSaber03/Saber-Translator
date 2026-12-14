//! #21263: with a Blur Gallery dialog open, a click on the canvas outside the pins adds a pin there.

use craft::ui::patterns::form_dialogs::{FieldValue, HostedParamDialog};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::canvas::testing::{clear_of_dialogs, click, shown};

/// The pins the open dialog holds.
fn pins(app: &PhotocraftApp) -> Vec<Value> {
    match app.framework.dialogs.get::<HostedParamDialog>().and_then(|d| d.fields().get("pins").cloned()) {
        Some(FieldValue::Json(Value::Array(list))) => list,
        other => panic!("the dialog holds no pins: {other:?}"),
    }
}

/// Driven through the app's own frame, so the press passes the dialog and the canvas body as a mouse press does.
#[test]
fn a_click_on_the_canvas_adds_a_pin_where_it_lands() {
    for command in [crate::blur_pins::COMMAND, crate::blur_pins::IRIS, crate::blur_pins::SPIN] {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
        crate::filter_dialog::open(&mut app, command).unwrap();
        shown(&mut app);
        let before = pins(&app);
        clear_of_dialogs(&mut app, [20.0, 20.0]);
        click(&mut app, [20.0, 20.0], egui::Modifiers::NONE);
        let after = pins(&app);
        assert_eq!(after.len(), before.len() + 1, "{command}: the click added no pin");
        let added = &after[after.len() - 1];
        let (x, y) = (added["x"].as_f64().unwrap(), added["y"].as_f64().unwrap());
        assert!(x < 0.25 && y < 0.25, "{command}: the pin lands at the click, near the top left corner, not at ({x}, {y})");
    }
}
