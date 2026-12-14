use egui::{Key, Modifiers};
use egui_kittest::Harness;
use serde_json::json;

use super::tests::{app_harness, tap};
use crate::{PhotocraftApp, Services};

type AppHarness = Harness<'static, Box<PhotocraftApp>>;

fn quick_mask(h: &AppHarness) -> bool {
    h.state().session.active().unwrap().doc.quick_mask.is_some()
}

#[test]
fn quick_mask_shortcut_waits_for_free_transform_to_finish() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
    app.run("file.new", json!({"width": 120, "height": 100})).unwrap();
    app.run("select.rect", json!({"x": 20, "y": 20, "width": 60, "height": 50})).unwrap();
    let mut h = app_harness(app);

    for (starts_in_quick_mask, finish) in [(false, Key::Enter), (true, Key::Escape)] {
        assert_eq!(quick_mask(&h), starts_in_quick_mask);
        tap(&mut h, Key::T, Modifiers::COMMAND);
        let transform = h.state().ui.transform.as_ref().expect("Free Transform opens from its shortcut").id;

        tap(&mut h, Key::Q, Modifiers::NONE);
        assert_eq!(quick_mask(&h), starts_in_quick_mask, "Q keeps Quick Mask unchanged while Free Transform is live");
        assert_eq!(h.state().ui.transform.as_ref().map(|t| t.id), Some(transform), "the same Free Transform stays live");

        tap(&mut h, finish, Modifiers::NONE);
        assert!(h.state().ui.transform.is_none(), "Enter and Escape close Free Transform");
        tap(&mut h, Key::Q, Modifiers::NONE);
        assert_eq!(quick_mask(&h), !starts_in_quick_mask, "Q toggles again when the transform is closed");
    }
}
