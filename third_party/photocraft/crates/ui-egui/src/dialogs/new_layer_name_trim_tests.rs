use super::{COMMAND, testing};
use crate::{PhotocraftApp, Services};
use serde_json::json;

#[test]
fn new_layer_dialog_trims_only_its_name() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
    app.run("file.new", json!({"width": 16, "height": 16})).unwrap();
    let ctx = app.ctx().clone();

    for (typed, expected) in [("  sp a  ", Some("sp a")), ("", None), ("    ", None)] {
        let default = app.session.active().unwrap().doc.next_layer_name("Layer");
        crate::menus::invoke(&mut app, &ctx, COMMAND, json!({})).unwrap();
        let id = testing::top(&app);
        testing::set(&mut app, id, "name", json!(typed)).unwrap();
        crate::dialogs::confirm(&mut app, &ctx, id).unwrap();
        assert_eq!(app.session.active().unwrap().doc.layers.last().unwrap().name, expected.unwrap_or(&default));
    }

    app.run(COMMAND, json!({"name": "abc "})).unwrap();
    assert_eq!(app.session.active().unwrap().doc.layers.last().unwrap().name, "abc ");
}
