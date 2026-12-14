use photocraft_doc::LayerId;
use serde_json::json;

use super::{app, choose, enabled, four};
use crate::control::{ControlRequest, Reply};

#[test]
fn warp_is_greyed_for_a_closed_transform_box_on_a_group() {
    const WARP: &str = "edit.transform.warp";
    for two_children in [false, true] {
        let (mut app, paint) = app();
        assert!(enabled(&app, WARP), "one pixel layer can warp");
        if two_children {
            let other = LayerId(app.run("layer.new.layer", json!({"name": "Other"})).unwrap()["layer"].as_u64().unwrap());
            app.run("layer.select", json!({"layers": [paint.0, other.0]})).unwrap();
        }
        app.run("layer.groupLayers", json!({})).unwrap();
        assert!(app.ui.transform.is_none());
        for id in four().chain([WARP]) {
            assert!(!enabled(&app, id), "{id} is greyed for a selected group");
        }
        for id in ["edit.transform.scale", "edit.transform.rotate", "edit.transform.skew", "edit.transform.distort", "edit.transform.perspective"] {
            assert!(enabled(&app, id), "{id} stays available for the selected group");
        }

        let ctx = app.ctx().clone();
        let (request, _reply) = ControlRequest::new("ui.menu.list", json!({}));
        let Reply::Done(result) = crate::control::handle(&mut app, &ctx, &request) else { panic!("expected an immediate menu response") };
        let row = result["result"].as_array().unwrap().iter().find(|row| row["id"] == WARP).unwrap();
        assert_eq!(row["enabled"], false);

        app.run("layer.select", json!({"layer": paint.0})).unwrap();
        assert!(enabled(&app, WARP), "the pixel layer inside the group can still warp");
        choose(&mut app, WARP).unwrap();
        assert!(app.ui.transform.as_ref().is_some_and(|transform| transform.session.warp().is_some()));
    }
}
