//! The Artboard tool's Auto-nest Layers does not change what a Move drag does (#18155): with it on
//! or off, a layer dragged onto another board joins it and one dragged off every board leaves for
//! the top level.

use photocraft_doc::LayerId;
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::Tool;

fn id(v: serde_json::Value) -> LayerId {
    LayerId(v["layer"].as_u64().unwrap())
}

/// A filled layer at the top of the stack, `rect` as `[x, y, width, height]`.
fn square(app: &mut PhotocraftApp, rect: [u32; 4], color: &str) -> LayerId {
    let s = &mut app.session;
    s.execute("layer.new.layer", json!({})).unwrap();
    s.execute("select.rect", json!({"x": rect[0], "y": rect[1], "width": rect[2], "height": rect[3]})).unwrap();
    s.execute("edit.fill", json!({"color": color})).unwrap();
    s.execute("select.deselect", json!({})).unwrap();
    s.active().unwrap().active_layer.unwrap()
}

/// The issue's document: Board1 (50,50 400x400) holds A, B and group G with G1; Board2 (550,50
/// 400x400) is to its right. Returns A, G1 and Board2.
fn boards() -> (Box<PhotocraftApp>, LayerId, LayerId, LayerId) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.session.execute("file.new", json!({"width": 1000, "height": 700, "background": "transparent"})).unwrap();
    app.sync_views();
    app.ui.extras.snap = false;
    app.ui.view.show.smart_guides = false;
    let a = square(&mut app, [100, 100, 100, 100], "#ff0000");
    let b = square(&mut app, [250, 250, 100, 100], "#0000ff");
    let g1 = square(&mut app, [300, 100, 100, 50], "#808080");
    let g = id(app.session.execute("layer.groupLayers", json!({})).unwrap());
    app.session.execute("layer.select", json!({"layer": a.0, "mode": "replace"})).unwrap();
    for l in [b, g] {
        app.session.execute("layer.select", json!({"layer": l.0, "mode": "add"})).unwrap();
    }
    let board1 = id(app.session.execute("layer.new.artboardFromLayers", json!({"name": "Board1"})).unwrap());
    app.session.execute("layer.artboard.set", json!({"rect": [50, 50, 400, 400], "moveContents": false})).unwrap();
    let board2 = id(app.session.execute("layer.new.artboard", json!({"rect": [550, 50, 400, 400], "name": "Board2"})).unwrap());
    let doc = &app.session.active().unwrap().doc;
    assert!([a, g1].iter().all(|l| doc.artboard_of(*l) == Some(board1)), "A and G1 start in Board1");
    app.ui.tool = Tool::Move;
    (app, a, g1, board2)
}

fn drag(app: &mut PhotocraftApp, layer: LayerId, dx: f64, dy: f64) {
    app.session.execute("layer.select", json!({"layer": layer.0, "mode": "replace"})).unwrap();
    crate::canvas::move_ui::finish(app, dx, dy);
}

#[test]
fn a_layer_dragged_onto_another_board_joins_it_with_auto_nest_on_or_off() {
    for auto_nest in [true, false] {
        let (mut app, a, _, board2) = boards();
        app.ui.artboard_tool.auto_nest = auto_nest;
        drag(&mut app, a, 500.0, 150.0);
        assert_eq!(app.session.active().unwrap().doc.artboard_of(a), Some(board2), "auto_nest {auto_nest}");
    }
}

#[test]
fn a_layer_dragged_off_every_board_leaves_for_the_top_level_with_auto_nest_on_or_off() {
    for auto_nest in [true, false] {
        let (mut app, _, g1, _) = boards();
        app.ui.artboard_tool.auto_nest = auto_nest;
        drag(&mut app, g1, 0.0, 500.0);
        let doc = &app.session.active().unwrap().doc;
        assert_eq!(doc.artboard_of(g1), None, "auto_nest {auto_nest}");
        assert!(doc.layers.iter().any(|l| l.id == g1), "auto_nest {auto_nest}: G1 is a top-level layer");
    }
}
