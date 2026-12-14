//! #18150: with Auto-Select a press on a spot of an artboard where no layer has pixels picks
//! nothing (the Move tool then deselects every layer and moves nothing); a press on a layer's
//! pixels on a board still picks that layer, or with the Group target its top group below the
//! board. With Auto-Select off a selected board still moves.

use super::*;

fn doc(s: &Session) -> &Document {
    &s.active().unwrap().doc
}

fn id(v: &Value) -> LayerId {
    LayerId(v["layer"].as_u64().unwrap())
}

fn board(s: &mut Session, rect: [i32; 4], name: &str) -> LayerId {
    id(&s.execute("layer.new.artboard", json!({"rect": rect, "name": name})).unwrap())
}

fn square(s: &mut Session, name: &str, r: [i32; 4], into: LayerId) -> LayerId {
    // Made with its container selected, so it starts on that board: a layer moved from another
    // board keeps its place relative to the board.
    s.execute("layer.select", json!({"layer": into.0})).unwrap();
    let l = id(&s.execute("layer.new.layer", json!({"name": name})).unwrap());
    s.execute("select.rect", json!({"x": r[0], "y": r[1], "width": r[2] - r[0], "height": r[3] - r[1]})).unwrap();
    s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
    s.execute("select.deselect", json!({})).unwrap();
    s.execute("layer.moveTo", json!({"layer": l.0, "target": into.0, "position": "into"})).unwrap();
    l
}

struct Fixture {
    s: Session,
    board1: LayerId,
    a: LayerId,
    g: LayerId,
    g1: LayerId,
}

/// The issue's document: Board1 (50,50-450,450) holds A (100,100-200,200), B (250,250-350,350)
/// and group G with G1 (300,100-400,150); Board2 (550,50-950,450) holds C (600,100-700,200).
fn boards() -> Fixture {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 1000, "height": 700})).unwrap();
    let board1 = board(&mut s, [50, 50, 400, 400], "Board1");
    let board2 = board(&mut s, [550, 50, 400, 400], "Board2");
    let a = square(&mut s, "A", [100, 100, 200, 200], board1);
    square(&mut s, "B", [250, 250, 350, 350], board1);
    let g = id(&s.execute("layer.new.group", json!({"name": "G"})).unwrap());
    s.execute("layer.moveTo", json!({"layer": g.0, "target": board1.0, "position": "into"})).unwrap();
    let g1 = square(&mut s, "G1", [300, 100, 400, 150], g);
    square(&mut s, "C", [600, 100, 700, 200], board2);
    for (l, r) in [(a, Rect::new(100, 100, 200, 200)), (g1, Rect::new(300, 100, 400, 150))] {
        assert_eq!(doc(&s).layer(l).unwrap().surface().unwrap().content_bounds(), r);
        assert_eq!(doc(&s).artboard_of(l), Some(board1));
    }
    Fixture { s, board1, a, g, g1 }
}

fn press(s: &mut Session, x: i32, y: i32, target: &str) -> Value {
    s.execute("layer.pickAt", json!({"x": x, "y": y, "target": target, "moveAutoSelect": true})).unwrap()["layer"].clone()
}

#[test]
fn an_empty_board_spot_picks_nothing_and_adds_no_history() {
    for target in ["layer", "group"] {
        let Fixture { mut s, board1, a, .. } = boards();
        s.execute("layer.select", json!({"layer": a.0})).unwrap();
        let steps = s.active().unwrap().history.past_len();
        let rect = doc(&s).layer(board1).unwrap().artboard().unwrap().rect;
        // The Move tool probes first and deselects the layers when the probe picks nothing.
        let probe = s.execute("layer.pickAt", json!({"x": 400, "y": 400, "target": target, "select": false, "moveAutoSelect": true})).unwrap();
        assert!(probe["layer"].is_null(), "{target}: the board is not picked");
        assert!(press(&mut s, 400, 400, target).is_null(), "{target}");
        assert!(s.active().unwrap().is_layer_selected(a), "{target}: a pick of nothing leaves the selection to the Move tool");
        s.execute("select.deselectLayers", json!({})).unwrap();
        let st = s.active().unwrap();
        assert!(st.selected_layers().is_empty() && st.active_layer.is_none(), "{target}: no layer is left selected");
        assert_eq!(st.history.past_len(), steps, "{target}: no history state");
        assert_eq!(st.doc.layer(board1).unwrap().artboard().unwrap().rect, rect, "{target}: the board stays put");
        // Hover and the distance readout use the same pick.
        assert_eq!(move_auto_select_target(&st.doc, 400, 400, target == "group"), None, "{target}");
    }
}

#[test]
fn a_press_on_layer_pixels_on_a_board_still_picks_the_layer_or_its_group() {
    let Fixture { mut s, board1, a, g, g1 } = boards();
    assert_eq!(press(&mut s, 150, 150, "layer"), a.0);
    assert_eq!(press(&mut s, 150, 150, "group"), a.0, "a layer straight on the board is its own top group");
    assert_eq!(press(&mut s, 350, 120, "layer"), g1.0, "a layer in a group on the board");
    assert_eq!(press(&mut s, 350, 120, "group"), g.0, "the top group below the board, not the board");
    assert_ne!(s.active().unwrap().active_layer, Some(board1));
}

#[test]
fn a_selected_board_still_moves_without_auto_select() {
    let Fixture { mut s, board1, a, .. } = boards();
    s.execute("layer.select", json!({"layer": board1.0})).unwrap();
    let before = doc(&s).layer(board1).unwrap().artboard().unwrap().rect;
    let a_before = doc(&s).layer(a).unwrap().surface().unwrap().content_bounds();
    s.execute("layer.translate", json!({"dx": 20, "dy": 10})).unwrap();
    let after = doc(&s).layer(board1).unwrap().artboard().unwrap().rect;
    assert_eq!((after.x0 - before.x0, after.y0 - before.y0), (20, 10), "the board moves");
    let a_after = doc(&s).layer(a).unwrap().surface().unwrap().content_bounds();
    assert_eq!((a_after.x0 - a_before.x0, a_after.y0 - a_before.y0), (20, 10), "its layers move with it");
}
