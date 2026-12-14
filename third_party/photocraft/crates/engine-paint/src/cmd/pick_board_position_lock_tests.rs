//! #18157: with Lock position on an artboard, Auto-Select still picks the unlocked layers on it
//! (a press and a marquee); Lock all on the board still keeps them from being picked.

use super::*;

fn id(v: &Value) -> LayerId {
    LayerId(v["layer"].as_u64().unwrap())
}

/// Board1 (50,50-450,450) holding A (red 100,100-200,200), and the board's lock under `lock`.
fn locked_board(lock: &str) -> (Session, LayerId) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 1000, "height": 700})).unwrap();
    let board = id(&s.execute("layer.new.artboard", json!({"rect": [50, 50, 400, 400], "name": "Board1"})).unwrap());
    s.execute("layer.select", json!({"layer": board.0})).unwrap();
    let a = id(&s.execute("layer.new.layer", json!({"name": "A"})).unwrap());
    s.execute("select.rect", json!({"x": 100, "y": 100, "width": 100, "height": 100})).unwrap();
    s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
    s.execute("select.deselect", json!({})).unwrap();
    s.execute("layer.moveTo", json!({"layer": a.0, "target": board.0, "position": "into"})).unwrap();
    assert_eq!(s.active().unwrap().doc.artboard_of(a), Some(board));
    s.execute("layer.select", json!({"layer": board.0})).unwrap();
    s.execute("layer.lockLayers", json!({ lock: true })).unwrap();
    (s, a)
}

fn press(s: &mut Session) -> Value {
    s.execute("layer.pickAt", json!({"x": 150, "y": 150, "select": false, "moveAutoSelect": true})).unwrap()["layer"].clone()
}

fn marquee(s: &mut Session) -> Vec<LayerId> {
    let hits = s.execute("layer.selectInRect", json!({"x": 90, "y": 90, "width": 120, "height": 120, "moveAutoSelect": true})).unwrap();
    hits["layers"].as_array().unwrap().iter().filter_map(Value::as_u64).map(LayerId).collect()
}

#[test]
fn auto_select_picks_a_layer_on_a_position_locked_board() {
    let (mut s, a) = locked_board("position");
    assert_eq!(press(&mut s), json!(a.0));
    assert_eq!(marquee(&mut s), vec![a]);
}

#[test]
fn lock_all_on_the_board_still_keeps_its_layers_from_auto_select() {
    let (mut s, a) = locked_board("all");
    assert_eq!(press(&mut s), Value::Null);
    assert!(!marquee(&mut s).contains(&a));
}
