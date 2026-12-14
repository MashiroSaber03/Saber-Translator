//! #18151: after a Move drag a layer that leaves every artboard for the top level lands above every
//! other top-level layer, not just above the board it left. An emptied group stays in its board;
//! layers leaving together keep their order. One "Move" step, undone in one.

use super::move_board_test_util::{add_rect, doc, into, move_layers, pos, top_level, two_boards};
use super::*;

struct Doc {
    s: Session,
    b1: LayerId,
    b2: LayerId,
    a: LayerId,
    b: LayerId,
    g: LayerId,
    g1: LayerId,
    c: LayerId,
    d: LayerId,
}

/// The issue's test document: Board1 (50,50-450,450) holds A, B and group G with G1; Board2
/// (550,50-950,450) holds C; D is a loose layer. Top level from the top: D, Board2, Board1.
fn setup() -> Doc {
    let (mut s, b1, b2) = two_boards();
    let a = add_rect(&mut s, Rect::new(100, 100, 200, 200));
    into(&mut s, a, b1);
    let b = add_rect(&mut s, Rect::new(250, 250, 350, 350));
    into(&mut s, b, b1);
    let g1 = add_rect(&mut s, Rect::new(300, 100, 400, 150));
    into(&mut s, g1, b1);
    let g = LayerId(s.execute("layer.groupLayers", json!({"layer": g1.0, "name": "G"})).unwrap()["layer"].as_u64().unwrap());
    let c = add_rect(&mut s, Rect::new(600, 100, 700, 200));
    into(&mut s, c, b2);
    let d = add_rect(&mut s, Rect::new(100, 550, 200, 630));
    let t = Doc { s, b1, b2, a, b, g, g1, c, d };
    assert_eq!(doc(&t.s).artboard_of(t.g), Some(b1));
    assert_eq!(doc(&t.s).path_of(g1).map(|p| p.len()), Some(3), "G1 sits in G in Board1");
    let top = top_level(&t.s);
    assert!(pos(&top, b1) < pos(&top, b2) && pos(&top, b2) < pos(&top, d), "top level from the top: D, Board2, Board1");
    t
}

#[test]
fn a_layer_leaving_its_board_lands_above_every_top_level_layer() {
    let Doc { mut s, b1, g, g1, d, .. } = setup();
    let before = doc(&s).path_of(g1);
    move_layers(&mut s, &[g1], 0, 400);
    assert_eq!(doc(&s).artboard_of(g1), None);
    assert_eq!(top_level(&s).last(), Some(&g1), "above D, the topmost layer before");
    assert!(pos(&top_level(&s), d) < pos(&top_level(&s), g1));
    // The emptied group stays where it was.
    assert_eq!(doc(&s).artboard_of(g), Some(b1));
    assert!(doc(&s).layer(g).unwrap().children().unwrap().is_empty());

    s.undo();
    assert_eq!(doc(&s).path_of(g1), before, "one Undo restores the place and the parent");
}

#[test]
fn layers_leaving_one_board_keep_their_order() {
    let Doc { mut s, a, b, d, .. } = setup();
    move_layers(&mut s, &[a, b], 0, 400);
    let top = top_level(&s);
    assert_eq!(&top[top.len() - 2..], &[a, b], "A below B, as in Board1, both on top");
    assert!(pos(&top, d) < pos(&top, a));
}

#[test]
fn layers_leaving_different_boards_keep_their_order() {
    // Not measured: today A (above Board1) ends below C (above Board2); that order stays.
    let Doc { mut s, b2, a, c, d, .. } = setup();
    move_layers(&mut s, &[a, c], 0, 400);
    let top = top_level(&s);
    assert_eq!(&top[top.len() - 2..], &[a, c], "both on top, A below C");
    assert!(pos(&top, d) < pos(&top, a) && pos(&top, b2) < pos(&top, a));
}
