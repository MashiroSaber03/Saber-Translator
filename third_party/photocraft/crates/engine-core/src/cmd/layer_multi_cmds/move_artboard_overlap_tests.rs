//! #18140: after a Move drag a layer that still overlaps its own artboard stays in it, even with
//! its centre off the board; a layer that no longer overlaps it joins the board under its centre,
//! else the top level. Each moved layer is decided on its own, in one "Move" step.

use super::move_board_test_util::{add_rect, bounds, doc, into, move_layers, two_boards};
use super::*;

/// Board1 at 50,50-450,450 and Board2 at 550,50-950,450; A (100,100-200,200) and B
/// (260,200-360,300) in Board1.
fn setup() -> (Session, LayerId, LayerId, LayerId, LayerId) {
    let (mut s, b1, b2) = two_boards();
    let a = add_rect(&mut s, Rect::new(100, 100, 200, 200));
    let b = add_rect(&mut s, Rect::new(260, 200, 360, 300));
    for id in [a, b] {
        into(&mut s, id, b1);
        assert_eq!(doc(&s).artboard_of(id), Some(b1));
    }
    assert_eq!(bounds(&s, a), Rect::new(100, 100, 200, 200), "joining from the top level doesn't shift");
    (s, b1, b2, a, b)
}

#[test]
fn a_layer_still_overlapping_its_board_stays_in_it() {
    // 10 px over Board1's right edge, its centre (490) on no board.
    let (mut s, b1, _, a, _) = setup();
    move_layers(&mut s, &[a], 340, 0);
    assert_eq!(bounds(&s, a), Rect::new(440, 100, 540, 200));
    assert_eq!(doc(&s).artboard_of(a), Some(b1));
}

#[test]
fn layers_moved_together_are_decided_each_on_its_own() {
    // +300,0: A (400-500) still overlaps Board1, B (560-660) is centred on Board2.
    let (mut s, b1, b2, a, b) = setup();
    move_layers(&mut s, &[a, b], 300, 0);
    assert_eq!((doc(&s).artboard_of(a), doc(&s).artboard_of(b)), (Some(b1), Some(b2)));
    s.undo();
    assert_eq!((doc(&s).artboard_of(a), doc(&s).artboard_of(b)), (Some(b1), Some(b1)), "Undo takes both back");

    // 0,+300: A (y 400-500) still overlaps Board1, B (y 500-600) is off every board.
    let (mut s, b1, _, a, b) = setup();
    move_layers(&mut s, &[a, b], 0, 300);
    assert_eq!((doc(&s).artboard_of(a), doc(&s).artboard_of(b)), (Some(b1), None));
    assert!(doc(&s).layers.iter().any(|l| l.id == b), "B goes to the top level");
}

#[test]
fn a_layer_off_its_board_joins_the_board_under_its_centre_or_the_top_level() {
    // x 460-560: off Board1, centre 510 between the boards.
    let (mut s, _, _, a, _) = setup();
    move_layers(&mut s, &[a], 360, 0);
    assert_eq!(doc(&s).artboard_of(a), None);
    // x 500-600 and 540-640: centred on Board2.
    for dx in [400, 440] {
        let (mut s, _, b2, a, _) = setup();
        move_layers(&mut s, &[a], dx, 0);
        assert_eq!(doc(&s).artboard_of(a), Some(b2), "dx {dx}");
    }
}
