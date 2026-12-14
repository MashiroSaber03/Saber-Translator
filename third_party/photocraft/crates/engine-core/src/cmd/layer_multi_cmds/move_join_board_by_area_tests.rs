//! #18152: after a Move drag a layer that no longer overlaps its own artboard joins another board
//! as soon as more than a tenth of its area lies on it, even with its centre off that board; with a
//! tenth or less it goes to the top level. It joins at the top of the board's stack, in one "Move" step.

use super::move_board_test_util::{add_rect, children, doc, into, move_layers, two_boards};
use super::*;

/// Board1 at 50,50-450,450 and Board2 at 550,50-950,450, C (600,100-700,200) in Board2, and a
/// loose top-level layer at `loose`.
fn setup(loose: Rect) -> (Session, LayerId, LayerId, LayerId, LayerId) {
    let (mut s, b1, b2) = two_boards();
    let c = add_rect(&mut s, Rect::new(600, 100, 700, 200));
    into(&mut s, c, b2);
    let l = add_rect(&mut s, loose);
    assert_eq!(doc(&s).artboard_of(l), None);
    (s, b1, b2, c, l)
}

#[test]
fn a_loose_layer_joins_a_board_holding_more_than_a_tenth_of_it() {
    // A 100x100 layer from 100,550: at x 470-570 a fifth is on Board2, at x 490-590 two fifths
    // with its centre (540) still off the board.
    for dx in [370, 390] {
        let (mut s, _, b2, c, a) = setup(Rect::new(100, 550, 200, 650));
        move_layers(&mut s, &[a], dx, -450);
        assert_eq!(doc(&s).artboard_of(a), Some(b2), "dx {dx}");
        assert_eq!(children(&s, b2), vec![c, a], "on top of the board's stack");
        s.undo();
        assert_eq!(doc(&s).artboard_of(a), None, "Undo takes it back");
    }
    // At x 460-560 a tenth is on Board2: not more than a tenth, so it stays loose.
    let (mut s, _, _, _, a) = setup(Rect::new(100, 550, 200, 650));
    move_layers(&mut s, &[a], 360, -450);
    assert_eq!(doc(&s).artboard_of(a), None);
}

#[test]
fn a_wide_layer_joins_by_area_with_its_centre_far_off_the_board() {
    // 200x40 below Board1, moved up: 5 px (an eighth) on the board joins it, 4 px (a tenth) doesn't.
    let (mut s, b1, _, _, d) = setup(Rect::new(100, 550, 300, 590));
    move_layers(&mut s, &[d], 0, -105);
    assert_eq!(doc(&s).artboard_of(d), Some(b1));
    let (mut s, _, _, _, d) = setup(Rect::new(100, 550, 300, 590));
    move_layers(&mut s, &[d], 0, -104);
    assert_eq!(doc(&s).artboard_of(d), None);
}

#[test]
fn a_layer_leaving_its_board_joins_another_by_area() {
    // C leaves Board2 for x 420-520: three tenths on Board1, its centre (470) on no board.
    let (mut s, b1, b2, c, _) = setup(Rect::new(100, 550, 200, 650));
    move_layers(&mut s, &[c], -180, 0);
    assert_eq!(doc(&s).artboard_of(c), Some(b1));
    assert!(children(&s, b2).is_empty());
    // x 440-540: a tenth on Board1, so the top level.
    let (mut s, _, _, c, _) = setup(Rect::new(100, 550, 200, 650));
    move_layers(&mut s, &[c], -160, 0);
    assert_eq!(doc(&s).artboard_of(c), None);
}
