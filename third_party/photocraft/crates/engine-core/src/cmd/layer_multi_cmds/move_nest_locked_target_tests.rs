//! #18156: a board locked against auto-nesting (Lock › Prevent Auto-Nesting, or Lock All) takes no
//! layer in. A layer dragged out of its own board onto it leaves its board for the top level; one
//! that still overlaps its own board stays there. A lock on the layer or on its own board keeps it
//! in its board, and a lock on a loose layer keeps it loose.

use super::move_board_test_util::{add_rect, doc, into, lock, select, two_boards};
use super::*;

struct Doc {
    s: Session,
    b1: LayerId,
    b2: LayerId,
    a: LayerId,
    c: LayerId,
    d: LayerId,
}

/// The issue's test document: Board1 (50,50-450,450) holds A; Board2 (550,50-950,450) holds C; D
/// is a loose layer below the boards.
fn setup() -> Doc {
    let (mut s, b1, b2) = two_boards();
    let a = add_rect(&mut s, Rect::new(100, 100, 200, 200));
    into(&mut s, a, b1);
    let c = add_rect(&mut s, Rect::new(600, 100, 700, 200));
    into(&mut s, c, b2);
    let d = add_rect(&mut s, Rect::new(100, 550, 200, 630));
    Doc { s, b1, b2, a, c, d }
}

/// Drags `id` by `dx`,`dy` with the Move tool: one "Move" step with auto-nesting.
fn drag(s: &mut Session, id: LayerId, dx: i32, dy: i32) {
    select(s, id);
    s.execute("layer.translate", json!({"dx": dx, "dy": dy, "nest": true})).unwrap();
}

#[test]
fn a_layer_dragged_onto_a_locked_board_goes_to_the_top_level() {
    for kind in ["artboard", "all"] {
        let Doc { mut s, b1, b2, a, .. } = setup();
        lock(&mut s, b2, kind);
        let before = doc(&s).path_of(a);
        drag(&mut s, a, 500, 150);
        assert_eq!(doc(&s).artboard_of(a), None, "{kind} lock on Board2: A leaves Board1 for the top level");
        assert_ne!(doc(&s).artboard_of(a), Some(b1));
        assert_eq!(doc(&s).layers.last().map(|l| l.id), Some(a), "{kind} lock: A lands on top of the stack");
        assert!(doc(&s).layer(b2).unwrap().children().unwrap().iter().all(|l| l.id != a));

        s.undo();
        assert_eq!(doc(&s).path_of(a), before, "{kind} lock: one Undo puts A back in Board1");
    }
}

#[test]
fn a_layer_still_on_its_own_board_stays_there() {
    let Doc { mut s, b1, b2, .. } = setup();
    // A wide layer whose centre lands on the locked Board2 while it still overlaps Board1.
    let wide = add_rect(&mut s, Rect::new(300, 300, 700, 340));
    into(&mut s, wide, b1);
    lock(&mut s, b2, "artboard");
    drag(&mut s, wide, 100, 0);
    assert_eq!(doc(&s).artboard_of(wide), Some(b1));
}

#[test]
fn a_lock_on_the_layer_or_its_own_board_keeps_it_in_its_board() {
    for locked in ["layer", "own board"] {
        let Doc { mut s, b1, a, .. } = setup();
        lock(&mut s, if locked == "layer" { a } else { b1 }, "artboard");
        drag(&mut s, a, 500, 150);
        assert_eq!(doc(&s).artboard_of(a), Some(b1), "lock on the {locked}: A stays in Board1");
    }
}

#[test]
fn a_locked_loose_layer_stays_loose() {
    let Doc { mut s, d, .. } = setup();
    lock(&mut s, d, "artboard");
    drag(&mut s, d, 500, -400);
    assert_eq!(doc(&s).artboard_of(d), None);
}

#[test]
fn an_unlocked_board_still_takes_the_layer_in() {
    let Doc { mut s, b2, a, c, .. } = setup();
    // Locking another layer on Board2 does not lock the board.
    lock(&mut s, c, "artboard");
    drag(&mut s, a, 500, 150);
    assert_eq!(doc(&s).artboard_of(a), Some(b2));
}
