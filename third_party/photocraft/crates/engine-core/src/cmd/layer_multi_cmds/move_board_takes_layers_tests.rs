//! #18154: a board moved with the Move tool (a drag or an Alt-drag copy) takes in each loose layer
//! that now has more than a tenth of its area on it, on top of its stack, in the same "Move" step.
//! A lock against auto-nesting on the board or on the layer keeps the layer loose, and layers of
//! other boards are never taken.
//!
//! Also `layer.duplicate` with `withLinks`, the ⌥-drag copy these moves start from (#18137): a
//! `name` names a lone copy, and a copy into a new document refuses the option.

use super::move_board_test_util::{add_named_rect, children, doc, into, select, select_all, two_boards};
use super::*;

struct Doc {
    s: Session,
    b1: LayerId,
    b2: LayerId,
    c: LayerId,
    d: LayerId,
}

/// The issue's test document: Board1 (50,50-450,450) holds A, B and group G with G1; Board2
/// (550,50-950,450) holds C; D (100,550-200,630) is a loose top-level layer.
fn setup() -> Doc {
    let (mut s, b1, b2) = two_boards();
    let a = add_named_rect(&mut s, Rect::new(100, 100, 200, 200), "A");
    into(&mut s, a, b1);
    let b = add_named_rect(&mut s, Rect::new(250, 250, 350, 350), "B");
    into(&mut s, b, b1);
    let g = s
        .edit("group", |doc, _| {
            let fmt = doc.pixel_format();
            let mut g1 = Layer::raster("G1".to_string(), fmt);
            g1.surface_mut().unwrap().fill_rect(Rect::new(300, 100, 400, 150), &photocraft_raster::from_rgba(&fmt, [0.5, 0.5, 0.5, 1.0]));
            Ok(doc.insert_above(None, Layer::group("G", vec![g1])))
        })
        .unwrap();
    into(&mut s, g, b1);
    let c = add_named_rect(&mut s, Rect::new(600, 100, 700, 200), "C");
    into(&mut s, c, b2);
    let d = add_named_rect(&mut s, Rect::new(100, 550, 200, 630), "D");
    Doc { s, b1, b2, c, d }
}

/// Drags the selected layers by `dx`,`dy` with the Move tool, auto-nesting on.
fn drag(s: &mut Session, dx: i32, dy: i32) {
    s.execute("layer.translate", json!({"dx": dx, "dy": dy, "nest": true})).unwrap();
}

#[test]
fn a_board_dragged_over_a_loose_layer_takes_it_in_on_top() {
    let Doc { mut s, b1, d, .. } = setup();
    select(&mut s, b1);
    let steps = s.active().unwrap().history.past_len();
    drag(&mut s, 0, 150);
    assert_eq!(doc(&s).artboard_of(d), Some(b1), "Board1 covering 50 of D's 80 rows takes D in");
    assert_eq!(children(&s, b1).last(), Some(&d), "D lands on top of Board1's stack");
    assert_eq!(s.active().unwrap().history.past_len(), steps + 1, "the move and the nesting are one step");

    s.undo();
    assert_eq!(doc(&s).artboard_of(d), None, "one Undo leaves D loose again");
    assert!(doc(&s).layers.iter().any(|l| l.id == d));
}

#[test]
fn more_than_a_tenth_of_the_layer_on_the_board_decides() {
    // Board1's bottom edge at 450 + dy: 4 of D's 80 rows (5 %) at dy 104, 12 rows (15 %) at dy 112.
    for (dy, taken) in [(104, false), (112, true)] {
        let Doc { mut s, b1, d, .. } = setup();
        select(&mut s, b1);
        drag(&mut s, 0, dy);
        assert_eq!(doc(&s).artboard_of(d) == Some(b1), taken, "Board1 moved by {dy}");
    }
}

#[test]
fn an_alt_drag_copy_takes_the_layer_into_the_copy() {
    let Doc { mut s, b1, d, .. } = setup();
    let kept = children(&s, b1);
    select(&mut s, b1);
    // The Move tool's Alt-drag: an in-place copy, then the move of the copy.
    s.execute("layer.duplicate", json!({"inPlace": true, "withLinks": true})).unwrap();
    let copy = s.active().unwrap().active_layer.unwrap();
    assert_ne!(copy, b1);
    drag(&mut s, 0, 150);
    assert_eq!(doc(&s).artboard_of(d), Some(copy), "D joins the copy");
    assert_eq!(children(&s, copy).last(), Some(&d));
    assert_eq!(children(&s, b1), kept, "the original board keeps just its own children");
    assert_eq!(doc(&s).walk().iter().filter(|(_, _, l)| l.name == "D").count(), 1, "D is not copied");
}

#[test]
fn a_lock_against_auto_nesting_keeps_the_layer_loose() {
    for locked in ["board", "layer"] {
        let Doc { mut s, b1, d, .. } = setup();
        select(&mut s, if locked == "board" { b1 } else { d });
        s.execute("layer.lockLayers", json!({"artboard": true})).unwrap();
        select(&mut s, b1);
        drag(&mut s, 0, 150);
        assert_eq!(doc(&s).artboard_of(d), None, "lock on the {locked}: D stays loose");
    }
}

#[test]
fn a_lock_all_layer_stays_loose() {
    let Doc { mut s, b1, d, .. } = setup();
    select(&mut s, d);
    s.execute("layer.lockLayers", json!({"all": true})).unwrap();
    select(&mut s, b1);
    drag(&mut s, 0, 150);
    assert_eq!(doc(&s).artboard_of(d), None, "Lock All on D: Board1 doesn't take it in");
}

#[test]
fn layers_of_other_boards_are_never_taken() {
    let Doc { mut s, b1, b2, c, .. } = setup();
    select(&mut s, b1);
    drag(&mut s, 500, 0);
    assert_eq!(doc(&s).artboard_of(c), Some(b2), "C stays in Board2 under the moved Board1");
}

/// A 200x200 document holding the loose grey layers `rects`, named "A", "B", … from the bottom.
fn loose_layers(rects: &[Rect]) -> (Session, Vec<LayerId>) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 200, "height": 200})).unwrap();
    let ids = rects.iter().zip(["A", "B"]).map(|(r, name)| add_named_rect(&mut s, *r, name)).collect();
    (s, ids)
}

#[test]
fn a_lone_with_links_copy_takes_the_name() {
    let (mut s, ids) = loose_layers(&[Rect::new(10, 10, 60, 60)]);
    select(&mut s, ids[0]);
    let out = s.execute("layer.duplicate", json!({"withLinks": true, "name": "Named"})).unwrap();
    let copy = LayerId(out["layer"].as_u64().unwrap());
    assert_ne!(copy, ids[0]);
    assert_eq!(doc(&s).layer(copy).unwrap().name, "Named", "the one copy gets the name");
    assert_eq!(doc(&s).layer(ids[0]).unwrap().name, "A", "the original keeps its name");
}

#[test]
fn several_with_links_copies_keep_their_own_names() {
    let (mut s, ids) = loose_layers(&[Rect::new(10, 10, 60, 60), Rect::new(80, 80, 120, 120)]);
    select_all(&mut s, &ids);
    let out = s.execute("layer.duplicate", json!({"withLinks": true, "name": "Named"})).unwrap();
    let copies: Vec<LayerId> = out["layers"].as_array().unwrap().iter().map(|v| LayerId(v.as_u64().unwrap())).collect();
    assert_eq!(copies.len(), 2);
    assert!(copies.iter().all(|c| doc(&s).layer(*c).unwrap().name != "Named"), "two copies: neither takes the one name");
}

#[test]
fn a_with_links_copy_to_a_new_document_is_refused() {
    let (mut s, ids) = loose_layers(&[Rect::new(10, 10, 60, 60)]);
    select(&mut s, ids[0]);
    let docs = s.documents().len();
    let err = s.execute("layer.duplicate", json!({"withLinks": true, "document": "new"})).unwrap_err();
    assert!(err.to_string().contains("withLinks"), "the error names the option: {err}");
    assert_eq!(s.documents().len(), docs, "no document is made");
}
