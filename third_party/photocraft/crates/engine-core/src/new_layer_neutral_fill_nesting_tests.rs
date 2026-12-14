//! #19649: a neutral-filled new layer made at the top level joins the topmost artboard its pixels
//! cover; an empty one stays at the top level.
use crate::Session;
use photocraft_doc::{Artboard, Layer, LayerContent, LayerId, Rect};
use serde_json::{Value, json};

/// An 800×600 document: Artboard 1, Artboard 2 above it, and a top-level layer Out above both,
/// active. Returns the boards (bottom to top) and Out.
fn setup(rects: [Rect; 2]) -> (Session, [LayerId; 2], LayerId) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 800, "height": 600})).unwrap();
    let (boards, out) = s
        .edit("Synthetic artboards", |doc, active| {
            let mut layers = Vec::new();
            for (name, rect) in [("Artboard 1", rects[0]), ("Artboard 2", rects[1])] {
                let mut board = Layer::group(name, vec![Layer::raster("A", doc.pixel_format())]);
                let LayerContent::Group(group) = &mut board.content else { panic!("synthetic group") };
                group.artboard = Some(Artboard::new(rect));
                layers.push(board);
            }
            let out = Layer::raster("Out", doc.pixel_format());
            let ids = ([layers[0].id, layers[1].id], out.id);
            layers.push(out);
            doc.layers = layers.into();
            *active = Some(ids.1);
            Ok(ids)
        })
        .unwrap();
    (s, boards, out)
}

fn on_canvas() -> [Rect; 2] {
    [Rect::new(20, 20, 220, 180), Rect::new(500, 350, 700, 550)]
}

fn create(s: &mut Session, params: Value) -> LayerId {
    LayerId(s.execute("layer.new.layer", params).unwrap()["layer"].as_u64().unwrap())
}

fn roots(s: &Session) -> Vec<LayerId> {
    s.active().unwrap().doc.layers.iter().map(|l| l.id).collect()
}

#[test]
fn neutral_layer_from_a_top_level_layer_joins_the_topmost_covered_board_in_one_step() {
    let (mut s, boards, out) = setup(on_canvas());
    let before_roots = roots(&s);
    let before = s.active().unwrap().history.past_len();
    let new = create(&mut s, json!({"mode": "Overlay", "fillNeutral": true}));
    let state = s.active().unwrap();
    assert_eq!(state.doc.artboard_of(new), Some(boards[1]), "the topmost board it covers takes it");
    assert_eq!(state.doc.layer(boards[1]).unwrap().children().unwrap().last().map(|l| l.id), Some(new), "on top of the board's stack");
    assert_eq!(roots(&s), before_roots);
    assert_eq!(state.active_layer, Some(new));
    assert_eq!(state.history.past_len(), before + 1);
    assert_eq!(state.history.undo_label(), Some("New Layer"));
    assert!(s.undo());
    assert!(s.active().unwrap().doc.layer(new).is_none());
    assert_eq!(s.active().unwrap().active_layer, Some(out));
}

#[test]
fn empty_layer_from_a_top_level_layer_stays_above_it() {
    let (mut s, _, out) = setup(on_canvas());
    let new = create(&mut s, json!({"mode": "Overlay"}));
    assert_eq!(s.active().unwrap().doc.artboard_of(new), None);
    assert_eq!(roots(&s).last(), Some(&new));
    assert_eq!(roots(&s).iter().rev().nth(1), Some(&out));
}

#[test]
fn neutral_layer_covering_no_board_stays_at_the_top_level() {
    // Boards off the canvas: the fill (the canvas) covers neither.
    let (mut s, _, out) = setup([Rect::new(900, 0, 1000, 100), Rect::new(900, 200, 1000, 300)]);
    let new = create(&mut s, json!({"mode": "Overlay", "fillNeutral": true}));
    assert_eq!(s.active().unwrap().doc.artboard_of(new), None);
    assert_eq!(roots(&s).last(), Some(&new));
    assert_eq!(roots(&s).iter().rev().nth(1), Some(&out));
}
