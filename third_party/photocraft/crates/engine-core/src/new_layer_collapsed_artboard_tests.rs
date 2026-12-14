//! Canonical New Layer has a measured collapsed-artboard rule, separate from shared placement.
use super::FOOTER_ORIGIN;
use crate::Session;
use photocraft_doc::{Artboard, Layer, LayerContent, LayerId, Locks, Rect};
use serde_json::{Value, json};

fn setup(expanded: bool, visible: bool, locks: Locks) -> (Session, LayerId) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width":16,"height":16})).unwrap();
    let board = s
        .edit("Original artboard fixture", |doc, active| {
            let pixel = |name| Layer::raster(name, doc.pixel_format());
            let mut board = Layer::group("Artboard", vec![pixel("A"), pixel("B")]);
            let LayerContent::Group(group) = &mut board.content else { panic!("board fixture") };
            group.artboard = Some(Artboard::new(Rect::new(0, 0, 16, 16)));
            group.expanded = expanded;
            board.visible = visible;
            board.locks = locks;
            let id = board.id;
            doc.layers = vec![pixel("Below"), board, pixel("Above")].into();
            *active = Some(id);
            Ok(id)
        })
        .unwrap();
    (s, board)
}
fn create(s: &mut Session, p: Value) -> LayerId {
    LayerId(s.execute("layer.new.layer", p).unwrap()["layer"].as_u64().unwrap())
}
fn board_children(s: &Session, board: LayerId) -> Vec<LayerId> {
    s.active().unwrap().doc.layer(board).unwrap().children().unwrap().iter().map(|l| l.id).collect()
}

#[test]
fn collapsed_artboard_new_layer_is_directly_above_with_one_history_state() {
    let (mut s, board) = setup(false, true, Locks::default());
    let old = board_children(&s, board);
    let before = s.active().unwrap().history.past_len();
    let new = create(&mut s, json!({}));
    let state = s.active().unwrap();
    assert_eq!(state.doc.path_of(new), Some(vec![2]));
    assert_eq!(state.doc.layers[1].id, board);
    assert_eq!(state.doc.layers[2].id, new);
    assert_eq!(state.doc.artboard_of(new), None);
    assert_eq!(board_children(&s, board), old);
    assert_eq!(state.history.past_len(), before + 1);
    assert_eq!(state.history.undo_label(), Some("New Layer"));
    assert!(s.undo());
    assert!(s.active().unwrap().doc.layer(new).is_none());
    assert_eq!(s.active().unwrap().active_layer, Some(board));
}
#[test]
fn expanded_artboard_new_layer_stays_its_top_child() {
    let (mut s, board) = setup(true, true, Locks::default());
    let old = board_children(&s, board);
    let new = create(&mut s, json!({}));
    assert_eq!(s.active().unwrap().doc.path_of(new), Some(vec![1, 2]));
    assert_eq!(board_children(&s, board), old.into_iter().chain([new]).collect::<Vec<_>>());
}
#[test]
fn hidden_and_locked_collapsed_artboards_keep_the_previous_placement() {
    for (visible, locks) in [
        (false, Locks::default()),
        (true, Locks { all: true, ..Locks::default() }),
        (true, Locks { pixels: true, ..Locks::default() }),
        (true, Locks { position: true, ..Locks::default() }),
        (true, Locks { transparency: true, ..Locks::default() }),
        (true, Locks { artboard: true, ..Locks::default() }),
    ] {
        let (mut s, board) = setup(false, visible, locks);
        let new = create(&mut s, json!({}));
        assert_eq!(s.active().unwrap().doc.artboard_of(new), Some(board), "{visible}/{locks:?}");
        assert_eq!(board_children(&s, board).last(), Some(&new));
    }
}
#[test]
fn collapsed_plain_group_inside_artboard_keeps_its_sibling_placement() {
    let (mut s, board) = setup(true, true, Locks::default());
    let group = s
        .edit("Original nested group", |doc, active| {
            let mut layer = Layer::group("Inner", Vec::new());
            let LayerContent::Group(group) = &mut layer.content else { panic!("group") };
            group.expanded = false;
            let id = layer.id;
            doc.layer_mut(board).unwrap().children_mut().unwrap().insert(0, layer);
            *active = Some(id);
            Ok(id)
        })
        .unwrap();
    let new = create(&mut s, json!({}));
    let doc = &s.active().unwrap().doc;
    assert_eq!(doc.path_of(group), Some(vec![1, 0]));
    assert_eq!(doc.path_of(new), Some(vec![1, 1]));
    assert_eq!(doc.artboard_of(new), Some(board));
}
#[test]
fn footer_origin_places_as_the_menu_and_explicit_below_keeps_its_placement() {
    let (mut s, board) = setup(false, true, Locks::default());
    let params = json!({(FOOTER_ORIGIN):true});
    s.precheck("layer.new.layer", &params).unwrap();
    let new = create(&mut s, params.clone());
    // #20886: Alt+click's dialog puts the layer above the collapsed board, as the menu does.
    assert_eq!(s.active().unwrap().doc.artboard_of(new), None);
    assert_eq!(s.active().unwrap().doc.path_of(new), Some(vec![2]));
    assert_eq!(s.active().unwrap().doc.path_of(board), Some(vec![1]));
    let recorded = s.journal.iter().rev().find(|(id, _)| id == "layer.new.layer").unwrap().1.clone();
    assert_eq!(recorded[FOOTER_ORIGIN], true);
    let (mut replay, other_board) = setup(false, true, Locks::default());
    let new = create(&mut replay, recorded);
    assert_eq!(replay.active().unwrap().doc.artboard_of(new), None);
    assert_eq!(replay.active().unwrap().doc.path_of(other_board), Some(vec![1]));
    assert_eq!(replay.active().unwrap().doc.path_of(new), Some(vec![2]));
    let (mut below, board) = setup(false, true, Locks::default());
    let new = create(&mut below, json!({"position":"below"}));
    assert_eq!(below.active().unwrap().doc.path_of(new), Some(vec![1]));
    assert_eq!(below.active().unwrap().doc.path_of(board), Some(vec![2]));
    let (mut explicit_above, _) = setup(false, true, Locks::default());
    let new = create(&mut explicit_above, json!({"position":"above"}));
    assert_eq!(explicit_above.active().unwrap().doc.path_of(new), Some(vec![2]));
}
#[test]
fn shared_auto_placement_and_invalid_origin_remain_independent() {
    let (mut s, board) = setup(false, true, Locks::default());
    let doc = &s.active().unwrap().doc;
    let layer = Layer::raster("Shared source", doc.pixel_format());
    for place in [crate::layer_place::Place::Auto, crate::layer_place::Place::AutoEditable] {
        assert_eq!(crate::layer_place::insertion_point(doc, Some(board), &layer, place), (vec![1], 2));
    }
    let before = s.active().unwrap().doc.clone();
    let history = s.active().unwrap().history.past_len();
    let journal = s.journal.len();
    let bad = json!({(FOOTER_ORIGIN):"yes"});
    assert!(s.precheck("layer.new.layer", &bad).is_err());
    assert!(s.execute("layer.new.layer", bad).is_err());
    assert_eq!(&*s.active().unwrap().doc, &*before);
    assert_eq!(s.active().unwrap().history.past_len(), history);
    assert_eq!(s.journal.len(), journal);
}
