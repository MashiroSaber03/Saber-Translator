//! Synthetic geometry for #19648: neither artboard contains the 800×600 canvas centre.
use crate::Session;
use photocraft_doc::{Artboard, Layer, LayerContent, LayerId, Locks, Rect};
use serde_json::{Value, json};

fn setup() -> (Session, [LayerId; 2]) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 800, "height": 600})).unwrap();
    let ids = s
        .edit("Synthetic off-centre artboards", |doc, active| {
            let mut boards = Vec::new();
            for (name, rect) in [("Artboard 1", Rect::new(20, 20, 220, 180)), ("Artboard 2", Rect::new(500, 350, 700, 550))] {
                let mut board = Layer::group(name, vec![Layer::raster("A", doc.pixel_format()), Layer::raster("B", doc.pixel_format())]);
                let LayerContent::Group(group) = &mut board.content else { panic!("synthetic group") };
                group.artboard = Some(Artboard::new(rect));
                group.expanded = true;
                boards.push(board);
            }
            let ids = [boards[0].id, boards[1].id];
            boards.push(Layer::raster("Out", doc.pixel_format()));
            doc.layers = boards.into();
            *active = Some(ids[0]);
            Ok(ids)
        })
        .unwrap();
    (s, ids)
}

fn children(s: &Session, board: LayerId) -> Vec<LayerId> {
    s.active().unwrap().doc.layer(board).unwrap().children().unwrap().iter().map(|layer| layer.id).collect()
}

fn create(s: &mut Session, extra: Value) -> LayerId {
    let mut params = json!({"mode": "Overlay", "fillNeutral": true});
    params.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    LayerId(s.execute("layer.new.layer", params).unwrap()["layer"].as_u64().unwrap())
}

fn full_canvas(s: &Session, id: LayerId) {
    let state = s.active().unwrap();
    let surface = state.doc.layer(id).unwrap().surface().unwrap();
    assert_eq!(surface.content_bounds(), state.doc.bounds());
    for (x, y) in [(0, 0), (799, 599), (400, 300)] {
        let rgba = surface.rgba(x, y);
        assert!((rgba[0] - 0.5).abs() <= 1.0 / 255.0 && rgba[3] == 1.0, "neutral fill extends outside the board");
    }
}

#[test]
fn neutral_new_layer_is_top_child_of_either_expanded_off_centre_artboard_in_one_undo() {
    for board_index in 0..2 {
        let (mut s, boards) = setup();
        let board = boards[board_index];
        s.execute("layer.select", json!({"layer": board.0})).unwrap();
        let old = children(&s, board);
        let roots: Vec<_> = s.active().unwrap().doc.layers.iter().map(|layer| layer.id).collect();
        let before = s.active().unwrap().history.past_len();
        let new = create(&mut s, json!({}));
        let state = s.active().unwrap();
        assert_eq!(state.doc.artboard_of(new), Some(board));
        assert_eq!(state.doc.layers.iter().map(|layer| layer.id).collect::<Vec<_>>(), roots);
        assert_eq!(children(&s, board), old.iter().copied().chain([new]).collect::<Vec<_>>());
        assert_eq!(state.active_layer, Some(new));
        assert_eq!(state.history.past_len(), before + 1);
        assert_eq!(state.history.undo_label(), Some("New Layer"));
        full_canvas(&s, new);
        assert!(s.undo());
        assert!(s.active().unwrap().doc.layer(new).is_none());
        assert_eq!(children(&s, board), old);
        assert_eq!(s.active().unwrap().active_layer, Some(board));
    }
}

#[test]
fn neutral_new_layer_above_an_active_child_stays_inside_with_full_canvas_bounds() {
    for board_index in 0..2 {
        let (mut s, boards) = setup();
        let board = boards[board_index];
        let old = children(&s, board);
        s.execute("layer.select", json!({"layer": old[0].0})).unwrap();
        let before = s.active().unwrap().history.past_len();
        let new = create(&mut s, json!({}));
        assert_eq!(children(&s, board), [old[0], new, old[1]]);
        assert_eq!(s.active().unwrap().doc.artboard_of(new), Some(board));
        assert_eq!(s.active().unwrap().history.past_len(), before + 1);
        full_canvas(&s, new);
    }
}

#[test]
fn collapsed_footer_below_hidden_and_locked_neutral_placement_is_unchanged() {
    let cases = [
        (false, true, Locks::default(), json!({}), 1),
        (true, true, Locks::default(), json!({(super::FOOTER_ORIGIN): true}), 1),
        (true, true, Locks::default(), json!({"position": "below"}), 0),
        (true, false, Locks::default(), json!({}), 1),
        (true, true, Locks { all: true, ..Default::default() }, json!({}), 1),
        (true, true, Locks { pixels: true, ..Default::default() }, json!({}), 1),
        (true, true, Locks { position: true, ..Default::default() }, json!({}), 1),
        (true, true, Locks { transparency: true, ..Default::default() }, json!({}), 1),
        (true, true, Locks { artboard: true, ..Default::default() }, json!({}), 1),
    ];
    for (expanded, visible, locks, extra, index) in cases {
        let (mut s, [board, _]) = setup();
        s.edit("Synthetic board state", |doc, _| {
            let layer = doc.layer_mut(board).unwrap();
            layer.visible = visible;
            layer.locks = locks;
            let LayerContent::Group(group) = &mut layer.content else { panic!("board") };
            group.expanded = expanded;
            Ok(())
        })
        .unwrap();
        let old = children(&s, board);
        let new = create(&mut s, extra);
        assert_eq!(s.active().unwrap().doc.path_of(new), Some(vec![index]), "{expanded}/{visible}/{locks:?}");
        assert_eq!(children(&s, board), old);
        full_canvas(&s, new);
    }
}

#[test]
fn shared_content_placement_still_tests_the_content_centre() {
    use crate::layer_place::{Place, insertion_point};
    let (s, [board, _]) = setup();
    let doc = &s.active().unwrap().doc;
    for place in [Place::Auto, Place::AutoEditable] {
        for (bounds, expected) in [(Rect::new(30, 30, 40, 40), (vec![0], 2)), (doc.bounds(), (vec![], 1))] {
            let mut layer = Layer::raster("Synthetic placed content", doc.pixel_format());
            layer.surface_mut().unwrap().fill_rect(bounds, &[0.5, 0.5, 0.5, 1.0]);
            assert_eq!(insertion_point(doc, Some(board), &layer, place), expected);
        }
    }
}

#[test]
fn actual_paste_and_place_keep_off_board_content_above_the_board() {
    for paste in [true, false] {
        let (mut s, [board, _]) = setup();
        let new = if paste {
            let mut surface = photocraft_raster::Surface::new(s.active().unwrap().doc.pixel_format());
            let bounds = Rect::new(0, 0, 10, 6);
            surface.fill_rect(bounds, &[0.5, 0.5, 0.5, 1.0]);
            *s.clipboard =
                Some(crate::edit_cmds::Clip { svg: None, components: None, surface, bounds, layers: None, resolution: None, source: None, board: None });
            LayerId(s.execute("edit.paste", json!({})).unwrap()["layer"].as_u64().unwrap())
        } else {
            let image = photocraft_codecs::Image::from_u8(10, 6, photocraft_codecs::ChannelLayout::Rgb, vec![128; 10 * 6 * 3]).unwrap();
            let bytes = photocraft_codecs::encode(&image, photocraft_codecs::Format::Png, &Default::default()).unwrap();
            LayerId(crate::file_cmds::place_bytes(&mut s, "synthetic.png", bytes, None, &json!({})).unwrap()["layer"].as_u64().unwrap())
        };
        assert_eq!(s.active().unwrap().doc.path_of(new), Some(vec![1]), "Paste={paste}");
        assert_eq!(s.active().unwrap().doc.artboard_of(new), None);
        assert_eq!(s.active().unwrap().doc.layers[0].id, board);
    }
}
