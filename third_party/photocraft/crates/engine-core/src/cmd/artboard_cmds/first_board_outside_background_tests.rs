use super::*;

#[test]
fn a_first_board_drawn_outside_keeps_the_converted_background_at_the_bottom() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 400, "height": 300, "background": "white"})).unwrap();
    let background = s.active().unwrap().doc.background().unwrap().id;
    s.edit("Paint Background and add Top", |doc, active| {
        let format = doc.pixel_format();
        let red = photocraft_raster::from_rgba(&format, [1.0, 0.0, 0.0, 1.0]);
        doc.background_mut().unwrap().surface_mut().unwrap().fill_rect(Rect::new(50, 50, 150, 150), &red);
        *active = Some(doc.insert_above(None, Layer::raster("Top", format)));
        Ok(())
    })
    .unwrap();
    let before = s.active().unwrap().history.entries().len();

    let result = s.execute("layer.new.artboard", json!({"rect": [473, -203, 150, 150], "takeBackground": true})).unwrap();
    let board = LayerId(result["layer"].as_u64().unwrap());
    let state = s.active().unwrap();
    let doc = &state.doc;
    assert!(doc.background().is_none());
    assert_eq!(doc.layers.iter().map(|layer| layer.name.as_str()).collect::<Vec<_>>(), ["Layer 0", "Top", "Artboard 1"]);
    let layer = &doc.layers[0];
    assert_eq!(layer.id, background);
    assert!(!layer.locks.transparency && !layer.locks.position);
    let board = doc.layer(board).unwrap();
    assert!(board.children().unwrap().is_empty());
    let frame = board.artboard().unwrap().rect;
    let (dx, dy) = (frame.x0 - 473, frame.y0 + 203);
    assert_eq!(layer.surface().unwrap().rgba(100 + dx, 100 + dy), [1.0, 0.0, 0.0, 1.0]);
    let after = state.history.entries();
    assert_eq!(after.len(), before + 1);
    assert_eq!(after.last().map(String::as_str), Some("New Artboard"));

    s.undo();
    let doc = &s.active().unwrap().doc;
    let restored = doc.background().unwrap();
    assert_eq!(restored.id, background);
    assert_eq!(restored.name, "Background");
    assert!(restored.locks.transparency && restored.locks.position);
    assert_eq!(restored.surface().unwrap().rgba(100, 100), [1.0, 0.0, 0.0, 1.0]);
    assert!(doc.artboards().is_empty());
    assert_eq!((doc.size.width, doc.size.height), (400, 300));
}

#[test]
fn a_first_board_that_partly_overlaps_the_background_keeps_the_existing_adoption() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 400, "height": 300, "background": "white"})).unwrap();
    let background = s.active().unwrap().doc.background().unwrap().id;
    let result = s.execute("layer.new.artboard", json!({"rect": [390, 100, 50, 50], "takeBackground": true})).unwrap();
    let board = LayerId(result["layer"].as_u64().unwrap());
    let doc = &s.active().unwrap().doc;
    assert_eq!(doc.layers.len(), 1);
    let [layer] = doc.layer(board).unwrap().children().unwrap() else { panic!("one adopted Background") };
    assert_eq!(layer.id, background);
    assert_eq!(layer.name, "Layer 0");
}
