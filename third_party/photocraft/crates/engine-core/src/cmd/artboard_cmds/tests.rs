use super::*;
use photocraft_geom::Rect;

fn session(depth: u32) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 100, "height": 80, "depth": depth})).unwrap();
    s
}

fn doc(s: &Session) -> &Document {
    &s.active().unwrap().doc
}

fn add_square(s: &mut Session, r: Rect, rgba: [f32; 4]) -> LayerId {
    s.edit("sq", |doc, active| {
        let fmt = doc.pixel_format();
        let mut l = Layer::raster(doc.next_layer_name("Layer"), fmt);
        l.surface_mut().unwrap().fill_rect(r, &photocraft_raster::from_rgba(&fmt, rgba));
        let id = doc.insert_above(None, l);
        *active = Some(id);
        Ok(id)
    })
    .unwrap()
}

#[test]
fn new_artboards_place_and_grow_canvas() {
    let mut s = session(8);
    let r = s.execute("layer.new.artboard", json!({"rect": [0, 0, 100, 80]})).unwrap();
    let a1 = LayerId(r["layer"].as_u64().unwrap());
    assert_eq!(doc(&s).layer(a1).unwrap().name, "Artboard 1");
    // Default: canvas-sized, right of the last board with a gap; the canvas grows.
    let r = s.execute("layer.new.artboard", json!({"background": "black"})).unwrap();
    assert_eq!(r["rect"], json!([200, 0, 100, 80]));
    assert_eq!(doc(&s).size.width, 300);
    let r = s.execute("layer.new.artboard", json!({"preset": "iPhone 14", "x": 0, "y": 100})).unwrap();
    assert_eq!(r["rect"], json!([0, 100, 390, 844]));
    assert_eq!(doc(&s).artboards().len(), 3);
    assert!(s.execute("layer.new.artboard", json!({"preset": "Nope"})).is_err());
    assert!(s.execute("layer.new.artboard", json!({"rect": [0, 0, 0, 5]})).is_err());
    assert!(s.execute("layer.new.artboard", json!({"background": "plaid"})).is_err());
    // Undo removes the board (and the canvas growth).
    s.undo();
    assert_eq!(doc(&s).artboards().len(), 2);
    assert_eq!(doc(&s).size.height, 80);
}

#[test]
fn from_layers_and_group_then_compose_clips() {
    for depth in [8, 16, 32] {
        let mut s = session(depth);
        let red = add_square(&mut s, Rect::new(10, 10, 30, 30), [1.0, 0.0, 0.0, 1.0]);
        let r = s.execute("layer.new.artboardFromLayers", json!({"name": "Board"})).unwrap();
        assert_eq!(r["rect"], json!([10, 10, 20, 20]));
        let gid = LayerId(r["layer"].as_u64().unwrap());
        assert_eq!(doc(&s).artboard_of(red), Some(gid));
        // Grow the board; the white background shows around the square, nothing outside it.
        s.execute("layer.artboard.set", json!({"width": 40, "height": 40})).unwrap();
        let px = |s: &Session, x, y| photocraft_compose::render(doc(s), Rect::new(x, y, x + 1, y + 1)).px[0];
        assert!(px(&s, 40, 40)[0] > 0.99 && px(&s, 40, 40)[1] > 0.99, "{depth}");
        assert!(px(&s, 15, 15)[1] < 0.01);
        // Moving the board moves its contents.
        s.execute("layer.artboard.set", json!({"x": 50, "y": 20})).unwrap();
        let a = doc(&s).layer(gid).unwrap().artboard().unwrap().clone();
        assert_eq!(a.rect, Rect::from_xywh(50, 20, 40, 40));
        let surf = doc(&s).layer(red).unwrap().surface().unwrap();
        assert_eq!(surf.content_bounds(), Rect::new(50, 20, 70, 40));
        // layer.translate on the board does the same.
        s.execute("layer.translate", json!({"layer": gid.0, "dx": -5, "dy": 0})).unwrap();
        assert_eq!(doc(&s).layer(gid).unwrap().artboard().unwrap().rect.x0, 45);
        assert_eq!(doc(&s).layer(red).unwrap().surface().unwrap().content_bounds().x0, 45);
        // Background and name.
        s.execute("layer.artboard.set", json!({"background": "custom", "color": "#00ff00", "name": "Green"})).unwrap();
        let l = doc(&s).layer(gid).unwrap();
        assert_eq!(l.name, "Green");
        assert!(matches!(l.artboard().unwrap().background, ArtboardBackground::Custom(_)));
        // A plain group becomes an artboard sized to its contents.
        add_square(&mut s, Rect::new(0, 60, 8, 70), [0.0, 0.0, 1.0, 1.0]);
        let g = s.execute("layer.groupLayers", json!({})).unwrap();
        let gid2 = g["layer"].as_u64().unwrap();
        assert!(s.is_enabled("layer.new.artboardFromGroup"));
        let r = s.execute("layer.new.artboardFromGroup", json!({"layer": gid2})).unwrap();
        assert_eq!(r["rect"], json!([0, 60, 8, 10]));
        assert!(!s.is_enabled("layer.new.artboardFromGroup"));
    }
}

/// #7945: one layer selected inside an artboard aligns to that artboard, as in Photoshop, not to
/// the canvas (which would move it out of the board). The board itself still aligns to the canvas.
#[test]
fn a_lone_layer_in_an_artboard_aligns_to_the_artboard() {
    for depth in [8, 16, 32] {
        let mut s = session(depth);
        let red = add_square(&mut s, Rect::new(10, 10, 20, 20), [1.0, 0.0, 0.0, 1.0]);
        let board = LayerId(s.execute("layer.new.artboardFromLayers", json!({})).unwrap()["layer"].as_u64().unwrap());
        s.execute("layer.artboard.set", json!({"x": 140, "y": 20, "width": 40, "height": 50})).unwrap();
        let bounds = |s: &Session, id: LayerId| crate::layer_multi_cmds::layer_bounds(doc(s).layer(id).unwrap()).unwrap();
        assert_eq!(bounds(&s, red), Rect::new(140, 20, 150, 30), "{depth}");

        s.execute("layer.select", json!({"layer": red.0})).unwrap();
        s.execute("layer.align.rightEdges", json!({})).unwrap();
        assert_eq!(bounds(&s, red), Rect::new(170, 20, 180, 30), "{depth}: to the board's right edge");
        s.execute("layer.align.verticalCenters", json!({})).unwrap();
        assert_eq!(bounds(&s, red), Rect::new(170, 40, 180, 50), "{depth}: to the board's centre");
        // An explicit `to` still wins.
        s.execute("layer.align.topEdges", json!({"to": "canvas"})).unwrap();
        assert_eq!(bounds(&s, red).y0, 0, "{depth}");

        // The artboard alone has no board around it: its contents align to the canvas.
        s.execute("layer.select", json!({"layer": board.0})).unwrap();
        s.execute("layer.align.leftEdges", json!({})).unwrap();
        assert_eq!(bounds(&s, red).x0, 0, "{depth}");
    }
}

#[test]
fn clear_artboard_guides_only_inside() {
    let mut s = session(8);
    s.execute("layer.new.artboard", json!({"rect": [0, 0, 50, 50]})).unwrap();
    s.edit("guides", |d, _| {
        d.guides.vertical = vec![10.0, 70.0];
        d.guides.horizontal = vec![20.0];
        Ok(())
    })
    .unwrap();
    assert_eq!(s.execute("view.clearSelectedArtboardGuides", json!({})).unwrap()["cleared"], 2);
    assert_eq!(doc(&s).guides.vertical, vec![70.0]);
    assert!(doc(&s).guides.horizontal.is_empty());
    // Clear Canvas Guides leaves the artboard's guides.
    s.edit("guides", |d, _| {
        d.guides.vertical = vec![10.0, 70.0];
        Ok(())
    })
    .unwrap();
    assert_eq!(s.execute("view.clearCanvasGuides", json!({})).unwrap()["cleared"], 1);
    assert_eq!(doc(&s).guides.vertical, vec![10.0]);
}

/// Clearing guides drops their colours, so a guide added later at the same place doesn't inherit one.
#[test]
fn clearing_guides_drops_their_colours() {
    let mut s = session(8);
    let coloured = |s: &mut Session, x: f64| s.execute("view.newGuide", json!({"orientation": "vertical", "position": x, "color": "magenta"})).unwrap();
    let colour = |s: &Session, x: f64| doc(s).guides.color(true, x);
    s.execute("layer.new.artboard", json!({"rect": [0, 0, 50, 50]})).unwrap();
    coloured(&mut s, 10.0);
    coloured(&mut s, 70.0);
    s.execute("view.clearSelectedArtboardGuides", json!({})).unwrap();
    s.execute("view.clearCanvasGuides", json!({})).unwrap();
    assert!(doc(&s).guides.colors.is_empty());
    s.execute("view.newGuide", json!({"orientation": "vertical", "position": 10})).unwrap();
    s.execute("view.newGuide", json!({"orientation": "vertical", "position": 70})).unwrap();
    assert_eq!((colour(&s, 10.0), colour(&s, 70.0)), (None, None));
    // New Guide Layout's Clear Existing Guides likewise; a guide it keeps keeps its colour.
    s.execute("view.clearGuides", json!({})).unwrap();
    coloured(&mut s, 0.0);
    s.execute("view.newGuideLayout", json!({"columns": 1})).unwrap();
    assert_eq!(colour(&s, 0.0), Some([0xff, 0x00, 0xff]));
    s.execute("view.newGuideLayout", json!({"columns": 1, "clearExisting": true})).unwrap();
    assert!(doc(&s).guides.vertical.contains(&0.0));
    assert_eq!(colour(&s, 0.0), None);
}

#[test]
fn export_to_files_and_pdf() {
    let mut s = session(16);
    add_square(&mut s, Rect::new(0, 0, 10, 10), [1.0, 0.0, 0.0, 1.0]);
    s.execute("layer.new.artboardFromLayers", json!({"name": "Red Board"})).unwrap();
    s.execute("layer.new.artboard", json!({"rect": [20, 0, 30, 15], "name": "Empty/One", "background": "transparent"})).unwrap();
    let dir = std::env::temp_dir().join(format!("photocraft-artboards-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let d = dir.to_string_lossy().into_owned();
    let r = s.execute("file.export.artboardsToFiles", json!({"dir": d, "prefix": "site"})).unwrap();
    let files: Vec<String> = r["files"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
    assert_eq!(files.len(), 2);
    assert!(files[0].ends_with("/siteEmpty_One.png"), "{files:?}");
    assert!(files[1].ends_with("/siteRed-Board.png"), "{files:?}");
    let img = photocraft_io::import("x.png", &std::fs::read(&files[1]).unwrap()).unwrap().document;
    assert_eq!((img.size.width, img.size.height), (10, 10));
    let img2 = photocraft_io::import("x.png", &std::fs::read(&files[0]).unwrap()).unwrap().document;
    assert_eq!((img2.size.width, img2.size.height), (30, 15));
    // Layered PSD keeps the board, moved to the origin.
    let r = s.execute("file.export.artboardsToFiles", json!({"dir": d, "prefix": "", "format": "psd", "artboards": [doc(&s).artboards()[0].0.0]})).unwrap();
    let psd = photocraft_io::import("x.psd", &std::fs::read(r["files"][0].as_str().unwrap()).unwrap()).unwrap().document;
    assert_eq!(psd.artboards()[0].2.rect, Rect::new(0, 0, 10, 10));
    let pdf = join(&d, "boards.pdf");
    let r = s.execute("file.export.artboardsToPdf", json!({"path": pdf})).unwrap();
    assert_eq!(r["pages"], 2);
    let bytes = std::fs::read(&pdf).unwrap();
    assert!(bytes.starts_with(b"%PDF-1.4"));
    assert!(bytes.ends_with(b"%%EOF\n"));
    let text = String::from_utf8_lossy(&bytes);
    assert_eq!(text.matches("/Type /Page ").count(), 2);
    assert_eq!(text.matches("/DCTDecode").count(), 2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn raster_pdf_xref_offsets_point_at_objects() {
    let pdf = raster_pdf(&[(2, 3, 72.0, vec![0xff, 0xd8, 0xff, 0xd9])]);
    let text = String::from_utf8_lossy(&pdf).into_owned();
    let xref = text.rfind("xref\n").unwrap();
    let offsets: Vec<usize> = text[xref..].lines().skip(3).take(5).map(|l| l[..10].parse().unwrap()).collect();
    for (i, o) in offsets.iter().enumerate() {
        assert!(text[*o..].starts_with(&format!("{} 0 obj", i + 1)));
    }
    assert!(text.contains("/MediaBox [0 0 2.000 3.000]"));
}

#[test]
fn disabled_without_artboards() {
    let mut s = session(8);
    for id in
        ["layer.artboard.set", "view.clearSelectedArtboardGuides", "file.export.artboardsToFiles", "file.export.artboardsToPdf", "layer.new.artboardFromGroup"]
    {
        assert!(!s.is_enabled(id), "{id}");
    }
    assert!(s.is_enabled("layer.new.artboard"));
    assert!(s.is_enabled("layer.new.artboardFromLayers"));
    let _ = s.execute("layer.new.artboard", json!({}));
    assert!(!s.is_enabled("layer.new.artboardFromLayers"));
}

/// Runs `cmd` and asserts it fails with a bad-params error that leaves the document, its
/// revision, its active layer and its history exactly as they were (#931).
fn assert_rejected(s: &mut Session, cmd: &str, p: Value) -> String {
    let d = s.active().unwrap();
    let (before, rev, active, past) = (d.doc.clone(), d.revision, d.active_layer, d.history.past_len());
    let err = s.execute(cmd, p.clone()).expect_err(&format!("{cmd} {p} should fail"));
    assert!(matches!(err, EngineError::BadParams { .. }), "{cmd} {p}: {err}");
    let d = s.active().unwrap();
    assert!(d.doc == before, "{cmd} {p} changed the document");
    assert_eq!(d.revision, rev, "{cmd} {p}");
    assert_eq!(d.active_layer, active, "{cmd} {p}");
    assert_eq!(d.history.past_len(), past, "{cmd} {p} recorded a history step");
    err.to_string()
}

fn board_rect(s: &Session, id: u64) -> Rect {
    doc(s).layer(LayerId(id)).unwrap().artboard().unwrap().rect
}

#[test]
fn new_artboard_rejects_coordinates_past_the_32_bit_range() {
    let mut s = session(8);
    // A board flush with the far right edge: x1 = i32::MAX.
    let r = s.execute("layer.new.artboard", json!({"x": i32::MAX - 50, "y": 0, "width": 50, "height": 50})).unwrap();
    assert_eq!(r["rect"], json!([i32::MAX - 50, 0, 50, 50]));
    // Default placement right of it has no room: an error naming the edge, not a wrapped x.
    let msg = assert_rejected(&mut s, "layer.new.artboard", json!({}));
    assert!(msg.contains(&i32::MAX.to_string()), "{msg}");
    assert_rejected(&mut s, "layer.new.artboard", json!({"preset": "iPhone 14"}));
    // An explicit position still works beside it (the canvas grew to its 300000 px cap).
    let r = s.execute("layer.new.artboard", json!({"x": 0})).unwrap();
    assert_eq!(r["rect"], json!([0, 0, 300_000, 80]));
    let r = s.execute("layer.new.artboard", json!({"preset": "A4", "x": 0, "y": 100})).unwrap();
    assert_eq!(r["rect"], json!([0, 100, 595, 842]));
    assert_eq!(doc(&s).artboards().len(), 3);

    // Default placement whose x fits but whose canvas-sized width runs past the edge.
    let mut s = session(8);
    s.execute("layer.new.artboard", json!({"x": i32::MAX - 250, "width": 50, "height": 50})).unwrap();
    assert_rejected(&mut s, "layer.new.artboard", json!({}));

    // Explicit rects that would end past i32::MAX (or start outside it) are rejected, not clamped.
    let mut s = session(8);
    for p in [
        json!({"x": i32::MAX, "width": 50, "height": 50}),
        json!({"x": i32::MAX - 10, "width": 50, "height": 50}),
        json!({"y": i32::MAX - 10, "width": 50, "height": 50}),
        json!({"rect": [i32::MAX - 10, 0, 50, 50]}),
        json!({"rect": [0, i32::MAX, 50, 50]}),
        json!({"rect": [3e9, 0, 50, 50]}),
        json!({"rect": [-3e9, 0, 50, 50]}),
        json!({"rect": [0, 0, 3e9, 50]}),
        json!({"x": 0, "width": 3_000_000_000_i64, "height": 50}),
    ] {
        assert_rejected(&mut s, "layer.new.artboard", p);
    }
    // Representable extremes are fine: flush with either edge.
    let r = s.execute("layer.new.artboard", json!({"x": i32::MIN, "y": i32::MIN, "width": 50, "height": 50})).unwrap();
    assert_eq!(r["rect"], json!([i32::MIN, i32::MIN, 50, 50]));
    let r = s.execute("layer.new.artboard", json!({"rect": [i32::MAX - 50, i32::MAX - 50, 50, 50]})).unwrap();
    assert_eq!(r["rect"], json!([i32::MAX - 50, i32::MAX - 50, 50, 50]));
}

#[test]
fn edit_artboard_rejects_moves_and_sizes_past_the_32_bit_range() {
    let mut s = session(8);
    let r = s.execute("layer.new.artboard", json!({"x": i32::MIN, "y": i32::MIN, "width": 50, "height": 50})).unwrap();
    let id = r["layer"].as_u64().unwrap();
    // Moving the board with its contents from one edge to the other needs an offset of about
    // 2^32, which no layer can be translated by.
    let msg = assert_rejected(&mut s, "layer.artboard.set", json!({"x": i32::MAX - 50}));
    assert!(msg.contains("4294967245"), "{msg}");
    assert_rejected(&mut s, "layer.artboard.set", json!({"y": i32::MAX - 50}));
    // A rect that would end past the edge is rejected with or without moving the contents.
    assert_rejected(&mut s, "layer.artboard.set", json!({"x": i32::MAX, "moveContents": false}));
    assert_rejected(&mut s, "layer.artboard.set", json!({"x": i32::MAX - 10}));
    assert_rejected(&mut s, "layer.artboard.set", json!({"rect": [i32::MAX - 10, 0, 50, 50], "moveContents": false}));
    // Without the contents only the board's own rect changes, so the far move is fine.
    let r = s.execute("layer.artboard.set", json!({"x": i32::MAX - 50, "y": i32::MAX - 50, "moveContents": false})).unwrap();
    assert_eq!(r["rect"], json!([i32::MAX - 50, i32::MAX - 50, 50, 50]));
    assert_eq!(board_rect(&s, id), Rect::new(i32::MAX - 50, i32::MAX - 50, i32::MAX, i32::MAX));
    // Resizing past the edge is rejected instead of shrinking the board to fit.
    assert_rejected(&mut s, "layer.artboard.set", json!({"width": 51}));
    assert_rejected(&mut s, "layer.artboard.set", json!({"height": 3_000_000_000_i64}));
    assert_rejected(&mut s, "layer.artboard.set", json!({"preset": "iPhone 14"}));
    // A board at the edge can still be shrunk or moved back in.
    let r = s.execute("layer.artboard.set", json!({"width": 20})).unwrap();
    assert_eq!(r["rect"], json!([i32::MAX - 50, i32::MAX - 50, 20, 50]));
    let r = s.execute("layer.artboard.set", json!({"x": 0, "y": 0, "moveContents": false})).unwrap();
    assert_eq!(r["rect"], json!([0, 0, 20, 50]));
}

#[test]
fn artboards_at_ordinary_coordinates_still_place_and_edit() {
    // Default placement leaves a 100 px gap right of the rightmost board.
    let mut s = session(8);
    let r = s.execute("layer.new.artboard", json!({"x": 10, "width": 50, "height": 50})).unwrap();
    let first = r["layer"].as_u64().unwrap();
    let r = s.execute("layer.new.artboard", json!({"width": 50})).unwrap();
    assert_eq!(r["rect"], json!([160, 0, 50, 80]));
    // Editing moves the board (and its contents) and resizes it.
    let red = add_square(&mut s, Rect::new(20, 10, 30, 20), [1.0, 0.0, 0.0, 1.0]);
    s.edit("into board", |doc, _| {
        let l = doc.remove(red).unwrap();
        let LayerContent::Group(g) = &mut doc.layer_mut(LayerId(first)).unwrap().content else { panic!("not a group") };
        g.children.push(l);
        Ok(())
    })
    .unwrap();
    let r = s.execute("layer.artboard.set", json!({"layer": first, "x": 200})).unwrap();
    assert_eq!(r["rect"], json!([200, 0, 50, 50]));
    assert_eq!(doc(&s).layer(red).unwrap().surface().unwrap().content_bounds(), Rect::new(210, 10, 220, 20));
    let r = s.execute("layer.artboard.set", json!({"layer": first, "width": 70, "height": 40})).unwrap();
    assert_eq!(r["rect"], json!([200, 0, 70, 40]));
}

#[test]
fn export_rejects_a_board_too_far_from_the_origin() {
    let mut s = session(8);
    s.execute("layer.new.artboard", json!({"x": i32::MIN, "width": 50, "height": 50, "name": "Far"})).unwrap();
    let dir = std::env::temp_dir().join(format!("photocraft-artboards-931-{}", std::process::id()));
    let d = dir.to_string_lossy().into_owned();
    // Moving the board to the origin needs dx = 2^31, one past i32::MAX: an error, not a panic.
    let err = s.execute("file.export.artboardsToFiles", json!({"dir": d})).unwrap_err().to_string();
    assert!(err.contains(&i32::MIN.to_string()), "{err}");
    let pdf = join(&d, "boards.pdf");
    assert!(s.execute("file.export.artboardsToPdf", json!({"path": pdf})).is_err());
    assert!(!dir.exists(), "nothing was written");
    // One pixel in from the edge is representable and still exports.
    let one = artboard_document(doc(&s), doc(&s).artboards()[0].0);
    assert!(one.is_err());
    s.execute("layer.artboard.set", json!({"x": i32::MIN + 1, "moveContents": false})).unwrap();
    let one = artboard_document(doc(&s), doc(&s).artboards()[0].0).unwrap().unwrap();
    assert_eq!((one.size.width, one.size.height), (50, 50));
    assert_eq!(one.artboards()[0].2.rect, Rect::new(0, 0, 50, 50));
}

/// Artboards to Files moves paths, notes, slices and Count/Ruler marks with the board, like its
/// layers and guides, so they land on the same pixels in the exported file.
#[test]
fn artboard_export_moves_paths_notes_slices_and_marks_with_the_board() {
    use photocraft_doc::{CountGroup, NamedPath, Note, Path, Slice, Subpath};
    let mut s = session(8);
    s.execute("layer.new.artboard", json!({"x": 200, "y": 100, "width": 50, "height": 50})).unwrap();
    s.edit("marks", |d, _| {
        d.paths.push(NamedPath {
            name: "P".into(),
            path: Path::new(vec![Subpath::polygon(&[(210.0, 110.0), (240.0, 110.0), (240.0, 140.0)])]),
            psd_raw: None,
            symmetry: None,
        });
        d.work_path = Some(Path::new(vec![Subpath::polygon(&[(205.0, 105.0), (215.0, 105.0), (215.0, 115.0)])]));
        d.notes.push(Note { position: [220.0, 120.0], popup: [220.0, 120.0, 260.0, 160.0], ..Default::default() });
        d.slices.list.push(Slice { id: 1, rect: Rect::new(210, 110, 230, 130), ..Default::default() });
        d.measurement.count_groups.push(CountGroup { points: vec![[225.0, 125.0]], ..Default::default() });
        Ok(())
    })
    .unwrap();
    let one = artboard_document(doc(&s), doc(&s).artboards()[0].0).unwrap().unwrap();
    let k = &one.paths[0].path.subpaths[0].knots[0].anchor;
    assert_eq!((k.x, k.y), (10.0, 10.0));
    let w = &one.work_path.as_ref().unwrap().subpaths[0].knots[0].anchor;
    assert_eq!((w.x, w.y), (5.0, 5.0));
    assert_eq!(one.notes[0].position, [20.0, 20.0]);
    assert_eq!(one.notes[0].popup, [20.0, 20.0, 60.0, 60.0]);
    assert_eq!(one.slices.list[0].rect, Rect::new(10, 10, 30, 30));
    assert_eq!(one.measurement.count_groups[0].points, vec![[25.0, 25.0]]);
}

/// #1531: a board 40×40 at (10, 10) holding a red square at (10..30)², the artboard active.
fn board_with_square(s: &mut Session) -> LayerId {
    add_square(s, Rect::new(10, 10, 30, 30), [1.0, 0.0, 0.0, 1.0]);
    let gid = LayerId(s.execute("layer.new.artboardFromLayers", json!({"name": "Board"})).unwrap()["layer"].as_u64().unwrap());
    s.execute("layer.artboard.set", json!({"width": 40, "height": 40})).unwrap();
    s.execute("layer.select", json!({"layer": gid.0})).unwrap();
    gid
}

fn red_at(s: &Session, x: i32, y: i32) -> bool {
    let px = photocraft_compose::render(doc(s), Rect::new(x, y, x + 1, y + 1)).px[0];
    px[0] > 0.99 && px[1] < 0.01 && px[3] > 0.99
}

fn content(s: &Session, id: LayerId) -> Rect {
    doc(s).layer(id).unwrap().surface().unwrap().content_bounds()
}

/// Board "A" at (10, 10, 50, 50) holding a red square at (10..30)², and an empty board "B" at
/// (200, 20, 240, 60), so B's origin is (190, 10) from A's.
fn two_boards(s: &mut Session) -> (LayerId, LayerId, LayerId) {
    let red = add_square(s, Rect::new(10, 10, 30, 30), [1.0, 0.0, 0.0, 1.0]);
    let a = LayerId(s.execute("layer.new.artboardFromLayers", json!({"name": "A"})).unwrap()["layer"].as_u64().unwrap());
    s.execute("layer.artboard.set", json!({"width": 40, "height": 40})).unwrap();
    let b = LayerId(s.execute("layer.new.artboard", json!({"rect": [200, 20, 40, 40], "name": "B"})).unwrap()["layer"].as_u64().unwrap());
    assert_eq!(doc(s).artboard_of(red), Some(a));
    (red, a, b)
}

/// Dragging a layer from one artboard onto another in the Layers panel (`layer.moveTo`) put it in
/// the other board's group but left it at its old canvas position, outside the board it now
/// belonged to, so the board clipped it away until it was moved by hand. The layer keeps its place
/// on its board instead: it shifts by the offset between the two boards' origins.
#[test]
fn moving_a_layer_to_another_artboard_keeps_its_place_on_the_board() {
    for depth in [8, 16, 32] {
        let mut s = session(depth);
        let (red, a, b) = two_boards(&mut s);
        let steps = s.active().unwrap().history.past_len();

        s.execute("layer.moveTo", json!({"layer": red.0, "target": b.0, "position": "into"})).unwrap();
        assert_eq!(doc(&s).artboard_of(red), Some(b), "{depth}");
        assert_eq!(content(&s, red), Rect::new(200, 20, 220, 40), "{depth}: same spot on board B");
        assert!(red_at(&s, 205, 25), "{depth}: shows on board B");
        assert!(!red_at(&s, 15, 15), "{depth}: and has left board A");
        assert_eq!(s.active().unwrap().history.past_len(), steps + 1, "{depth}: one undo step for the move and the shift");

        // Back again: the reverse offset.
        s.execute("layer.moveTo", json!({"layer": red.0, "target": a.0, "position": "into"})).unwrap();
        assert_eq!(doc(&s).artboard_of(red), Some(a), "{depth}");
        assert_eq!(content(&s, red), Rect::new(10, 10, 30, 30), "{depth}");
        assert!(red_at(&s, 15, 15), "{depth}");

        // Undo takes the layer and its shift back together.
        s.undo();
        assert_eq!(doc(&s).artboard_of(red), Some(b), "{depth}");
        assert_eq!(content(&s, red), Rect::new(200, 20, 220, 40), "{depth}");
    }
}

/// ⌥-dragging a layer onto another board: the copy lands in place on that board, the original stays.
#[test]
fn copying_a_layer_to_another_artboard_keeps_its_place_on_the_board() {
    let mut s = session(8);
    let (red, a, b) = two_boards(&mut s);
    let r = s.execute("layer.moveTo", json!({"layer": red.0, "target": b.0, "position": "into", "copy": true})).unwrap();
    let copy = LayerId(r["layer"].as_u64().unwrap());
    assert_eq!(doc(&s).artboard_of(copy), Some(b));
    assert_eq!(content(&s, copy), Rect::new(200, 20, 220, 40));
    assert_eq!(doc(&s).artboard_of(red), Some(a));
    assert_eq!(content(&s, red), Rect::new(10, 10, 30, 30), "the original stays put");
    assert!(red_at(&s, 15, 15) && red_at(&s, 205, 25));
}

/// Only a layer going from one board to another is shifted: one reordered inside its own board,
/// or taken out of every board, or put into one from outside, keeps its canvas position as before.
#[test]
fn only_a_move_between_two_artboards_shifts_the_layer() {
    let mut s = session(8);
    let (red, a, b) = two_boards(&mut s);
    // Out to the top level (above board B): no board on either side of the shift.
    s.execute("layer.moveTo", json!({"layer": red.0, "target": b.0, "position": "above"})).unwrap();
    assert_eq!(doc(&s).artboard_of(red), None);
    assert_eq!(content(&s, red), Rect::new(10, 10, 30, 30));
    // And in from outside any board: nothing says where it belongs on the board, so it stays.
    s.execute("layer.moveTo", json!({"layer": red.0, "target": b.0, "position": "into"})).unwrap();
    assert_eq!(doc(&s).artboard_of(red), Some(b));
    assert_eq!(content(&s, red), Rect::new(10, 10, 30, 30));
    // Dropped back on its own board's group: still the same board, so no shift.
    s.execute("layer.moveTo", json!({"layer": red.0, "target": b.0, "position": "into"})).unwrap();
    assert_eq!(content(&s, red), Rect::new(10, 10, 30, 30));
    // Moving a board beside another carries its own rect, as before.
    let before = doc(&s).layer(a).unwrap().artboard().unwrap().rect;
    s.execute("layer.moveTo", json!({"layer": a.0, "target": b.0, "position": "above"})).unwrap();
    assert_eq!(doc(&s).layer(a).unwrap().artboard().unwrap().rect, before);
}

/// A position-locked layer is not moved by a drag between boards (it still changes parent).
#[test]
fn a_position_locked_layer_keeps_its_canvas_position_between_artboards() {
    let mut s = session(8);
    let (red, _a, b) = two_boards(&mut s);
    s.execute("layer.select", json!({"layer": red.0})).unwrap();
    s.execute("layer.lockLayers", json!({"position": true})).unwrap();
    s.execute("layer.moveTo", json!({"layer": red.0, "target": b.0, "position": "into"})).unwrap();
    assert_eq!(doc(&s).artboard_of(red), Some(b));
    assert_eq!(content(&s, red), Rect::new(10, 10, 30, 30));
}

/// A layer whose position is locked only through the board it leaves (the lock is on the board,
/// not the layer) is not moved either: it was locked when the drag began (#10489 review).
#[test]
fn a_layer_locked_through_its_board_keeps_its_canvas_position_between_artboards() {
    let mut s = session(8);
    let (red, a, b) = two_boards(&mut s);
    s.execute("layer.select", json!({"layer": a.0})).unwrap();
    s.execute("layer.lockLayers", json!({"position": true})).unwrap();
    assert!(!doc(&s).layer(red).unwrap().locks.position, "the layer itself is unlocked");
    assert!(doc(&s).effective_locks(red).position, "but locked through its board");
    s.execute("layer.moveTo", json!({"layer": red.0, "target": b.0, "position": "into"})).unwrap();
    assert_eq!(doc(&s).artboard_of(red), Some(b));
    assert_eq!(content(&s, red), Rect::new(10, 10, 30, 30));
}

#[test]
fn duplicate_artboard_lands_beside_the_original_with_its_contents() {
    // #1531: the copy sat exactly on the original, so nothing visible happened.
    let mut s = session(8);
    let gid = board_with_square(&mut s);
    let size = doc(&s).size;
    let r = s.execute("layer.duplicate", json!({})).unwrap();
    let copy = r["layer"].as_u64().unwrap();
    assert_eq!(board_rect(&s, gid.0), Rect::new(10, 10, 50, 50), "the original stays");
    // Photoshop: right of the original with the artboard gap, the canvas growing to show it.
    assert_eq!(board_rect(&s, copy), Rect::new(150, 10, 190, 50));
    assert!(doc(&s).size.width >= 190, "{:?}", doc(&s).size);
    assert!(red_at(&s, 155, 15), "the copy's contents moved with it");
    assert!(red_at(&s, 15, 15), "the original's contents stay");
    assert_eq!(doc(&s).layer(LayerId(copy)).unwrap().name, "Board copy");
    // Again from the original: the spot beside it is taken, so the next free one.
    s.execute("layer.select", json!({"layer": gid.0})).unwrap();
    let copy2 = s.execute("layer.duplicate", json!({})).unwrap()["layer"].as_u64().unwrap();
    assert_eq!(board_rect(&s, copy2), Rect::new(290, 10, 330, 50));
    // One undo step each: the copy and the canvas growth go together.
    s.undo();
    s.undo();
    assert_eq!(doc(&s).artboards().len(), 1);
    assert_eq!(doc(&s).size, size);
    // `inPlace` (the Move tool's ⌥-drag) keeps the copy on the original.
    s.execute("layer.select", json!({"layer": gid.0})).unwrap();
    let copy3 = s.execute("layer.duplicate", json!({"inPlace": true})).unwrap()["layer"].as_u64().unwrap();
    assert_eq!(board_rect(&s, copy3), Rect::new(10, 10, 50, 50));
}

#[test]
fn duplicating_several_artboards_places_each_copy_in_a_free_spot() {
    let mut s = session(8);
    let a = board_with_square(&mut s);
    let b = s.execute("layer.new.artboard", json!({"rect": [10, 100, 40, 40]})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.select", json!({"layer": a.0})).unwrap();
    s.execute("layer.select", json!({"layer": b, "mode": "add"})).unwrap();
    let r = s.execute("layer.duplicate", json!({})).unwrap();
    assert_eq!(r["layers"].as_array().unwrap().len(), 2);
    let boards: Vec<Rect> = doc(&s).artboards().iter().map(|b| b.2.rect).collect();
    assert_eq!(boards.len(), 4);
    for (i, x) in boards.iter().enumerate() {
        for y in &boards[i + 1..] {
            assert!(x.intersect(y).is_empty(), "{x:?} overlaps {y:?}");
        }
    }
    let canvas = doc(&s).bounds();
    assert!(boards.iter().all(|r| r.intersect(&canvas) == *r), "{boards:?} in {canvas:?}");
    // One undo step.
    s.undo();
    assert_eq!(doc(&s).artboards().len(), 2);
}

#[test]
fn moving_an_artboard_past_the_canvas_grows_it() {
    // #1531: a board dragged right of the canvas was cut off at the old edge.
    let mut s = session(8);
    let gid = board_with_square(&mut s);
    s.execute("layer.translate", json!({"dx": 200, "dy": 60})).unwrap();
    assert_eq!(board_rect(&s, gid.0), Rect::new(210, 70, 250, 110));
    assert_eq!((doc(&s).size.width, doc(&s).size.height), (250, 110));
    assert!(red_at(&s, 215, 75));
    s.undo();
    assert_eq!((doc(&s).size.width, doc(&s).size.height), (100, 80));
}

#[test]
fn moving_an_artboard_past_the_canvas_keeps_its_shapes_whole() {
    // #2389: a shape's pixels are cut at the canvas; the board moved before the canvas grew,
    // so its shape rendered against the old edge and stayed missing or clipped.
    let shape_board = |s: &mut Session| {
        s.execute("file.new", json!({"width": 100, "height": 100, "background": "transparent"})).unwrap();
        let sh = s.execute("shape.create", json!({"kind": "rect", "rect": [10, 20, 30, 30], "fill": "#ff0000"})).unwrap()["layer"].as_u64().unwrap();
        s.execute("layer.new.artboardFromLayers", json!({})).unwrap();
        sh
    };
    for (cmd, p, size, red, not_red) in [
        ("layer.artboard.set", json!({"x": 120}), (150, 100), [(121, 21), (130, 30), (149, 49)], None),
        ("layer.translate", json!({"dx": 110, "dy": 0}), (150, 100), [(121, 21), (130, 30), (149, 49)], None),
        ("layer.artboard.set", json!({"y": 120}), (100, 150), [(11, 121), (20, 130), (39, 149)], None),
        // Partly past the edge: the whole shape, not just the part inside the old canvas.
        ("layer.artboard.set", json!({"x": 90}), (120, 100), [(91, 21), (95, 30), (110, 30)], Some((15, 30))),
    ] {
        let mut s = crate::session();
        let sh = shape_board(&mut s);
        s.execute(cmd, p.clone()).unwrap();
        assert_eq!((doc(&s).size.width, doc(&s).size.height), size, "{cmd} {p}");
        for (x, y) in red {
            assert!(red_at(&s, x, y), "{cmd} {p}: ({x}, {y})");
        }
        if let Some((x, y)) = not_red {
            assert!(!red_at(&s, x, y), "{cmd} {p}: ({x}, {y}) left behind");
        }
        let info = s.execute("shape.info", json!({"layer": sh})).unwrap();
        assert_eq!(info["bounds"], json!([red[0].0 - 1, red[0].1 - 1, 30, 30]), "{cmd} {p}");
        // One undo step back to the original board; redo brings the whole shape back.
        s.undo();
        assert_eq!((doc(&s).size.width, doc(&s).size.height), (100, 100));
        assert!(red_at(&s, 20, 30), "{cmd} {p}: undo");
        s.redo();
        assert_eq!((doc(&s).size.width, doc(&s).size.height), size);
        for (x, y) in red {
            assert!(red_at(&s, x, y), "{cmd} {p}: redo ({x}, {y})");
        }
    }
}

/// A type layer as a PSD import leaves it: Photoshop's rendering as the cache (deliberately not
/// what PhotoCraft would draw, a solid block, so a re-render shows) and Photoshop's `TySh`.
fn add_imported_type(s: &mut Session, block: Rect) -> LayerId {
    s.edit("type", |doc, active| {
        let mut t = photocraft_doc::TextLayer { text: "Hello!".into(), font_family: "No Such Font".into(), size_pt: 26.0, ..Default::default() };
        t.transform = photocraft_geom::Affine::translate(f64::from(block.x0), f64::from(block.y1));
        t.psd_raw = Some(std::sync::Arc::new(photocraft_text::psd::build_tysh(&t, 72.0, None).unwrap()));
        let fmt = doc.pixel_format();
        let mut cache = photocraft_raster::Surface::new(fmt);
        cache.fill_rect(block, &photocraft_raster::from_rgba(&fmt, [0.4, 0.2, 0.6, 1.0]));
        t.cache = Some(cache);
        let id = doc.insert_above(None, Layer::new("Hello!", LayerContent::Text(t)));
        *active = Some(id);
        Ok(id)
    })
    .unwrap()
}

fn type_layer(doc: &Document, id: LayerId) -> photocraft_doc::TextLayer {
    match &doc.layer(id).unwrap().content {
        LayerContent::Text(t) => t.clone(),
        other => panic!("not a type layer: {}", other.kind_name()),
    }
}

#[test]
fn artboard_export_keeps_imported_type_as_rendered() {
    for depth in [8, 16, 32] {
        let mut s = session(depth);
        let text = add_imported_type(&mut s, Rect::new(30, 20, 60, 30));
        s.execute("layer.new.artboard", json!({"rect": [20, 10, 50, 40]})).unwrap();
        let board = doc(&s).artboards()[0].0;
        s.edit("into board", |doc, _| {
            let l = doc.remove(text).unwrap();
            let Some(LayerContent::Group(g)) = doc.layer_mut(board).map(|b| &mut b.content) else { panic!("artboard group") };
            g.children.push(l);
            Ok(())
        })
        .unwrap();
        let one = artboard_document(doc(&s), board).unwrap().unwrap();
        let t = type_layer(&one, text);
        // The same pixels, moved to the board's origin: not re-rendered.
        let c = t.cache.as_ref().unwrap();
        assert_eq!(c.content_bounds(), Rect::new(10, 10, 40, 20), "depth {depth}");
        let px = photocraft_raster::to_rgba(&c.format(), &c.pixel(15, 15));
        assert!((px[0] - 0.4).abs() < 0.01 && (px[2] - 0.6).abs() < 0.01, "depth {depth}: {px:?}");
        let tysh = photocraft_text::psd::parse_tysh(t.psd_raw.as_deref().unwrap()).unwrap();
        assert_eq!((tysh.transform.m[4], tysh.transform.m[5]), (10.0, 20.0), "the PSD position moves with it");
    }
}

#[test]
fn moving_imported_type_shifts_it_without_re_rendering() {
    let mut s = session(8);
    let text = add_imported_type(&mut s, Rect::new(30, 20, 60, 30));
    let before = type_layer(doc(&s), text);
    s.execute("layer.translate", json!({"layer": text.0, "dx": 5, "dy": -3})).unwrap();
    let after = type_layer(doc(&s), text);
    assert_eq!(after.cache.as_ref().unwrap().content_bounds(), Rect::new(35, 17, 65, 27));
    assert_eq!(after.transform.m[4..], [35.0, 27.0]);
    let (old, new) = (before.psd_raw.unwrap(), after.psd_raw.unwrap());
    assert_eq!((&new[..34], &new[50..]), (&old[..34], &old[50..]), "only the TySh translation changes");
    s.undo();
    assert_eq!(type_layer(doc(&s), text).cache, before.cache);
    // Type with nothing rendered yet is rendered after the move, as before.
    s.edit("drop cache", |doc, _| {
        if let Some(LayerContent::Text(t)) = doc.layer_mut(text).map(|l| &mut l.content) {
            t.cache = None;
        }
        Ok(())
    })
    .unwrap();
    s.execute("layer.translate", json!({"layer": text.0, "dx": 1, "dy": 0})).unwrap();
    assert!(type_layer(doc(&s), text).cache.is_some());
}

#[test]
fn moving_an_artboard_left_of_or_above_the_origin_grows_the_canvas_there() {
    // Photoshop grows an artboard document in every direction; the canvas only grew right and
    // down, so a board moved past the origin stayed partly off-canvas. Now everything shifts
    // right/down (boards, contents, guides) and the canvas grows, in the move's undo step.
    for (cmd, p) in [("layer.translate", json!({"dx": -60, "dy": -30})), ("layer.artboard.set", json!({"x": -50, "y": -20}))] {
        let mut s = session(8);
        let gid = board_with_square(&mut s);
        let other = s.execute("layer.new.artboard", json!({"rect": [60, 10, 30, 30]})).unwrap()["layer"].as_u64().unwrap();
        s.edit("guide", |doc, _| {
            doc.guides.vertical.push(70.0);
            Ok(())
        })
        .unwrap();
        s.execute("layer.select", json!({"layer": gid.0})).unwrap();
        s.execute(cmd, p.clone()).unwrap();
        assert_eq!(board_rect(&s, gid.0), Rect::new(0, 0, 40, 40), "{cmd}");
        assert_eq!(board_rect(&s, other), Rect::new(110, 30, 140, 60), "{cmd}: the other board shifts too");
        assert_eq!((doc(&s).size.width, doc(&s).size.height), (150, 100), "{cmd}");
        assert_eq!(doc(&s).guides.vertical, vec![120.0], "{cmd}");
        assert!(red_at(&s, 0, 0) && red_at(&s, 19, 19) && !red_at(&s, 20, 20), "{cmd}: the contents moved with the board");
        // One undo step back.
        s.undo();
        assert_eq!(board_rect(&s, gid.0), Rect::new(10, 10, 50, 50), "{cmd}");
        assert_eq!(board_rect(&s, other), Rect::new(60, 10, 90, 40), "{cmd}");
        assert_eq!((doc(&s).size.width, doc(&s).size.height), (100, 80), "{cmd}");
        assert_eq!(doc(&s).guides.vertical, vec![70.0], "{cmd}");
    }
}

#[test]
fn add_beside_places_a_board_on_each_side_and_alt_duplicates_contents() {
    // #3033: the Artboard tool's "+" buttons. Board 40×40 at (10, 10) holding a red square.
    let mut s = session(8);
    let gid = board_with_square(&mut s);
    let r = s.execute("layer.artboard.addBeside", json!({"side": "right"})).unwrap();
    assert_eq!(r["rect"], json!([150, 10, 40, 40]), "same size, a gap to the right");
    assert!(!red_at(&s, 155, 15), "a plain \"+\" adds an empty board");
    let r = s.execute("layer.artboard.addBeside", json!({"layer": gid.0, "side": "bottom", "duplicate": true})).unwrap();
    assert_eq!(r["rect"], json!([10, 150, 40, 40]));
    assert!(red_at(&s, 15, 155), "⌥: the copy brings the contents");
    // Again on the right: that spot is taken, so the next free one.
    let r = s.execute("layer.artboard.addBeside", json!({"layer": gid.0})).unwrap();
    assert_eq!(r["rect"], json!([290, 10, 40, 40]));
    // Left of x = 10 is past the canvas origin: everything shifts right by 130 to make room.
    let before = doc(&s).size;
    let r = s.execute("layer.artboard.addBeside", json!({"layer": gid.0, "side": "left"})).unwrap();
    assert_eq!(r["rect"], json!([0, 10, 40, 40]));
    assert_eq!(board_rect(&s, gid.0), Rect::new(140, 10, 180, 50));
    assert!(red_at(&s, 145, 15), "the original's contents moved with the shift");
    assert_eq!(doc(&s).size.width, before.width + 130);
    // One undo step.
    s.undo();
    assert_eq!(board_rect(&s, gid.0), Rect::new(10, 10, 50, 50));
    assert_eq!(doc(&s).size, before);
    assert!(s.execute("layer.artboard.addBeside", json!({"side": "diagonal"})).is_err());
}

/// Adding a duplicated artboard beside another appends "copy" to its name only while the Layers panel option is on.
#[test]
fn add_beside_duplicate_honors_panel_copy_name_preference() {
    for add_copy in [false, true] {
        let mut s = session(8);
        let id = board_with_square(&mut s);
        let name = doc(&s).layer(id).unwrap().name.clone();
        s.edit_prefs(|prefs| {
            prefs.dialogs.insert("ui.layersPanelOptions".into(), json!({"addCopyToCopiedLayersAndGroups": add_copy}));
        });
        let before = doc(&s).clone();
        let result = s.execute("layer.artboard.addBeside", json!({"layer": id.0, "side": "bottom", "duplicate": true})).unwrap();
        let copy = LayerId(result["layer"].as_u64().unwrap());
        let expected = if add_copy { before.copy_name(&name) } else { name };
        assert_eq!(doc(&s).layer(copy).unwrap().name, expected);
        assert!(red_at(&s, 15, 155), "the copied artboard retains its contents");
        s.undo();
        assert_eq!(doc(&s), &before);
    }
}

/// #9086: File › New with Artboards makes one board over the canvas, its background the chosen
/// one, holding an empty Layer 1, and no Background layer.
#[test]
fn new_document_with_an_artboard() {
    for (background, want) in [
        ("white", ArtboardBackground::White),
        ("black", ArtboardBackground::Black),
        ("transparent", ArtboardBackground::Transparent),
        ("#336699", ArtboardBackground::Custom(Color::rgba(0x33 as f32 / 255.0, 0x66 as f32 / 255.0, 0x99 as f32 / 255.0, 1.0))),
    ] {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 120, "height": 90, "background": background, "artboard": true})).unwrap();
        let d = doc(&s);
        assert_eq!(d.layers.len(), 1, "{background}: only the board");
        let boards = d.artboards();
        let [(_, _, board)] = boards.as_slice() else { panic!("{background}: one artboard, got {}", boards.len()) };
        assert_eq!(board.rect, d.bounds());
        assert_eq!(board.background, want, "{background}");
        let LayerContent::Group(g) = &d.layers[0].content else { panic!("not a group") };
        assert_eq!(g.children.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(), ["Layer 1"]);
        assert!(!d.layers.iter().any(|l| d.is_background(l.id)), "{background}: no Background layer");
    }
    // Without the option nothing changes; a non-boolean is refused.
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 20, "height": 10, "artboard": false})).unwrap();
    assert!(doc(&s).artboards().is_empty());
    assert!(s.execute("file.new", json!({"artboard": "yes"})).is_err());
}

/// #9087: Artboard from Layers takes a size of the user's own, centred on the layers (#14568);
/// 0 or none keeps their bounds on that axis, and a negative size is refused.
#[test]
fn artboard_from_layers_takes_a_custom_size() {
    for (params, want) in
        [(json!({"width": 16, "height": 12}), [12, 14, 16, 12]), (json!({"width": 0, "height": 0}), [10, 10, 20, 20]), (json!({"width": 14}), [13, 10, 14, 20])]
    {
        let mut s = session(8);
        add_square(&mut s, Rect::new(10, 10, 30, 30), [1.0, 0.0, 0.0, 1.0]);
        let r = s.execute("layer.new.artboardFromLayers", params.clone()).unwrap();
        assert_eq!(r["rect"], json!(want), "{params}");
    }
    let mut s = session(8);
    add_square(&mut s, Rect::new(10, 10, 30, 30), [1.0, 0.0, 0.0, 1.0]);
    assert!(s.execute("layer.new.artboardFromLayers", json!({"width": -5})).is_err());
    // `int` rounds -0.4 to 0, which would otherwise keep the bounds.
    assert!(s.execute("layer.new.artboardFromLayers", json!({"height": -0.4})).is_err());
    assert!(doc(&s).artboards().is_empty(), "a refused size changes nothing");
    assert_eq!(s.execute("layer.new.artboardFromLayers", json!({"name": ""})).unwrap()["rect"], json!([10, 10, 20, 20]));
    assert_eq!(doc(&s).artboards()[0].1, "Artboard 1", "an empty name gives Artboard N");
}

/// The dialog's defaults (#9087): the selected layers' size and the board's name, as the command
/// makes it with no size; the canvas when the layers have no pixels.
#[test]
fn from_layers_defaults_are_the_selected_layers_size() {
    let mut s = session(8);
    add_square(&mut s, Rect::new(10, 10, 30, 40), [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(from_layers_defaults(&s), Some(("Artboard 1".to_string(), [20, 30])));
    s.execute("layer.new.artboardFromLayers", json!({})).unwrap();
    add_square(&mut s, Rect::new(50, 5, 60, 10), [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(from_layers_defaults(&s), Some(("Artboard 2".to_string(), [10, 5])));
    let mut s = session(8);
    s.execute("layer.new.layer", json!({})).unwrap();
    assert_eq!(from_layers_defaults(&s), Some(("Artboard 1".to_string(), [100, 80])), "an empty layer: the canvas");
    assert_eq!(from_layers_defaults(&crate::session()), None);
}

/// #10258: with the active layer on an artboard (the board, or a layer inside it), Select All
/// selects that board, as Photoshop does; with no artboard involved, the whole canvas.
#[test]
fn select_all_selects_the_active_artboard() {
    let mut s = session(8);
    let first = board_with_square(&mut s);
    let r = s.execute("layer.artboard.addBeside", json!({"layer": first.0, "side": "right"})).unwrap();
    let second = LayerId(r["layer"].as_u64().unwrap());
    let selected = |s: &Session, x: i32, y: i32| doc(s).selection.as_ref().map_or(0.0, |m| m.sample_channel(x, y, 0));
    let inner = doc(&s).layer(first).unwrap().children().and_then(|c| c.first()).map(|l| l.id).unwrap();
    for (layer, inside, outside) in [(second, (155, 15), (15, 15)), (first, (15, 15), (155, 15)), (inner, (15, 15), (155, 15))] {
        s.execute("layer.select", json!({"layer": layer.0, "mode": "replace"})).unwrap();
        s.execute("select.all", json!({})).unwrap();
        assert_eq!((selected(&s, inside.0, inside.1), selected(&s, outside.0, outside.1)), (1.0, 0.0), "{layer:?}");
        assert_eq!(selected(&s, 100, 15), 0.0, "{layer:?}: not the gap between the boards");
    }
    // A document without artboards selects its whole canvas.
    let mut plain = session(8);
    plain.execute("select.all", json!({})).unwrap();
    let (w, h) = (doc(&plain).size.width as i32, doc(&plain).size.height as i32);
    assert_eq!((selected(&plain, 0, 0), selected(&plain, w - 1, h - 1)), (1.0, 1.0));
}

/// A board the canvas cuts off selects only the part inside it; a board cropped away entirely
/// selects the canvas, never an empty selection that would block painting.
#[test]
fn select_all_clips_the_active_artboard_to_the_canvas() {
    let mut s = session(8);
    let first = board_with_square(&mut s);
    let r = s.execute("layer.artboard.addBeside", json!({"layer": first.0, "side": "right"})).unwrap();
    let second = LayerId(r["layer"].as_u64().unwrap());
    s.execute("image.canvasSize", json!({"width": 30, "height": 30, "anchor": "topLeft"})).unwrap();
    assert_eq!((doc(&s).size.width, doc(&s).size.height, board_rect(&s, first.0)), (30, 30, Rect::new(10, 10, 50, 50)));
    let selected = |s: &Session, x: i32, y: i32| doc(s).selection.as_ref().map_or(0.0, |m| m.sample_channel(x, y, 0));
    s.execute("layer.select", json!({"layer": first.0, "mode": "replace"})).unwrap();
    s.execute("select.all", json!({})).unwrap();
    assert_eq!((selected(&s, 29, 29), selected(&s, 5, 5), selected(&s, 30, 30)), (1.0, 0.0, 0.0), "the board, clipped");
    s.execute("layer.select", json!({"layer": second.0, "mode": "replace"})).unwrap();
    s.execute("select.all", json!({})).unwrap();
    assert_eq!((selected(&s, 0, 0), selected(&s, 29, 29)), (1.0, 1.0), "a board off the canvas selects the canvas");
}

/// #10258 review: an artboard is a top-level group, so there are no nested boards to choose
/// between — and a group carrying artboard data *inside* a board (a PSD can hold one; the
/// commands never make one) changes nothing: `Document::artboard_of` names the top-level board,
/// which is the one Select All takes.
#[test]
fn select_all_takes_the_top_level_board_even_with_a_board_inside_one() {
    let mut s = session(8);
    let board = board_with_square(&mut s);
    let child = doc(&s).layer(board).and_then(|l| l.children()).and_then(|c| c.first()).map(|l| l.id).expect("the board holds the square");
    s.execute("layer.select", json!({"layer": child.0, "mode": "replace"})).unwrap();
    let inner = LayerId(s.execute("layer.groupLayers", json!({})).unwrap()["layer"].as_u64().unwrap());
    // Give that inner group a board's own rect: a smaller one, well inside the outer board.
    s.edit("nest", |doc, _| {
        let g = doc.layer_mut(inner).ok_or(EngineError::NoLayer(inner))?;
        if let photocraft_doc::LayerContent::Group(grp) = &mut g.content {
            grp.artboard = Some(photocraft_doc::Artboard { rect: Rect::new(14, 14, 22, 22), background: Default::default(), preset: String::new() });
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(doc(&s).artboard_of(inner), Some(board), "the top-level board, not the nested one");
    let selected = |s: &Session, x: i32, y: i32| doc(s).selection.as_ref().map_or(0.0, |m| m.sample_channel(x, y, 0));
    s.execute("layer.select", json!({"layer": inner.0, "mode": "replace"})).unwrap();
    s.execute("select.all", json!({})).unwrap();
    // The whole 40x40 board at (10, 10), not the inner 8x8 rect.
    assert_eq!((selected(&s, 12, 12), selected(&s, 45, 45)), (1.0, 1.0), "the outer board is selected whole");
    assert_eq!(selected(&s, 5, 5), 0.0, "and nothing outside it");
    // CodeRabbit on #10306: so does the square inside the nested group.
    s.execute("select.deselect", json!({})).unwrap();
    s.execute("layer.select", json!({"layer": child.0, "mode": "replace"})).unwrap();
    s.execute("select.all", json!({})).unwrap();
    assert_eq!((selected(&s, 12, 12), selected(&s, 45, 45), selected(&s, 5, 5)), (1.0, 1.0, 0.0), "the square in the nested group takes the outer board");
}

/// Board "A" at (10, 10, 50, 50) holding a red square at (10..30)², and an empty board "B" at
/// (200, 20, 240, 60).
fn nest_boards(s: &mut Session) -> (LayerId, LayerId, LayerId) {
    let red = add_square(s, Rect::new(10, 10, 30, 30), [1.0, 0.0, 0.0, 1.0]);
    let a = LayerId(s.execute("layer.new.artboardFromLayers", json!({"name": "A"})).unwrap()["layer"].as_u64().unwrap());
    s.execute("layer.artboard.set", json!({"width": 40, "height": 40})).unwrap();
    let b = LayerId(s.execute("layer.new.artboard", json!({"rect": [200, 20, 40, 40], "name": "B"})).unwrap()["layer"].as_u64().unwrap());
    assert_eq!(doc(s).artboard_of(red), Some(a));
    (red, a, b)
}

/// The ids of a board's children, bottom to top.
fn children(s: &Session, board: LayerId) -> Vec<LayerId> {
    doc(s).layer(board).unwrap().children().unwrap().iter().map(|l| l.id).collect()
}

/// Auto-nesting (Photoshop's Move tool): a layer dragged onto another artboard joins it, on top of
/// its stack, instead of staying in its old board and being clipped away; dragged onto the
/// pasteboard, it leaves for the top level, on top of the stack (#18151). One step for Undo.
#[test]
fn a_layer_moved_onto_another_artboard_joins_it() {
    for depth in [8, 16, 32] {
        let mut s = session(depth);
        let (red, a, b) = nest_boards(&mut s);
        let steps = s.active().unwrap().history.past_len();
        let r = s.execute("layer.translate", json!({"layer": red.0, "dx": 190, "dy": 10, "nest": true})).unwrap();
        assert_eq!(r, json!({"nested": [red.0]}), "{depth}");
        assert_eq!(doc(&s).artboard_of(red), Some(b), "{depth}");
        assert_eq!(children(&s, b).last(), Some(&red), "{depth}: on top of the board's stack");
        assert!(red_at(&s, 205, 25), "{depth}: shows on board B");
        assert_eq!(s.active().unwrap().history.past_len(), steps + 1, "{depth}: one step");

        // Off every board: to the top level, above every other top-level layer.
        s.execute("layer.translate", json!({"layer": red.0, "dx": -100, "dy": 0, "nest": true})).unwrap();
        assert_eq!(doc(&s).artboard_of(red), None, "{depth}");
        assert_eq!(doc(&s).layers.last().map(|l| l.id), Some(red), "{depth}: on top of the stack");
        assert!(red_at(&s, 105, 25), "{depth}: shows over the pasteboard");

        // Undo takes the move and the change of board back together.
        s.undo();
        assert_eq!(doc(&s).artboard_of(red), Some(b), "{depth}");
        s.undo();
        assert_eq!(doc(&s).artboard_of(red), Some(a), "{depth}");
        assert!(red_at(&s, 15, 15), "{depth}");
    }
}

/// Only the Move tool nests (it passes `nest`): a nudge or a script's `layer.translate` moves the
/// layer and leaves it where it is in the stack, as before.
#[test]
fn translate_without_nest_leaves_the_layer_in_its_board() {
    let mut s = session(8);
    let (red, a, _b) = nest_boards(&mut s);
    let r = s.execute("layer.translate", json!({"layer": red.0, "dx": 190, "dy": 10})).unwrap();
    assert_eq!(r, Value::Null);
    assert_eq!(doc(&s).artboard_of(red), Some(a));
    assert!(s.execute("layer.translate", json!({"layer": red.0, "dx": 1, "nest": "yes"})).is_err(), "nest must be a boolean");
}

/// A layer that stays on its board, or moves between spots off every board, doesn't change parent;
/// a loose layer dragged onto a board joins it.
#[test]
fn nesting_changes_parent_only_when_the_board_changes() {
    let mut s = session(8);
    let (red, a, b) = nest_boards(&mut s);
    let r = s.execute("layer.translate", json!({"layer": red.0, "dx": 5, "dy": 5, "nest": true})).unwrap();
    assert_eq!(r, Value::Null, "still on board A");
    assert_eq!(doc(&s).artboard_of(red), Some(a));
    // Out to the pasteboard, then along it: no board either side.
    s.execute("layer.translate", json!({"layer": red.0, "dx": 80, "dy": 0, "nest": true})).unwrap();
    assert_eq!(doc(&s).artboard_of(red), None);
    assert_eq!(s.execute("layer.translate", json!({"layer": red.0, "dx": 10, "dy": 0, "nest": true})).unwrap(), Value::Null);
    // And onto board B from outside any board.
    s.execute("layer.translate", json!({"layer": red.0, "dx": 95, "dy": 10, "nest": true})).unwrap();
    assert_eq!(doc(&s).artboard_of(red), Some(b));
    // Moving a board itself never nests it.
    assert_eq!(s.execute("layer.translate", json!({"layer": a.0, "dx": 190, "dy": 60, "nest": true})).unwrap(), Value::Null);
    assert!(doc(&s).layers.iter().any(|l| l.id == a), "board A stays at the top level");
}

/// Lock › Prevent Auto-Nesting on the layer keeps it where it is; a board with the lock takes nothing
/// in, so a layer dragged off its own board onto it goes to the top level (#18156).
#[test]
fn prevent_auto_nesting_keeps_the_layer_in_its_board() {
    let mut s = session(8);
    let (red, a, b) = nest_boards(&mut s);
    s.execute("layer.select", json!({"layer": red.0})).unwrap();
    s.execute("layer.lockLayers", json!({"artboard": true})).unwrap();
    s.execute("layer.translate", json!({"layer": red.0, "dx": 190, "dy": 10, "nest": true})).unwrap();
    assert_eq!(doc(&s).artboard_of(red), Some(a), "locked layer");
    s.execute("layer.lockLayers", json!({"artboard": false})).unwrap();
    s.execute("layer.select", json!({"layer": b.0})).unwrap();
    s.execute("layer.lockLayers", json!({"artboard": true})).unwrap();
    s.execute("layer.translate", json!({"layer": red.0, "dx": 0, "dy": 1, "nest": true})).unwrap();
    assert_eq!(doc(&s).artboard_of(red), None, "locked board takes nothing in: the top level");
}

/// Several layers dragged onto a board together keep their order there.
#[test]
fn layers_moved_together_keep_their_order_on_the_new_board() {
    let mut s = session(8);
    let (red, a, b) = nest_boards(&mut s);
    s.execute("layer.select", json!({"layer": red.0})).unwrap();
    let blue = add_square(&mut s, Rect::new(12, 12, 28, 28), [0.0, 0.0, 1.0, 1.0]);
    s.execute("layer.moveTo", json!({"layer": blue.0, "target": a.0, "position": "into"})).unwrap();
    assert_eq!(children(&s, a), vec![red, blue]);
    s.execute("layer.select", json!({"layer": red.0})).unwrap();
    s.execute("layer.select", json!({"layer": blue.0, "mode": "add"})).unwrap();
    let r = s.execute("layer.translate", json!({"dx": 190, "dy": 10, "nest": true})).unwrap();
    assert_eq!(r["nested"].as_array().unwrap().len(), 2);
    assert_eq!(children(&s, b), vec![red, blue], "same order, blue still above red");
    assert!(children(&s, a).is_empty());
}

/// A square `r` of `rgba` on top of `board`'s stack, clipped to the layer below it.
fn clipped_square(s: &mut Session, board: LayerId, r: Rect, rgba: [f32; 4]) -> LayerId {
    let id = add_square(s, r, rgba);
    s.execute("layer.moveTo", json!({"layer": id.0, "target": board.0, "position": "into"})).unwrap();
    s.execute("layer.setProps", json!({"layer": id.0, "clipped": true})).unwrap();
    id
}

fn clipped(s: &Session, id: LayerId) -> bool {
    doc(s).layer(id).unwrap().clipped
}

fn green_at(s: &Session, x: i32, y: i32) -> bool {
    let px = photocraft_compose::render(doc(s), Rect::new(x, y, x + 1, y + 1)).px[0];
    px[0] < 0.01 && px[1] > 0.99 && px[3] > 0.99
}

/// A clipping group moves between boards as one (#10512 follow-up): the base dragged onto board B
/// takes the layers clipped to it along, in order, directly above it and still clipped. Left on
/// board A, they were released and covered the whole board. One step for Undo.
#[test]
fn a_clipping_base_moved_onto_another_artboard_takes_its_clipped_layers() {
    for depth in [8, 16, 32] {
        let mut s = session(depth);
        let (red, a, b) = nest_boards(&mut s);
        // Two green layers covering board A, clipped to the red square.
        let c1 = clipped_square(&mut s, a, Rect::new(10, 10, 50, 50), [0.0, 1.0, 0.0, 1.0]);
        let c2 = clipped_square(&mut s, a, Rect::new(10, 10, 50, 50), [0.0, 1.0, 0.0, 1.0]);
        assert_eq!(children(&s, a), vec![red, c1, c2], "{depth}");
        assert!(green_at(&s, 15, 15) && !green_at(&s, 40, 40), "{depth}: green only over red");
        let steps = s.active().unwrap().history.past_len();
        let r = s.execute("layer.translate", json!({"layer": red.0, "dx": 190, "dy": 10, "nest": true})).unwrap();
        assert_eq!(r, json!({"nested": [red.0, c1.0, c2.0]}), "{depth}");
        assert_eq!(children(&s, b), vec![red, c1, c2], "{depth}: directly above their base, in order");
        assert!(children(&s, a).is_empty(), "{depth}");
        assert!(!clipped(&s, red) && clipped(&s, c1) && clipped(&s, c2), "{depth}: still clipped");
        assert!(!green_at(&s, 40, 40), "{depth}: board A isn't covered");
        assert!(red_at(&s, 205, 25), "{depth}: the green, left at A's spot, isn't over red on B");
        assert_eq!(s.active().unwrap().history.past_len(), steps + 1, "{depth}: one step");

        s.undo();
        assert_eq!(children(&s, a), vec![red, c1, c2], "{depth}");
        assert!(clipped(&s, c1) && clipped(&s, c2), "{depth}");
        assert!(green_at(&s, 15, 15), "{depth}");
    }
}

/// A clipped layer goes where its base goes (#10512 follow-up). Dragged off its board on its own,
/// it stays on it, clipped: it shows only over its base, which hasn't moved, as Photoshop's
/// clipping masks keep a clipped layer with its base. Dragged together with its base, it follows
/// the base, as when the base is dragged alone.
#[test]
fn a_clipped_layer_goes_where_its_base_goes() {
    let mut s = session(8);
    let (red, a, b) = nest_boards(&mut s);
    let c = clipped_square(&mut s, a, Rect::new(10, 10, 30, 30), [0.0, 1.0, 0.0, 1.0]);
    let r = s.execute("layer.translate", json!({"layer": c.0, "dx": 190, "dy": 10, "nest": true})).unwrap();
    assert_eq!(r, Value::Null, "nothing changes board");
    assert_eq!(children(&s, a), vec![red, c]);
    assert!(clipped(&s, c));
    // Moved back over its base; then both are dragged onto board B together.
    s.execute("layer.translate", json!({"layer": c.0, "dx": -190, "dy": -10})).unwrap();
    s.execute("layer.select", json!({"layer": red.0})).unwrap();
    s.execute("layer.select", json!({"layer": c.0, "mode": "add"})).unwrap();
    let r = s.execute("layer.translate", json!({"dx": 190, "dy": 10, "nest": true})).unwrap();
    assert_eq!(r, json!({"nested": [red.0, c.0]}));
    assert_eq!(children(&s, b), vec![red, c]);
    assert!(clipped(&s, c));
    assert!(green_at(&s, 205, 25), "the clipped layer still shows over its base");
}

/// When any layer of a clipping group can't change board (Prevent Auto-Nesting on a clipped
/// layer here), the whole group stays where it is, clipped, rather than splitting.
#[test]
fn a_clipping_group_with_a_locked_layer_stays_whole() {
    let mut s = session(8);
    let (red, a, _b) = nest_boards(&mut s);
    let c = clipped_square(&mut s, a, Rect::new(10, 10, 30, 30), [0.0, 1.0, 0.0, 1.0]);
    s.execute("layer.select", json!({"layer": c.0})).unwrap();
    s.execute("layer.lockLayers", json!({"artboard": true})).unwrap();
    let r = s.execute("layer.translate", json!({"layer": red.0, "dx": 190, "dy": 10, "nest": true})).unwrap();
    assert_eq!(r, Value::Null);
    assert_eq!(children(&s, a), vec![red, c]);
    assert!(clipped(&s, c));
}

/// Where `id`'s pixels are. Its own name: main's tests (#10489) already have a `content`.
fn pixel_bounds(s: &Session, id: LayerId) -> Rect {
    doc(s).layer(id).unwrap().surface().unwrap().content_bounds()
}

/// The board a dragged layer joins is the one under the true middle of its bounds (#10512
/// review): boards L (20..30) and R (30..40) meet at x = 30, and a layer dropped at 29..31 is
/// centred at 30, on R. Halving each edge first put it at 29, on L, where it was clipped.
#[test]
fn a_layer_straddling_two_boards_joins_the_one_under_its_middle() {
    let mut s = session(8);
    let l = LayerId(s.execute("layer.new.artboard", json!({"rect": [20, 0, 10, 20], "name": "L"})).unwrap()["layer"].as_u64().unwrap());
    let r = LayerId(s.execute("layer.new.artboard", json!({"rect": [30, 0, 10, 20], "name": "R"})).unwrap()["layer"].as_u64().unwrap());
    // A loose 2-pixel-wide layer at 49..51, off both boards.
    let id = add_square(&mut s, Rect::new(49, 5, 51, 10), [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(doc(&s).artboard_of(id), None);
    s.execute("layer.translate", json!({"layer": id.0, "dx": -20, "dy": 0, "nest": true})).unwrap();
    assert_eq!(pixel_bounds(&s, id), Rect::new(29, 5, 31, 10));
    assert_eq!(doc(&s).artboard_of(id), Some(r), "its middle, x = 30, is on R");
    assert_ne!(doc(&s).artboard_of(id), Some(l));
}

/// Negative coordinates round down too (#10512 review): a layer dropped at -4..3 is centred at
/// -0.5, left of a board starting at x = 0, so it stays off the board. Truncating toward zero put
/// its middle at 0, inside the board.
#[test]
fn a_layer_a_tenth_on_a_board_at_negative_coordinates_stays_off_it() {
    let mut s = session(8);
    let b = LayerId(s.execute("layer.new.artboard", json!({"rect": [0, 0, 20, 20], "name": "B"})).unwrap()["layer"].as_u64().unwrap());
    let id = add_square(&mut s, Rect::new(-24, 5, -14, 10), [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(doc(&s).artboard_of(id), None);
    s.execute("layer.translate", json!({"layer": id.0, "dx": 15, "dy": 0, "nest": true})).unwrap();
    assert_eq!(pixel_bounds(&s, id), Rect::new(-9, 5, 1, 10));
    assert_eq!(doc(&s).artboard_of(id), None, "1 of 10 columns on B is not more than a tenth");
    // One pixel further right (-8..2) puts two tenths on the board, its centre still left of it (#18152).
    s.execute("layer.translate", json!({"layer": id.0, "dx": 1, "dy": 0, "nest": true})).unwrap();
    assert_eq!(doc(&s).artboard_of(id), Some(b));
}

#[test]
fn artboard_edit_accepts_rect_and_individual_geometry() {
    let mut s = session(8);
    let artboard = s.execute("layer.new.artboard", json!({"rect": [0, 0, 50, 50]})).unwrap();
    let id = LayerId(artboard["layer"].as_u64().unwrap());

    // The canvas resize sends a rect without moving contents.
    let resized = s.execute("layer.artboard.set", json!({"layer": id.0, "rect": [0, 0, 60, 55], "moveContents": false})).unwrap();
    assert_eq!(resized["rect"], json!([0, 0, 60, 55]));
    assert_eq!(doc(&s).layer(id).unwrap().artboard().unwrap().rect, Rect::from_xywh(0, 0, 60, 55));

    let edited = s.execute("layer.artboard.set", json!({"layer": id.0, "x": 10, "y": 15, "width": 70, "height": 60})).unwrap();
    assert_eq!(edited["rect"], json!([10, 15, 70, 60]));
    assert_eq!(doc(&s).layer(id).unwrap().artboard().unwrap().rect, Rect::from_xywh(10, 15, 70, 60));

    let resized = s.execute("layer.artboard.set", json!({"layer": id.0, "rect": [10, 15, 65, 60], "width": 20})).unwrap();
    assert_eq!(resized["rect"], json!([10, 15, 65, 60]), "rect takes precedence over width");
}

#[test]
fn artboard_edit_rejects_typos_and_keeps_imported_background_actions() {
    let mut s = session(8);
    let artboard = s.execute("layer.new.artboard", json!({"rect": [0, 0, 50, 50], "name": "Board A"})).unwrap();
    let id = LayerId(artboard["layer"].as_u64().unwrap());
    let before = doc(&s).layer(id).unwrap().artboard().unwrap();
    let original_rect = before.rect;
    let original_background = before.background;
    let history = s.active().unwrap().history.entries().len();

    let err = s.execute("layer.artboard.set", json!({"layer": id.0, "name": "Renamed", "widht": 100})).unwrap_err().to_string();
    assert!(err.contains("unknown parameter `widht`"), "{err}");
    assert_eq!(doc(&s).layer(id).unwrap().name, "Board A");
    assert_eq!(s.active().unwrap().history.entries().len(), history);

    s.execute(
        "layer.artboard.set",
        json!({
            "background": "custom", "color": [0.25, 0.5, 0.75], "recordedColor": [63.75, 127.5, 191.25],
            "recordedPreset": "", "recordedRect": [2, 2, 6, 6], "guideIDs": [], "changeSizes": 8, "changeBackground": 1
        }),
    )
    .unwrap();
    let after = doc(&s).layer(id).unwrap().artboard().unwrap();
    assert_eq!(after.rect, original_rect);
    assert_ne!(after.background, original_background);
    assert_eq!(s.active().unwrap().history.entries().len(), history + 1);
}

#[test]
fn a_layers_array_sets_every_listed_boards_background_in_one_step() {
    let mut s = session(8);
    let a = LayerId(s.execute("layer.new.artboard", json!({"rect": [0, 0, 50, 50]})).unwrap()["layer"].as_u64().unwrap());
    let b = LayerId(s.execute("layer.new.artboard", json!({"rect": [200, 0, 50, 50]})).unwrap()["layer"].as_u64().unwrap());
    let steps = s.active().unwrap().history.entries().len();
    s.execute("layer.artboard.set", json!({"layers": [a.0, b.0], "background": "black"})).unwrap();
    let entries = s.active().unwrap().history.entries();
    assert_eq!(entries.len(), steps + 1);
    assert_eq!(entries.last().map(String::as_str), Some("Edit Artboards"));
    for id in [a, b] {
        assert_eq!(doc(&s).layer(id).and_then(Layer::artboard).unwrap().background, ArtboardBackground::Black);
    }
    s.execute("layer.artboard.set", json!({"layers": [a.0], "background": "custom", "color": "#ff0000"})).unwrap();
    assert_eq!(s.active().unwrap().history.entries().last().map(String::as_str), Some("Edit Artboard"));
    // Undo is one step; errors change nothing.
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(doc(&s).layer(a).and_then(Layer::artboard).unwrap().background, ArtboardBackground::Black);
    let n = s.active().unwrap().history.entries().len();
    assert!(s.execute("layer.artboard.set", json!({"layers": [a.0, 9999], "background": "white"})).is_err());
    assert!(s.execute("layer.artboard.set", json!({"layers": [], "background": "white"})).is_err());
    assert!(s.execute("layer.artboard.set", json!({"layers": [a.0]})).is_err());
    assert_eq!(s.active().unwrap().history.entries().len(), n);
}

#[test]
fn new_layers_made_with_an_artboard_selected_go_inside_it() {
    // Photoshop 26.2: with an artboard itself selected, New Layer, fill layers and adjustment
    // layers land on top of that board's contents.
    let mut s = session(8);
    s.execute("layer.new.artboard", json!({"x": 0, "y": 0, "width": 50, "height": 50, "name": "Board A"})).unwrap();
    let b = s.execute("layer.new.artboard", json!({"x": 60, "y": 0, "width": 40, "height": 50, "name": "Board B"})).unwrap();
    let board = LayerId(b["layer"].as_u64().unwrap());
    for (cmd, p) in new_layer_commands() {
        s.execute("layer.select", json!({"name": "Board B"})).unwrap();
        let id = LayerId(s.execute(cmd, p).unwrap()["layer"].as_u64().unwrap());
        let kids = doc(&s).layer(board).and_then(Layer::children).unwrap();
        assert_eq!(kids.last().map(|l| l.id), Some(id), "{cmd} lands on top of the selected board's contents");
    }
    assert_eq!(doc(&s).layer(board).and_then(Layer::children).map(<[Layer]>::len), Some(5));
}

/// The five commands `new_layers_made_with_an_artboard_selected_go_inside_it` checks.
fn new_layer_commands() -> [(&'static str, serde_json::Value); 5] {
    [
        ("layer.new.layer", json!({})),
        ("layer.newFillLayer.solidColor", json!({"color": "#c82828"})),
        ("layer.newFillLayer.gradient", json!({})),
        ("gradient.fill.create", json!({"from": [0, 0], "to": [100, 0]})),
        ("layer.newAdjustmentLayer.invert", json!({})),
    ]
}

#[test]
fn new_layers_made_with_a_layer_in_an_artboard_selected_go_directly_above_it() {
    // #9311 review: with a layer inside a board selected (not the board), a new layer goes
    // directly above that layer, inside the board, not on top of the board's contents.
    let mut s = session(8);
    s.execute("layer.new.artboard", json!({"x": 0, "y": 0, "width": 50, "height": 50, "name": "Board A"})).unwrap();
    let b = s.execute("layer.new.artboard", json!({"x": 60, "y": 0, "width": 40, "height": 50, "name": "Board B"})).unwrap();
    let board = LayerId(b["layer"].as_u64().unwrap());
    let mut inside = Vec::new();
    for name in ["low", "high"] {
        s.execute("layer.select", json!({"name": "Board B"})).unwrap();
        inside.push(LayerId(s.execute("layer.new.layer", json!({"name": name})).unwrap()["layer"].as_u64().unwrap()));
    }
    let (low, high) = (inside[0], inside[1]);
    let board_path = doc(&s).path_of(board).unwrap();
    for (cmd, p) in new_layer_commands() {
        s.execute("layer.select", json!({"name": "low"})).unwrap();
        let id = LayerId(s.execute(cmd, p).unwrap()["layer"].as_u64().unwrap());
        let mut above_low = doc(&s).path_of(low).unwrap();
        *above_low.last_mut().unwrap() += 1;
        assert_eq!(doc(&s).path_of(id), Some(above_low), "{cmd} lands directly above the selected layer");
        assert_eq!(doc(&s).path_of(id).map(|p| p[..p.len() - 1].to_vec()), Some(board_path.clone()), "{cmd} stays in the board");
        let kids = doc(&s).layer(board).and_then(Layer::children).unwrap();
        assert_eq!(kids.last().map(|l| l.id), Some(high), "{cmd} doesn't go on top of the board's contents");
    }
    assert_eq!(doc(&s).layer(board).and_then(Layer::children).map(<[Layer]>::len), Some(7));
}

#[test]
fn new_layers_made_with_a_top_level_layer_selected_stay_at_the_top_level() {
    // #9311 review: with no artboard selected (a top-level layer outside every board), a new
    // layer goes directly above that layer at the top level, in no board.
    let mut s = session(8);
    s.execute("layer.new.artboard", json!({"x": 0, "y": 0, "width": 50, "height": 50, "name": "Board A"})).unwrap();
    s.execute("layer.new.artboard", json!({"x": 60, "y": 0, "width": 40, "height": 50, "name": "Board B"})).unwrap();
    let loose = add_square(&mut s, Rect::new(52, 10, 58, 20), [0.0, 0.0, 1.0, 1.0]);
    let name = doc(&s).layer(loose).unwrap().name.clone();
    let boards: Vec<usize> = doc(&s).artboards().iter().map(|(b, ..)| doc(&s).layer(*b).and_then(Layer::children).map_or(0, <[Layer]>::len)).collect();
    for (cmd, p) in new_layer_commands() {
        s.execute("layer.select", json!({"name": name})).unwrap();
        let id = LayerId(s.execute(cmd, p).unwrap()["layer"].as_u64().unwrap());
        let loose_at = doc(&s).path_of(loose).unwrap();
        assert_eq!(loose_at.len(), 1, "the selected layer is at the top level");
        assert_eq!(doc(&s).path_of(id), Some(vec![loose_at[0] + 1]), "{cmd} lands directly above the selected layer, at the top level");
        assert_eq!(doc(&s).artboard_of(id), None, "{cmd} goes in no board");
    }
    let after: Vec<usize> = doc(&s).artboards().iter().map(|(b, ..)| doc(&s).layer(*b).and_then(Layer::children).map_or(0, <[Layer]>::len)).collect();
    assert_eq!(after, boards, "no board gained a layer");
}
