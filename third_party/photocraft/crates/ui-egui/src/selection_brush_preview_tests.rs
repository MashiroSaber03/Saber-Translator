//! #20340: while a Selection Brush stroke is dragged, the canvas shows the selection the stroke will
//! commit (old selection and stroke so far, Add or Subtract, the tool's size, hardness and opacity),
//! release changes nothing it showed, each new segment redraws only near itself, and the preview
//! follows undo and canvas changes and never outlives its stroke.

use craft::ui::canvas::{PixelRect, RasterSource};
use egui::{Color32, ColorImage, Modifiers};
use photocraft_geom::Rect;
use serde_json::json;

use super::{live, tint_pixels};
use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, testing, tool_event};
use crate::state::{SelectionOverlayColor, Tool};

/// A `w` x `h` document with the Selection Brush picked and a `size` px brush of `hardness` (0..1)
/// and `opacity` (0..1).
fn app(w: u32, h: u32, size: f32, hardness: f32, opacity: f32) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": w, "height": h, "background": "white"})).unwrap();
    app.ui.tool = Tool::SelectionBrush;
    crate::paint_mouse::sync_tool_brush(&mut app);
    app.run("tools.setBrush", json!({"brush": {"size": size, "hardness": hardness, "opacity": opacity}})).unwrap();
    app.sync_views();
    app
}

fn doc_id(app: &PhotocraftApp) -> photocraft_doc::DocId {
    app.session.active().unwrap().doc.id
}

/// What the preview's display reads over the whole document at `factor` (1: 100 %, 4: 25 %).
fn preview_image(app: &PhotocraftApp, factor: u32) -> Vec<Color32> {
    let preview = live(app, doc_id(app)).expect("a preview while dragging");
    let source = preview.source(SelectionOverlayColor::Magenta);
    let size = source.size();
    let mut out = ColorImage::filled([size.width.div_ceil(factor) as usize, size.height.div_ceil(factor) as usize], Color32::TRANSPARENT);
    source.read(PixelRect::new(0, 0, size.width as i32, size.height as i32), factor, &mut out);
    out.pixels
}

/// The same display read of the document's committed selection.
fn committed_image(app: &PhotocraftApp, factor: u32) -> Vec<Color32> {
    let st = app.session.active().unwrap();
    let empty = photocraft_raster::Surface::new(photocraft_color::PixelFormat::GRAY8);
    let sel = st.doc.selection.as_ref().map_or(empty, |s| s.convert(photocraft_color::PixelFormat::GRAY8));
    tint_pixels(&sel, Rect::new(0, 0, st.doc.size.width as i32, st.doc.size.height as i32), factor, SelectionOverlayColor::Magenta.rgb())
}

fn down(app: &mut PhotocraftApp, p: (f64, f64), mods: Modifiers) {
    tool_event(app, ToolEvent::Down { x: p.0, y: p.1, pressure: 1.0 }, mods);
}

fn move_to(app: &mut PhotocraftApp, p: (f64, f64), mods: Modifiers) {
    tool_event(app, ToolEvent::Move { x: p.0, y: p.1, pressure: 1.0 }, mods);
}

fn up(app: &mut PhotocraftApp, p: (f64, f64), mods: Modifiers) {
    tool_event(app, ToolEvent::Up { x: p.0, y: p.1 }, mods);
    app.sync_views();
}

#[test]
fn during_the_drag_the_canvas_shows_the_selection_the_release_commits() {
    let path = [(150.0, 300.0), (300.0, 180.0), (450.0, 420.0), (620.0, 300.0)];
    // Every segment leaves the rectangle, so each changes the selection in both modes.
    for subtract in [false, true] {
        for hardness in [0.0, 1.0] {
            let what = format!("subtract {subtract}, hardness {hardness}");
            let mut app = app(800, 600, 90.0, hardness, 0.65);
            // A selection the stroke adds to or cuts into.
            app.run("select.rect", json!({"x": 200, "y": 200, "width": 300, "height": 200})).unwrap();
            // Subtract from Alt at the press, and from the options bar's Subtract button.
            let by_bar = subtract && hardness == 1.0;
            app.ui.tool_options.selection_brush_subtract = by_bar;
            let mods = if subtract && !by_bar { Modifiers::ALT } else { Modifiers::NONE };
            let steps = app.session.active().unwrap().history.past_len();
            down(&mut app, path[0], mods);
            let mut before = None;
            for &p in &path[1..] {
                move_to(&mut app, p, mods);
                let now = preview_image(&app, 1);
                assert_ne!(Some(&now), before.as_ref(), "{what}: each segment grows what is shown");
                before = Some(now);
            }
            assert_eq!(app.session.active().unwrap().history.past_len(), steps, "{what}: nothing is committed while dragging");
            let shown = [1, 4].map(|f| preview_image(&app, f));
            let old = committed_image(&app, 1);
            assert_ne!(shown[0], old, "{what}: the preview is not the old selection");
            up(&mut app, path[3], mods);
            assert!(live(&app, doc_id(&app)).is_none(), "{what}: the preview ends with the stroke");
            for (i, f) in [1, 4].into_iter().enumerate() {
                assert!(shown[i] == committed_image(&app, f), "{what}: release changes no displayed pixel at 1/{f}");
            }
        }
    }
}

/// A floating piece drops before the stroke commits, moving the selection: the preview starts from
/// the moved selection too, also after the piece moves during the drag, so the release changes
/// nothing it showed.
#[test]
fn the_preview_starts_from_a_floating_pieces_dropped_selection() {
    let mut app = app(200, 200, 10.0, 1.0, 1.0);
    app.run("select.rect", json!({"x": 20, "y": 20, "width": 40, "height": 40})).unwrap();
    app.run("select.float", json!({"dx": 4, "dy": 3})).unwrap();
    down(&mut app, (150.0, 150.0), Modifiers::NONE);
    move_to(&mut app, (160.0, 150.0), Modifiers::NONE);
    // The piece moves again during the drag: the preview follows it.
    app.run("select.float", json!({"dx": 6, "dy": -2})).unwrap();
    move_to(&mut app, (170.0, 150.0), Modifiers::NONE);
    let shown = preview_image(&app, 1);
    up(&mut app, (170.0, 150.0), Modifiers::NONE);
    assert!(shown == committed_image(&app, 1), "release changes no displayed pixel");
}

#[test]
fn a_new_segment_on_a_large_document_redraws_only_near_itself() {
    let mut app = app(6000, 4000, 60.0, 0.5, 1.0);
    let canvas = 6000 * 4000;
    down(&mut app, (1000.0, 1000.0), Modifiers::NONE);
    move_to(&mut app, (1010.0, 1000.0), Modifiers::NONE);
    let mut x = 1010.0;
    for _ in 0..20 {
        let since = live(&app, doc_id(&app)).unwrap().source(SelectionOverlayColor::Magenta).revision();
        x += 25.0;
        move_to(&mut app, (x, 1000.0), Modifiers::NONE);
        let source = live(&app, doc_id(&app)).unwrap().source(SelectionOverlayColor::Magenta);
        assert_ne!(source.revision(), since, "the segment changed the picture");
        let d = source.damage(since).expect("the preview can tell what changed");
        assert!(d.x0 <= x as i32 && x as i32 <= d.x1 && d.y0 <= 1000 && 1000 <= d.y1, "the damage holds the new segment: {d:?}");
        // The segment's dabs reach 30 px around a 25 px line; coverage tiles round that up.
        assert!(d.width() <= 400 && d.height() <= 400, "near the segment, not the canvas: {d:?}");
        assert!((d.width() * d.height()) as usize * 100 < canvas, "a sliver of the canvas: {d:?}");
    }
    up(&mut app, (x, 1000.0), Modifiers::NONE);
}

#[test]
fn the_preview_follows_undo_and_a_canvas_resize_during_the_drag() {
    let mut app = app(400, 300, 40.0, 1.0, 1.0);
    app.run("select.rect", json!({"x": 0, "y": 0, "width": 100, "height": 100})).unwrap();
    down(&mut app, (200.0, 150.0), Modifiers::NONE);
    move_to(&mut app, (240.0, 150.0), Modifiers::NONE);
    let sel = |app: &PhotocraftApp, x, y| live(app, doc_id(app)).unwrap().selection().sample_channel(x, y, 0);
    assert!(sel(&app, 50, 50) > 0.99, "the old selection is part of the preview");

    // Undo takes the rectangle away: the next segment shows the stroke over no selection.
    app.run("edit.undo", json!({})).unwrap();
    assert!(live(&app, doc_id(&app)).is_none(), "no stale preview between the undo and the next segment");
    move_to(&mut app, (260.0, 150.0), Modifiers::NONE);
    assert!(sel(&app, 50, 50) == 0.0 && sel(&app, 220, 150) > 0.99, "the stroke over the undone selection");

    // A bigger canvas: the preview takes the new size, and the stroke shows where it lies now.
    app.run("image.canvasSize", json!({"width": 600, "height": 400, "anchor": "topLeft"})).unwrap();
    assert!(live(&app, doc_id(&app)).is_none(), "no stale preview after the resize");
    move_to(&mut app, (500.0, 350.0), Modifiers::NONE);
    let preview = live(&app, doc_id(&app)).expect("the preview again");
    let size = preview.source(SelectionOverlayColor::Magenta).size();
    assert_eq!([size.width, size.height], [600, 400], "the resized canvas");
    assert!(sel(&app, 500, 350) > 0.99, "the stroke reaches the new area");
    up(&mut app, (500.0, 350.0), Modifiers::NONE);
    let committed = app.session.active().unwrap().doc.selection.as_ref().unwrap().sample_channel(500, 350, 0);
    assert!(committed > 0.99, "the release commits what the preview showed");
}

#[test]
fn escape_mid_stroke_leaves_no_preview_and_a_bitmap_document_shows_none() {
    let mut bitmap = app(200, 200, 30.0, 1.0, 1.0);
    let mut app = app(200, 200, 30.0, 1.0, 1.0);
    down(&mut app, (50.0, 50.0), Modifiers::NONE);
    move_to(&mut app, (120.0, 50.0), Modifiers::NONE);
    assert!(live(&app, doc_id(&app)).is_some());
    testing::key(&mut app, egui::Key::Escape, Modifiers::NONE);
    up(&mut app, (150.0, 50.0), Modifiers::NONE);
    assert!(live(&app, doc_id(&app)).is_none(), "nothing left on the canvas after Escape");

    bitmap.run("image.mode.grayscale", json!({})).unwrap();
    bitmap.run("image.mode.bitmap", json!({"method": "threshold"})).unwrap();
    down(&mut bitmap, (50.0, 50.0), Modifiers::NONE);
    move_to(&mut bitmap, (120.0, 50.0), Modifiers::NONE);
    assert!(live(&bitmap, doc_id(&bitmap)).is_none(), "the command selects nothing in Bitmap, so nothing is previewed");
}
