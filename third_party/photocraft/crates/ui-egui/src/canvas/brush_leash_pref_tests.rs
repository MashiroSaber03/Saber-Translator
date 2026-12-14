//! #16828: Preferences › Cursors › Show Brush Leash While Smoothing and Brush Leash Color. A smoothed Brush drag
//! through the real canvas shows the leash (one line in the leash colour, no halo, no dot) from the lagging brush
//! end to the pointer only while the setting is on; the leash never reaches the document. The page shows the
//! checkbox and the swatch, and the swatch opens its named picker. #21276: Pulled String Mode rings the brush end
//! whatever the leash setting.

use egui::accesskit::Role;
use egui::epaint::Shape;
use egui::{Color32, Modifiers, PointerButton, Pos2, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT as _, Queryable};
use serde_json::json;

use crate::PhotocraftApp;
use crate::app::framework::BuildApp as _;
use crate::state::Tool;

type H = Harness<'static, Box<PhotocraftApp>>;
const MAGENTA: Color32 = Color32::from_rgb(255, 74, 255);

fn canvas(leash: Option<bool>, color: Option<&str>) -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 200, "background": "white"})).unwrap();
    let mut values = serde_json::Map::new();
    if let Some(on) = leash {
        values.insert("cursors.showBrushLeashWhileSmoothing".into(), json!(on));
    }
    if let Some(color) = color {
        values.insert("cursors.brushLeashColor".into(), json!(color));
    }
    if !values.is_empty() {
        app.run("prefs.set", json!({ "values": values })).unwrap();
    }
    app.run("tools.setBrush", json!({"brush": {"size": 8, "hardness": 1.0, "smoothing": {"amount": 0.8}}})).unwrap();
    app.ui.tool = Tool::Brush;
    app.sync_views();
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(900.0, 600.0)).build_app(
        |ui, app: &mut PhotocraftApp| {
            egui::CentralPanel::default().show(ui, |ui| crate::canvas::testing::document_area(app, ui));
        },
        app,
    );
    h.run_steps(4);
    let v = &mut h.state_mut().ui.views[0];
    v.zoom = 1.0;
    v.center = [200.0, 100.0];
    v.clear_pending();
    h.run_steps(2);
    h
}

fn flatten(shape: &Shape, out: &mut Vec<Shape>) {
    match shape {
        Shape::Vec(v) => v.iter().for_each(|s| flatten(s, out)),
        Shape::PaintChunk(shapes) => shapes.iter().for_each(|clipped| flatten(&clipped.shape, out)),
        s => out.push(s.clone()),
    }
}

/// The two-point lines painted this frame from a point behind the pointer `to` on the drag's row to `to` (screen),
/// with their colours, and whether a filled disc sits on such a line's far end. The frame painted the brush end the
/// stroke had then, a little behind the one `drag_and_hold` reads after it, so the far end is matched by where it
/// lies (behind the pointer, past `from`'s side), not by its exact place.
fn lines_between(h: &H, from: Pos2, to: Pos2) -> (Vec<Color32>, bool) {
    let near = |a: Pos2, b: Pos2| a.distance(b) < 1.5;
    let behind = |a: Pos2| (a.y - to.y).abs() < 1.5 && a.x < to.x - 5.0 && a.x <= from.x + 1.5;
    let mut all = Vec::new();
    for clipped in &h.output().shapes {
        flatten(&clipped.shape, &mut all);
    }
    let mut colours = Vec::new();
    let mut dot = false;
    for shape in &all {
        let line = match shape {
            Shape::Path(p) if !p.closed && p.points.len() == 2 => {
                let colour = match p.stroke.color {
                    egui::epaint::ColorMode::Solid(c) => c,
                    _ => Color32::TRANSPARENT,
                };
                Some((p.points[0], p.points[1], colour))
            }
            Shape::LineSegment { points, stroke } => Some((points[0], points[1], stroke.color)),
            _ => None,
        };
        if let Some((a, b, c)) = line
            && ((behind(a) && near(b, to)) || (near(a, to) && behind(b)))
        {
            colours.push(c);
        }
        if let Shape::Circle(c) = shape
            && behind(c.center)
            && c.fill.a() > 0
        {
            dot = true;
        }
    }
    (colours, dot)
}

/// A fast smoothed drag left of centre to right, held down at its end; returns the lagging brush end and the
/// pointer end on screen, from the live stroke the canvas shows.
fn drag_and_hold(h: &mut H) -> (Pos2, Pos2) {
    let from = crate::canvas::testing::to_screen(h.state(), [40.0, 100.0]);
    h.event(egui::Event::PointerMoved(from));
    h.run_steps(1);
    h.event(egui::Event::PointerButton { pos: from, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.run_steps(1);
    for i in 1..=8 {
        h.event(egui::Event::PointerMoved(from + vec2(i as f32 * 40.0, 0.0)));
        h.run_steps(1);
    }
    let mut ends = None;
    for _ in 0..40 {
        h.run_steps(1);
        let app = h.state();
        ends = app.session.active_index().and_then(|idx| crate::canvas::strokes::live_stroke(app, idx)).and_then(|l| l.smoothing_string());
        if ends.is_some() {
            break;
        }
    }
    let (brush, pointer) = ends.expect("the smoothed drag lags the pointer");
    let screen = |p: [f64; 2]| crate::canvas::testing::to_screen(h.state(), p);
    (screen(brush), screen(pointer))
}

fn release(h: &mut H) {
    let at = h.ctx.input(|i| i.pointer.latest_pos()).unwrap();
    h.event(egui::Event::PointerButton { pos: at, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(6);
}

#[test]
fn the_leash_is_off_by_default_and_the_stroke_still_lags() {
    for leash in [None, Some(false)] {
        let mut h = canvas(leash, None);
        let (brush, pointer) = drag_and_hold(&mut h);
        assert!(brush.distance(pointer) > 10.0, "the stroke lags the pointer");
        let (lines, dot) = lines_between(&h, brush, pointer);
        assert!(lines.is_empty() && !dot, "no line from the brush to the pointer with the leash off ({leash:?}): {lines:?}");
        release(&mut h);
    }
}

#[test]
fn the_leash_on_is_one_line_in_its_colour_without_halo_or_dot() {
    for (color, expected) in [(None, MAGENTA), (Some("#00ff00"), Color32::from_rgb(0, 255, 0))] {
        let mut h = canvas(Some(true), color);
        let (brush, pointer) = drag_and_hold(&mut h);
        let (lines, dot) = lines_between(&h, brush, pointer);
        assert_eq!(lines, vec![expected], "one line in the leash colour from the brush to the pointer ({color:?})");
        assert!(!dot, "no dot at the brush end");
        release(&mut h);
    }
}

#[test]
fn the_leash_is_not_part_of_the_document() {
    let mut h = canvas(Some(true), None);
    drag_and_hold(&mut h);
    release(&mut h);
    let app = h.state();
    let strokes = app.session.journal.iter().filter(|(id, _)| id == "paint.stroke").count();
    assert_eq!(strokes, 1, "the drag commits one stroke");
    let doc = &app.session.documents()[0].doc;
    let surface = doc.layers.iter().find_map(|l| l.surface()).unwrap();
    let magenta = |p: [f32; 4]| p[0] > 0.9 && (p[1] - 74.0 / 255.0).abs() < 0.1 && p[2] > 0.9;
    assert!((0..200).all(|y| (0..400).all(|x| !magenta(surface.rgba(x, y)))), "no leash pixel in the document");
}

/// The rings in the leash colour painted this frame (closed outlines or unfilled circles), as (centre, smaller half
/// extent) on screen.
fn leash_rings(h: &H) -> Vec<(Pos2, f32)> {
    let mut all = Vec::new();
    for clipped in &h.output().shapes {
        flatten(&clipped.shape, &mut all);
    }
    all.iter()
        .filter_map(|shape| match shape {
            Shape::Path(p) if p.closed && p.fill.a() == 0 && p.stroke.color == egui::epaint::ColorMode::Solid(MAGENTA) => {
                let bounds = egui::Rect::from_points(&p.points);
                Some((bounds.center(), bounds.width().min(bounds.height()) / 2.0))
            }
            Shape::Circle(c) if c.fill.a() == 0 && c.stroke.color == MAGENTA => Some((c.center, c.radius)),
            _ => None,
        })
        .collect()
}

/// #21276: in Pulled String Mode a stroke rings the brush end with the string's reach from the press on, with the
/// leash off too, so a slack string that paints only the press dab still shows. Exponential smoothing has no ring.
#[test]
fn a_pulled_string_rings_the_brush_end_with_the_leash_off() {
    for pulled_string in [true, false] {
        let mut h = canvas(None, None);
        h.state_mut().run("tools.setBrush", json!({"brush": {"smoothing": {"amount": 0.5, "pulledString": pulled_string}}})).unwrap();
        h.run_steps(2);
        let press = crate::canvas::testing::to_screen(h.state(), [100.0, 100.0]);
        h.event(egui::Event::PointerMoved(press));
        h.run_steps(1);
        h.event(egui::Event::PointerButton { pos: press, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
        h.run_steps(1);
        let slack = press + vec2(40.0, 0.0);
        h.event(egui::Event::PointerMoved(slack));
        h.run_steps(3);
        let rings = leash_rings(&h);
        if pulled_string {
            assert_eq!(rings.len(), 1, "one ring: {rings:?}");
            let (centre, radius) = rings[0];
            assert!(centre.distance(press) < 1.5, "centred on the brush end at the press, not the pointer: {centre:?}");
            assert!(radius > press.distance(slack), "the slack pointer is inside the ring: {radius}");
        } else {
            assert!(rings.is_empty(), "no ring without Pulled String Mode: {rings:?}");
        }
        release(&mut h);
    }
}

/// #21276: with two documents tiled, the ring of a stroke in the active document shows on its tile only, not also on
/// the other document's tile.
#[test]
fn a_pulled_string_rings_only_the_tile_of_the_painted_document() {
    let mut h = canvas(None, None);
    {
        let app = h.state_mut();
        app.run("file.new", json!({"width": 400, "height": 200, "name": "B", "background": "white"})).unwrap();
        app.run("document.activate", json!({"document": 0})).unwrap();
        app.run("tools.setBrush", json!({"brush": {"smoothing": {"amount": 0.5, "pulledString": true}}})).unwrap();
        app.sync_views();
        let ctx = app.ctx().clone();
        crate::menus::invoke(app, &ctx, "window.arrange.tileAllVertically", json!({})).unwrap();
    }
    h.run_steps(6);
    let press = crate::canvas::testing::to_screen(h.state(), [100.0, 100.0]);
    h.event(egui::Event::PointerMoved(press));
    h.run_steps(1);
    h.event(egui::Event::PointerButton { pos: press, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.run_steps(1);
    h.event(egui::Event::PointerMoved(press + vec2(20.0, 0.0)));
    h.run_steps(3);
    let rings = leash_rings(&h);
    assert_eq!(rings.len(), 1, "one ring, on the painted document's tile: {rings:?}");
    assert!(rings[0].0.distance(press) < 1.5, "the ring is at the press: {rings:?}");
    release(&mut h);
}

fn preferences() -> H {
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1000.0)).with_max_steps(64).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), Default::default());
        app.background_jobs = false;
        crate::prefs_ui::open_preferences(&mut app, "cursors");
        app
    });
    h.run_steps(5);
    h
}

fn draft(h: &H) -> serde_json::Value {
    h.state().framework.dialogs.open_dialogs().into_iter().find(|d| d.key.as_deref() == Some("preferences")).unwrap().fields.unwrap()["values"]["cursors"]
        .clone()
}

#[test]
fn the_page_shows_the_leash_checkbox_and_an_always_enabled_swatch_with_its_picker() {
    let mut h = preferences();
    let painting = h.get_by_role_and_label(Role::Group, "Painting Cursors");
    let check = painting.get_by_role_and_label(Role::CheckBox, "Show Brush Leash While Smoothing");
    assert!(!check.accesskit_node().is_disabled());
    assert!(!painting.get_by_label("Brush Leash Color").accesskit_node().is_disabled(), "the swatch is enabled with the leash off");
    check.click();
    h.run_steps(3);
    assert_eq!(draft(&h)["showBrushLeashWhileSmoothing"], true);
    h.get_by_label("Brush Leash Color").click();
    h.run_steps(4);
    h.get_by_role_and_label(Role::Dialog, "Color Picker (Brush Leash Color)");
    let picker = h.state().framework.dialogs.open_dialogs().last().unwrap().id;
    assert_eq!(crate::color_picker_ui::testing::current(h.state(), picker).unwrap().color.to_hex(), "#ff4aff");
    let ctx = h.ctx.clone();
    crate::color_picker_ui::testing::set_color(h.state_mut(), picker, "#123456");
    crate::dialogs::confirm(h.state_mut(), &ctx, picker).unwrap();
    h.run_steps(4);
    assert_eq!(draft(&h)["brushLeashColor"], "#123456");
    crate::prefs_ui::apply_window(h.state_mut()).unwrap();
    let saved = &h.state().session.prefs().cursors;
    assert!(saved.show_brush_leash_while_smoothing);
    assert_eq!(saved.brush_leash_color, "#123456");
}
