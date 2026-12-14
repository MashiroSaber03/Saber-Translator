//! #18430: with the Object Selection tool, Show all objects tints every object the Object Finder
//! detects at once, with no pointer over the canvas, in the Overlay Options' colour and opacity.
//! Sample All Layers off tints only the active layer's objects, on every layer's. Turning the
//! toggle off or switching to another tool removes the tint, and coming back finds the toggle off.
//! The preview changes nothing in the document, and the toggle is readable and settable over the
//! control channel.

use std::sync::Arc;

use egui::{Rect, vec2};
use photocraft_algo::selection::Region;
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::control::{ControlRequest, Reply, handle};
use crate::object_finder::Update;
use crate::state::Tool;

/// The red disc's centre (radius 30) and the blue square's, both on the active layer "Shapes", and
/// the green disc's (radius 30) on the layer "Green" below it; the white background is at the corner.
const RED: [i32; 2] = [60, 70];
const BLUE: [i32; 2] = [225, 65];
const GREEN: [i32; 2] = [150, 150];
const CORNER: [i32; 2] = [4, 4];

/// A 300 x 200 document on white: a green disc on the layer "Green", above it the active layer
/// "Shapes" with a red disc and a blue square, nothing selected, Object Selection active.
fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 300, "height": 200})).unwrap();
    app.sync_views();
    app.run("layer.new.layer", json!({"name": "Green"})).unwrap();
    app.run("select.rect", json!({"x": 120, "y": 120, "width": 60, "height": 60, "ellipse": true})).unwrap();
    app.run("edit.fill", json!({"contents": "color", "color": "#1ea01e"})).unwrap();
    app.run("layer.new.layer", json!({"name": "Shapes"})).unwrap();
    app.run("select.rect", json!({"x": 30, "y": 40, "width": 60, "height": 60, "ellipse": true})).unwrap();
    app.run("edit.fill", json!({"contents": "color", "color": "#dc1e1e"})).unwrap();
    app.run("select.rect", json!({"x": 200, "y": 40, "width": 50, "height": 50})).unwrap();
    app.run("edit.fill", json!({"contents": "color", "color": "#1e1edc"})).unwrap();
    app.run("select.deselect", json!({})).unwrap();
    app.ui.tool = Tool::ObjectSelection;
    app.ui.tool_options.object_finder = true;
    app
}

/// Runs the finder with no pointer over the canvas until its lookups have settled.
fn settle(app: &mut PhotocraftApp) -> Update {
    let ctx = app.ctx().clone();
    let mut t = 100.0;
    loop {
        let u = crate::object_finder::update(app, None, false, t, &ctx);
        if !u.busy || t > 160.0 {
            return u;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
        t += 0.05;
    }
}

/// Whether one of the objects shown covers document pixel `p`.
fn tinted(all: &[Arc<Region>], p: [i32; 2]) -> bool {
    all.iter().any(|r| r.at(p[0], p[1]) >= 0.5)
}

fn call(app: &mut PhotocraftApp, method: &str, params: Value) -> Value {
    let ctx = app.ctx().clone();
    let (req, _rx) = ControlRequest::new(method, params);
    match handle(app, &ctx, &req) {
        Reply::Done(v) => v,
        _ => panic!("{method}: expected an immediate reply"),
    }
}

#[test]
fn every_object_is_tinted_at_once_with_no_pointer_over_the_canvas() {
    let mut app = app();
    app.ui.tool_options.sample_all.object_selection = true;
    assert!(settle(&mut app).all.is_none(), "off, no pointer shows nothing, as today");
    app.ui.tool_options.object_show_all_objects = true;
    let all = settle(&mut app).all.expect("on, every object is found with no pointer");
    for (name, p) in [("red disc", RED), ("blue square", BLUE), ("green disc", GREEN)] {
        assert!(tinted(&all, p), "the {name} is tinted");
    }
    assert!(!tinted(&all, CORNER), "the white background is not");
}

#[test]
fn each_object_is_found_once() {
    // Three ellipses whose left edges fall on a column of the lookup grid (x = 37.5, 137.5, 237.5):
    // a grid point on a soft rim must not add the rim as an object of its own.
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 300, "height": 200})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    for (i, colour) in ["#dc1e1e", "#1e1edc", "#1ea01e"].iter().enumerate() {
        app.run("select.rect", json!({"x": 37 + 100 * i, "y": 50, "width": 60, "height": 66, "ellipse": true})).unwrap();
        app.run("edit.fill", json!({"contents": "color", "color": colour})).unwrap();
    }
    app.run("select.deselect", json!({})).unwrap();
    app.ui.tool = Tool::ObjectSelection;
    app.ui.tool_options.object_finder = true;
    app.ui.tool_options.sample_all.object_selection = true;
    app.ui.tool_options.object_show_all_objects = true;
    let all = settle(&mut app).all.expect("every object");
    assert!(all.len() >= 3, "the three ellipses are found");
    for i in 0..3 {
        let (x0, x1) = (34 + 100 * i, 100 + 100 * i);
        let near = all.iter().filter(|r| x0 <= r.bbox.x0 && r.bbox.x1 <= x1 && 47 <= r.bbox.y0 && r.bbox.y1 <= 119).count();
        assert_eq!(near, 1, "one object in the box of ellipse {i}, not the ellipse and a piece of its rim");
    }
}

#[test]
fn sample_all_layers_decides_which_layers_objects_are_tinted() {
    let mut app = app();
    app.ui.tool_options.object_show_all_objects = true;
    let all = settle(&mut app).all.expect("the active layer's objects");
    assert!(tinted(&all, RED) && tinted(&all, BLUE), "Sample All Layers off: the active layer's objects are tinted");
    assert!(!tinted(&all, GREEN), "the green disc on another layer is not");
    app.ui.tool_options.sample_all.object_selection = true;
    let all = settle(&mut app).all.expect("every layer's objects");
    assert!(tinted(&all, RED) && tinted(&all, BLUE) && tinted(&all, GREEN), "Sample All Layers on: every layer's objects are tinted");
}

#[test]
fn turning_it_off_removes_the_tint() {
    let mut app = app();
    app.ui.tool_options.object_show_all_objects = true;
    assert!(settle(&mut app).all.is_some_and(|all| !all.is_empty()));
    app.ui.tool_options.object_show_all_objects = false;
    assert!(settle(&mut app).all.is_none(), "off, nothing is tinted");
}

#[test]
fn the_preview_changes_nothing_in_the_document() {
    let mut app = app();
    app.ui.tool_options.sample_all.object_selection = true;
    let before = app.session.active().map(|st| (Arc::clone(&st.doc), st.revision, st.history.past_len(), st.doc.layers.len())).unwrap();
    app.ui.tool_options.object_show_all_objects = true;
    assert!(settle(&mut app).all.is_some_and(|all| all.len() >= 3));
    let st = app.session.active().unwrap();
    assert_eq!((st.revision, st.history.past_len(), st.doc.layers.len()), (before.1, before.2, before.3), "no revision, no history state, no layer");
    assert!(st.doc.selection.is_none(), "nothing is selected");
    assert!(photocraft_engine::layer_multi_cmds::same_pixels(&before.0, &st.doc), "the pixels are unchanged");
}

#[test]
fn the_toggle_is_read_and_set_over_the_control_channel() {
    let mut app = app();
    let shown = |app: &mut PhotocraftApp| call(app, "ui.inspect", json!({}))["result"]["toolOptions"]["object_show_all_objects"].clone();
    assert_eq!(shown(&mut app), json!(false), "off by default");
    assert_eq!(call(&mut app, "ui.set", json!({"objectShowAllObjects": true}))["ok"], true);
    assert!(app.ui.tool_options.object_show_all_objects);
    assert_eq!(shown(&mut app), json!(true));
    assert_eq!(call(&mut app, "ui.set", json!({"objectShowAllObjects": "yes"}))["ok"], false, "a value that is no boolean is refused");
    assert!(app.ui.tool_options.object_show_all_objects, "and changes nothing");
}

// Whole-app frames: the tool switch is noticed by the frame, and the canvas draws the tint.

/// One whole-app pass at `time` with the pointer off the canvas (over the menu bar; a pass with no
/// input at all skips the canvas), in the order eframe runs them; the hover tint the pass uploaded
/// comes back, if it uploaded one.
fn pass(app: &mut PhotocraftApp, ctx: &egui::Context, time: f64) -> Option<egui::ColorImage> {
    use eframe::App as _;
    let screen = Rect::from_min_size(egui::Pos2::ZERO, vec2(1200.0, 800.0));
    let events = vec![egui::Event::PointerMoved(egui::pos2(2.0, 2.0 + (time * 50.0).fract() as f32))];
    let mut input = egui::RawInput { screen_rect: Some(screen), time: Some(time), events, focused: true, ..Default::default() };
    app.raw_input_hook(ctx, &mut input);
    let mut frame = eframe::Frame::_new_kittest();
    let mut delta = ctx
        .run_ui(input, |ui| {
            app.logic(ui.ctx(), &mut frame);
            app.ui(ui, &mut frame);
        })
        .textures_delta;
    let tints = ctx.tex_manager().read().allocated().filter(|(_, meta)| meta.name.contains("hover_mask")).map(|(id, _)| *id).collect::<Vec<_>>();
    let whole = |d: &egui::epaint::ImageDelta| match &d.image {
        egui::ImageData::Color(image) if d.pos.is_none() => Some(egui::ColorImage::clone(image)),
        _ => None,
    };
    let tint = delta.set.iter().filter(|(id, _)| tints.contains(id)).find_map(|(_, deltas)| deltas.iter().rev().find_map(whole));
    delta.clear();
    tint
}

/// The app on a 100 % canvas, a few passes in; its context and the time reached come back.
fn framed(app: &mut PhotocraftApp) -> (egui::Context, f64) {
    let ctx = app.ctx().clone();
    PhotocraftApp::setup_context(&ctx, Default::default());
    let mut t = 1.0;
    for _ in 0..3 {
        pass(app, &ctx, t);
        t += 0.02;
    }
    let v = &mut app.ui.views[0];
    v.zoom = 1.0;
    v.center = [150.0, 100.0];
    v.clear_pending();
    for _ in 0..2 {
        pass(app, &ctx, t);
        t += 0.02;
    }
    (ctx, t)
}

/// Passes until the canvas uploads a tint.
fn next_tint(app: &mut PhotocraftApp, ctx: &egui::Context, t: &mut f64) -> egui::ColorImage {
    for _ in 0..600 {
        let tint = pass(app, ctx, *t);
        *t += 0.02;
        if let Some(tint) = tint {
            return tint;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    panic!("the canvas drew no tint");
}

/// The tinted runs along the tint's row at `share` of its height, as (first, last) column.
fn runs(tint: &egui::ColorImage, share: f32) -> Vec<(usize, usize)> {
    let [w, h] = tint.size;
    let y = ((h as f32 * share) as usize).min(h - 1);
    let mut out: Vec<(usize, usize)> = Vec::new();
    for x in 0..w {
        if tint.pixels[y * w + x].a() == 0 {
            continue;
        }
        match out.last_mut() {
            Some((_, last)) if *last + 1 == x => *last = x,
            _ => out.push((x, x)),
        }
    }
    out
}

#[test]
fn the_canvas_tints_every_object_with_no_pointer_in_the_overlay_opacity() {
    let mut app = app();
    app.ui.tool_options.object_show_all_objects = true;
    let (ctx, mut t) = framed(&mut app);
    // The red disc spans rows 40..100 and the blue square 40..90 of the tint's 40..100.
    let tint = next_tint(&mut app, &ctx, &mut t);
    let row = runs(&tint, 0.4);
    assert_eq!(row.len(), 2, "the disc and the square are tinted, with the background between them left out: {row:?}");
    let middle = |tint: &egui::ColorImage, run: (usize, usize)| tint.pixels[((tint.size[1] as f32 * 0.4) as usize) * tint.size[0] + (run.0 + run.1) / 2].a();
    let standard = middle(&tint, row[0]);
    app.ui.tool_options.object_overlay_opacity = 80.0;
    let strong = next_tint(&mut app, &ctx, &mut t);
    let strong = middle(&strong, runs(&strong, 0.4)[0]);
    assert!(strong > standard, "the Overlay Options' opacity applies: 80 % draws stronger than 32 % ({strong} vs {standard})");
}

#[test]
fn another_tool_turns_it_off_and_coming_back_finds_it_off() {
    let mut app = app();
    app.ui.tool_options.object_show_all_objects = true;
    let (ctx, mut t) = framed(&mut app);
    pass(&mut app, &ctx, t);
    t += 0.02;
    assert!(app.ui.tool_options.object_show_all_objects, "frames with Object Selection keep it on");
    crate::tool_memory::select(&mut app, Tool::Move);
    pass(&mut app, &ctx, t);
    t += 0.02;
    assert!(!app.ui.tool_options.object_show_all_objects, "another tool turns it off");
    crate::tool_memory::select(&mut app, Tool::ObjectSelection);
    pass(&mut app, &ctx, t);
    assert!(!app.ui.tool_options.object_show_all_objects, "coming back finds it off");
    assert!(settle(&mut app).all.is_none(), "and nothing is tinted");
}
