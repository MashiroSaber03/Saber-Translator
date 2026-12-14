//! #19613: the brush-tip ring is black over a light backdrop and white over a dark one, read from the displayed
//! composite around the pointer.

use craft::behavior::{Cursor, PaintedCursor, RingTone};
use egui::{Modifiers, PointerButton, vec2};
use egui_kittest::Harness;
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::guide_cursor_tests::{hover, screen};
use crate::state::Tool;

type H = Harness<'static, Box<PhotocraftApp>>;

/// The Brush over a new 400 by 300 document made with `new`, at 100 %, with a `size` px tip.
fn harness(new: Value, size: f32) -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    let mut params = json!({"width": 400, "height": 300});
    if let (Some(params), Some(extra)) = (params.as_object_mut(), new.as_object()) {
        params.extend(extra.clone());
    }
    app.run("file.new", params).unwrap();
    // The startup update check's prompt would cover the canvas once it answers, and the ring is drawn only over the
    // canvas.
    app.run("prefs.set", json!({"path": "general.automaticallyCheckUpdates", "value": false})).unwrap();
    app.sync_views();
    app.ui.extras.rulers = false;
    app.ui.tool = Tool::Brush;
    app.session.tools.brush.size = size;
    // These tests read the backdrop on the worker thread, as the app does.
    app.ring_backdrop.on_worker = true;
    let ctx = app.ctx().clone();
    let mut h = Harness::builder().with_context(ctx).with_size(vec2(1440.0, 900.0)).with_max_steps(64).build_eframe(move |_cc| app);
    h.run_steps(4);
    let v = &mut h.state_mut().ui.views[0];
    v.zoom = 1.0;
    v.center = [200.0, 150.0];
    v.clear_pending();
    h.run_steps(2);
    h
}

/// Fills `rect` (x, y, width, height; `None`: the whole canvas) with `color`.
fn fill(h: &mut H, rect: Option<[i32; 4]>, color: &str) {
    let app = h.state_mut();
    match rect {
        Some([x, y, width, height]) => app.run("select.rect", json!({"x": x, "y": y, "width": width, "height": height})).unwrap(),
        None => app.run("select.all", json!({})).unwrap(),
    };
    app.run("edit.fill", json!({"color": color})).unwrap();
    app.run("select.deselect", json!({})).unwrap();
    h.run_steps(2);
}

/// The ring's look with the hotspot on document pixel (`x`, `y`), after a move so it is read fresh.
fn tone(h: &mut H, x: f32, y: f32) -> RingTone {
    hover(h, x + 7.5, y + 0.5, Modifiers::NONE);
    settle(h);
    hover(h, x + 0.5, y + 0.5, Modifiers::NONE);
    settle(h);
    shown(h)
}

/// Runs passes one at a time until one leaves no read pending: that pass took the worker's answer for the pixel it
/// read, so the cursor it showed is the read one. A finished read the ring has not taken yet still counts as pending:
/// until a pass takes it the cursor shows the look it held before.
fn settle(h: &mut H) {
    let started = std::time::Instant::now();
    loop {
        h.run_steps(1);
        if !h.state().ring_backdrop.is_pending() {
            return;
        }
        assert!(started.elapsed() < std::time::Duration::from_secs(30), "the backdrop read did not settle");
        if h.state().ring_backdrop.is_reading() {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }
}

fn shown(h: &H) -> RingTone {
    match h.state().canvas_tools.last_response.as_ref().and_then(|response| response.cursor.clone()) {
        Some(Cursor::Painted(PaintedCursor::Circle { tone, .. } | PaintedCursor::Outline { tone, .. })) => tone,
        other => panic!("the brush ring over the canvas, got {other:?}"),
    }
}

/// Uniform areas: black ring from Rec.601 luma about 102 of 255 up, white below, at both ring sizes, every tip size
/// and 16 bits per channel.
#[test]
fn uniform_areas_cut_at_rec601_luma_102() {
    let rows = [
        ("#666666", RingTone::Light),
        ("#676767", RingTone::Dark),
        ("#ff0000", RingTone::Light),
        ("#ff00ff", RingTone::Dark),
        ("#00b000", RingTone::Dark),
        ("#00a000", RingTone::Light),
    ];
    for (new, size, painting) in [(json!({}), 40.0, "normalTip"), (json!({}), 20.0, "fullSizeTip"), (json!({"depth": 16}), 80.0, "normalTip")] {
        let mut h = harness(new.clone(), size);
        h.state_mut().run("prefs.set", json!({"path": "cursors.painting", "value": painting})).unwrap();
        for (color, want) in rows {
            fill(&mut h, None, color);
            assert_eq!(tone(&mut h, 200.0, 150.0), want, "{color} with {new}, a {size} px tip, {painting}");
        }
    }
}

#[test]
fn linear_document_ring_uses_display_encoded_brightness() {
    let mut h = harness(json!({"depth": 32}), 40.0);
    fill(&mut h, None, "#333333");
    assert_eq!(tone(&mut h, 200.0, 150.0), RingTone::Light);
    h.state_mut().run("edit.assignProfile", json!({"profile": "linear-srgb"})).unwrap();
    assert_eq!(tone(&mut h, 200.0, 150.0), RingTone::Dark, "linear 0.2 is displayed above the ring threshold");
}

#[test]
fn monitor_conversion_updates_the_ring_without_moving_the_pointer() {
    let mut h = harness(json!({}), 40.0);
    fill(&mut h, None, "#606060");
    h.state_mut().run("edit.assignProfile", json!({"profile": "prophoto-compat"})).unwrap();
    h.state_mut().run("edit.colorSettings", json!({"monitorProfile": "prophoto-compat"})).unwrap();
    assert_eq!(tone(&mut h, 200.0, 150.0), RingTone::Light, "matching profiles leave the low stored luma");
    let revision = h.state().session.active().unwrap().revision;

    h.state_mut().run("edit.colorSettings", json!({"monitorProfile": "srgb"})).unwrap();
    h.run_steps(2);
    settle(&mut h);
    assert_eq!(h.state().session.active().unwrap().revision, revision);
    assert_eq!(shown(&h), RingTone::Dark, "the same pixel is brighter after the monitor conversion");
}

/// An area is read, not the hotspot pixel: a 10 px light square under a 40 px ring on black keeps it white, a 60 px one
/// turns it black; on a black | white edge it turns black exactly when the hotspot reaches the first white pixel.
#[test]
fn the_ring_reads_an_area_and_switches_at_an_edge() {
    let mut h = harness(json!({}), 40.0);
    fill(&mut h, None, "#000000");
    fill(&mut h, Some([195, 145, 10, 10]), "#ffffff");
    assert_eq!(tone(&mut h, 200.0, 150.0), RingTone::Light, "a small light square under the hotspot keeps the ring white");
    fill(&mut h, Some([170, 120, 60, 60]), "#ffffff");
    assert_eq!(tone(&mut h, 200.0, 150.0), RingTone::Dark, "a light square filling the ring turns it black");

    fill(&mut h, None, "#ffffff");
    fill(&mut h, Some([0, 0, 200, 300]), "#000000");
    assert_eq!(tone(&mut h, 199.0, 150.0), RingTone::Light, "the hotspot on the last black pixel");
    assert_eq!(tone(&mut h, 200.0, 150.0), RingTone::Dark, "the hotspot on the first white pixel");
}

/// Over the pasteboard the ring is white, also beside a white canvas.
#[test]
fn the_pasteboard_gives_the_white_ring() {
    let mut h = harness(json!({}), 40.0);
    fill(&mut h, None, "#ffffff");
    assert_eq!(tone(&mut h, 200.0, 150.0), RingTone::Dark);
    assert_eq!(tone(&mut h, -60.0, 150.0), RingTone::Light, "off the canvas");
}

/// A stroke keeps the look it started with; after it the ring reads again.
#[test]
fn a_stroke_keeps_its_starting_look() {
    let mut h = harness(json!({}), 40.0);
    fill(&mut h, None, "#ffffff");
    fill(&mut h, Some([0, 0, 200, 300]), "#000000");
    assert_eq!(tone(&mut h, 300.0, 150.0), RingTone::Dark);
    let from = screen(&h, 300.5, 150.5);
    h.event(egui::Event::PointerButton { pos: from, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.run_steps(1);
    let to = screen(&h, 60.5, 150.5);
    h.event(egui::Event::PointerMoved(to));
    h.run_steps(2);
    assert_eq!(shown(&h), RingTone::Dark, "over black while painting: the look of the stroke's start");
    h.event(egui::Event::PointerButton { pos: to, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(2);
    assert_eq!(tone(&mut h, 60.0, 150.0), RingTone::Light, "after the stroke the ring reads the black again");
}

/// A view scrolled past the integer range puts the hotspot on a pixel beyond `i64::MAX`: the ring still reads only
/// pasteboard instead of overflowing the sampled area.
#[test]
fn a_hotspot_past_the_integer_range_reads_pasteboard() {
    let mut h = harness(json!({}), 40.0);
    fill(&mut h, None, "#ffffff");
    let at = screen(&h, 200.5, 150.5);
    for center in [[1e20, 1e20], [-1e20, -1e20]] {
        let v = &mut h.state_mut().ui.views[0];
        v.center = center;
        v.clear_pending();
        h.run_steps(2);
        h.event(egui::Event::PointerMoved(at + vec2(7.0, 0.0)));
        h.run_steps(2);
        settle(&mut h);
        h.event(egui::Event::PointerMoved(at));
        h.run_steps(2);
        settle(&mut h);
        assert_eq!(shown(&h), RingTone::Light, "the view centred on {center:?}");
    }
}

/// A layer with effects reads the backdrop after each stroke too, without the pointer waiting for it: the ring keeps the
/// look it had while the read runs, then follows the new pixels.
#[test]
fn a_layer_with_effects_follows_the_pixels_after_a_stroke() {
    let mut h = harness(json!({}), 40.0);
    fill(&mut h, None, "#ffffff");
    h.state_mut().run("layer.new.layer", json!({})).unwrap();
    h.state_mut().run("layer.layerStyle.dropShadow", json!({})).unwrap();
    h.run_steps(2);
    assert_eq!(tone(&mut h, 200.0, 150.0), RingTone::Dark, "white under the pointer");
    for (color, want) in [("#000000", RingTone::Light), ("#ffffff", RingTone::Dark), ("#000000", RingTone::Light)] {
        fill(&mut h, Some([100, 50, 200, 200]), color);
        hover(&mut h, 200.5, 150.5, Modifiers::NONE);
        settle(&mut h);
        assert_eq!(shown(&h), want, "after {color} over the pointer");
    }
}
