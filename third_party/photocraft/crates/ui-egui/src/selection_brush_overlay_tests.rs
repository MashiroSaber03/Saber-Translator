//! #16849: while the Selection Brush is active the selection shows as a tint in the Overlay Option
//! colour instead of marching ants, and the gear at the bar's right end opens the Overlay Option
//! popup with the thirteen colours. Reference values measured at 100 % zoom.

use craft::ui::canvas::{PixelRect, RasterSource};
use egui::accesskit::Role;
use egui::{Color32, ColorImage, Event, Modifiers, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_color::PixelFormat;
use photocraft_geom::Rect;
use photocraft_raster::Surface;
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::canvas::document_display::selection_look;
use crate::selection_brush_preview::SelectionTint;
use crate::state::{SelectionOverlayColor, Tool};

/// The desktop shell on an 800 x 600 white document with the Selection Brush picked.
fn harness() -> Harness<'static, Box<PhotocraftApp>> {
    let mut h = Harness::builder().with_size(vec2(1440.0, 900.0)).with_max_steps(64).with_step_dt(1.0 / 60.0).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 800, "height": 600, "background": "white"})).unwrap();
        app.ui.tool = Tool::SelectionBrush;
        app
    });
    h.run_steps(8);
    h
}

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 800, "height": 600, "background": "white"})).unwrap();
    app.ui.tool = Tool::SelectionBrush;
    crate::paint_mouse::sync_tool_brush(&mut app);
    app.sync_views();
    app
}

fn control(app: &mut PhotocraftApp, method: &str, params: Value) -> Value {
    let ctx = app.ctx().clone();
    let (req, _rx) = crate::control::ControlRequest::new(method, params);
    match crate::control::handle(app, &ctx, &req) {
        crate::control::Reply::Done(v) => v,
        _ => panic!("{method} answers at once"),
    }
}

fn overlay_color(app: &mut PhotocraftApp) -> Value {
    control(app, "ui.inspect", json!({}))["result"]["selectionBrush"]["overlayColor"].clone()
}

/// What the screen shows over a pixel of colour `under` where the selection is `value` (0..255):
/// the tint's premultiplied texel blended normally over it.
fn shown(color: SelectionOverlayColor, value: u8, under: [u8; 3]) -> [i32; 3] {
    let mut sel = Surface::new(PixelFormat::GRAY8);
    sel.fill_rect(Rect::new(0, 0, 4, 4), &[f32::from(value) / 255.0]);
    let tint = SelectionTint::new(&sel, [4, 4], color);
    let mut out = ColorImage::filled([4, 4], Color32::TRANSPARENT);
    tint.read(PixelRect::new(0, 0, 4, 4), 1, &mut out);
    let t = out.pixels[5];
    let keep = 1.0 - f32::from(t.a()) / 255.0;
    let c = [t.r(), t.g(), t.b()];
    std::array::from_fn(|i| (f32::from(c[i]) + f32::from(under[i]) * keep).round() as i32)
}

fn near(a: [i32; 3], b: [i32; 3]) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 3)
}

fn focused_name(h: &Harness<'_, Box<PhotocraftApp>>) -> Option<String> {
    h.root().children_recursive().find(|n| n.accesskit_node().is_focused()).and_then(|n| n.accesskit_node().label())
}

fn press(h: &mut Harness<'static, Box<PhotocraftApp>>, name: &str) {
    let at = h.query_all_by_label(name).min_by(|a, b| a.rect().top().total_cmp(&b.rect().top())).unwrap_or_else(|| panic!("{name} shows")).rect().center();
    h.event(Event::PointerMoved(at));
    h.run_steps(1);
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.run_steps(1);
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

#[test]
fn the_tint_matches_the_measured_screen_colours() {
    let magenta = SelectionOverlayColor::Magenta;
    // Fully selected white, black, grey 128 and red, and black at selection value 128.
    for (value, under, measured) in [
        (255, [255, 255, 255], [245, 164, 208]),
        (255, [0, 0, 0], [130, 49, 93]),
        (255, [128, 128, 128], [187, 107, 151]),
        (255, [220, 30, 30], [229, 63, 107]),
        (128, [0, 0, 0], [65, 25, 47]),
    ] {
        let got = shown(magenta, value, under);
        assert!(near(got, measured), "selection {value} over {under:?}: {got:?}, measured {measured:?}");
    }
    assert_eq!(shown(magenta, 0, [12, 34, 56]), [12, 34, 56], "unselected pixels keep their colours");
    // Every colour uses the same alpha: fully selected black shows 140/255 of the colour.
    for color in SelectionOverlayColor::ALL {
        let expected = color.rgb().map(|c| (f32::from(c) * 140.0 / 255.0).round() as i32);
        assert!(near(shown(color, 255, [0, 0, 0]), expected), "{color:?} over black");
    }
}

#[test]
fn the_tint_replaces_the_ants_only_while_the_selection_brush_is_active() {
    let mut app = app();
    app.run("select.rect", json!({"x": 100, "y": 100, "width": 200, "height": 150})).unwrap();
    assert_eq!(selection_look(&app, 0), (None, true), "the Selection Brush tints a selection made by another tool, without ants");
    app.ui.tool = Tool::RectMarquee;
    assert_eq!(selection_look(&app, 0), (Some((0, 0)), false), "another tool shows the ants of the same selection");
    app.ui.tool = Tool::SelectionBrush;
    assert_eq!(selection_look(&app, 0), (None, true), "picking the Selection Brush again tints it");
    app.ui.view.show.selection_edges = false;
    assert_eq!(selection_look(&app, 0), (None, false), "with Selection Edges off nothing shows, as before");
}

#[test]
fn the_canvas_draws_the_tint_and_follows_every_selection_change() {
    let mut h = harness();
    let tint_shown = |h: &Harness<'_, Box<PhotocraftApp>>| h.query_all_by_label_contains("Selection Brush overlay").next().is_some();
    assert!(!tint_shown(&h), "no selection, no tint");
    let revision = |app: &PhotocraftApp| {
        let st = app.session.active().unwrap();
        st.doc
            .selection
            .as_ref()
            .map(|s| SelectionTint::new(s, [st.doc.size.width, st.doc.size.height], app.ui.tool_options.selection_brush_overlay).revision())
    };
    h.state_mut().run("select.rect", json!({"x": 100, "y": 100, "width": 200, "height": 150})).unwrap();
    h.run_steps(3);
    assert!(tint_shown(&h), "a selection shows as the tint");
    let mut last = revision(h.state());
    for step in ["select.all", "edit.undo", "select.inverse"] {
        h.state_mut().run(step, json!({})).unwrap();
        h.run_steps(2);
        let now = revision(h.state());
        assert_ne!(now, last, "{step} redraws the tint");
        last = now;
    }
    h.state_mut().run("select.deselect", json!({})).unwrap();
    h.run_steps(3);
    assert!(!tint_shown(&h), "Deselect leaves no tint behind");
    h.state_mut().run("select.all", json!({})).unwrap();
    let before = revision(h.state());
    h.state_mut().ui.tool_options.selection_brush_overlay = SelectionOverlayColor::Blue;
    assert_ne!(revision(h.state()), before, "a new colour redraws the tint");
}

#[test]
fn the_gear_opens_overlay_option_with_the_thirteen_colours_and_keyboard_access() {
    let mut h = harness();
    assert!(h.query_by_label("Color:").is_none(), "closed at first");
    press(&mut h, "Overlay Option");
    assert!(h.query_by_label_contains("Color:").is_some(), "the popup holds the Color dropdown");
    let focused = focused_name(&h).unwrap_or_default();
    assert!(focused.starts_with("Color:"), "the focus moves into the popup: {focused}");
    let shown = h
        .query_all_by_label_contains("Color:")
        .map(|n| format!("{} {}", n.accesskit_node().label().unwrap_or_default(), n.accesskit_node().value().unwrap_or_default()))
        .collect::<Vec<_>>()
        .join(" | ");
    assert!(shown.contains("Magenta"), "Magenta is the default and named in text: {shown}");

    // The list, in the measured order: the rows it shows, then End scrolls to the last.
    press(&mut h, "Color:");
    let listed = |h: &Harness<'static, Box<PhotocraftApp>>| {
        let mut rows: Vec<(f32, usize)> = SelectionOverlayColor::ALL
            .iter()
            .enumerate()
            .filter_map(|(at, c)| h.query_all_by_label(c.name()).find(|n| n.accesskit_node().role() == Role::ListBoxOption).map(|n| (n.rect().top(), at)))
            .collect();
        rows.sort_by(|a, b| a.0.total_cmp(&b.0));
        rows.into_iter().map(|(_, at)| at).collect::<Vec<_>>()
    };
    let first = listed(&h);
    assert!(first.len() >= 8 && first.contains(&6), "the open list shows Magenta among its rows: {first:?}");
    assert!(first.windows(2).all(|w| w[1] == w[0] + 1), "the rows follow the measured order: {first:?}");
    // The keys reach every row: End goes to the last, Enter picks it and recolours at once.
    h.key_press(egui::Key::End);
    h.run_steps(2);
    assert!(listed(&h).contains(&12), "End scrolls to Black");
    h.key_press(egui::Key::Enter);
    h.run_steps(3);
    assert_eq!(h.state().ui.tool_options.selection_brush_overlay, SelectionOverlayColor::Black, "a pick recolours at once");

    // Escape closes the popup without a trap.
    for _ in 0..2 {
        if h.query_by_label("Color:").is_some() {
            h.key_press(egui::Key::Escape);
            h.run_steps(3);
        }
    }
    assert!(h.query_by_label("Color:").is_none(), "Escape closes the popup");
}

#[test]
fn ui_set_inspect_and_reset_tool_reach_the_colour() {
    let mut app = app();
    assert_eq!(overlay_color(&mut app), "magenta", "Magenta by default");
    let r = control(&mut app, "ui.set", json!({"selectionBrush": {"overlayColor": "plaid"}}));
    assert_ne!(r["ok"], true, "an unknown colour is refused: {r}");
    assert_eq!(overlay_color(&mut app), "magenta", "a refusal changes nothing");
    let r = control(&mut app, "ui.set", json!({"selectionBrush": {"overlayColor": "seafoam"}}));
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(overlay_color(&mut app), "seafoam");
    assert_eq!(app.ui.tool_options.selection_brush_overlay, SelectionOverlayColor::Seafoam, "the bar shows it");
    let ctx = app.ctx().clone();
    crate::menus::invoke(&mut app, &ctx, "tool.reset", json!({"confirmed": true})).unwrap();
    assert_eq!(overlay_color(&mut app), "magenta", "Reset Tool restores Magenta");
}
