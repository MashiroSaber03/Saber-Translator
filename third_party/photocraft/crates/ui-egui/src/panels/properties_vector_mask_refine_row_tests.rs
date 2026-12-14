//! #20900: the Properties › Masks Refine row on a vector mask and on a shape layer's path.
//! The row appears below Density and Feather like the pixel mask's; its controls cannot act on a
//! vector mask, so they are greyed and do nothing. The pixel-mask row keeps today's behaviour.

use super::*;
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_doc::LayerContent;
use serde_json::json;

/// The Refine row's three controls, by the labels the command catalogue gives them.
const SELECT_AND_MASK: &str = "Select and Mask…";
const COLOR_RANGE: &str = "Color Range…";
const INVERT_LABEL: &str = "Invert";

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Pixel,
    Vector,
    Shape,
}

/// A layer with a pixel mask AND a vector mask, so a stray edit of either surface shows up.
fn vector_session() -> photocraft_engine::Session {
    let mut session = photocraft_engine::Session::new();
    session.execute("file.new", json!({"width": 64, "height": 64})).unwrap();
    session.execute("layer.new.layer", json!({})).unwrap();
    session.execute("layer.layerMask.revealAll", json!({})).unwrap();
    session.execute("layer.vectorMask.revealAll", json!({})).unwrap();
    let gradient = |target: &str| json!({"from": [0, 0], "to": [63, 0], "colors": ["#000000", "#ffffff"], "target": target});
    session.execute("paint.gradient", gradient("pixels")).unwrap();
    session.execute("paint.gradient", gradient("mask")).unwrap();
    session
}

fn session_for(kind: Kind) -> photocraft_engine::Session {
    match kind {
        Kind::Vector => vector_session(),
        Kind::Pixel => {
            let mut session = photocraft_engine::Session::new();
            session.execute("file.new", json!({"width": 64, "height": 64})).unwrap();
            session.execute("layer.new.layer", json!({})).unwrap();
            session.execute("layer.layerMask.revealAll", json!({})).unwrap();
            let gradient = |target: &str| json!({"from": [0, 0], "to": [63, 0], "colors": ["#000000", "#ffffff"], "target": target});
            session.execute("paint.gradient", gradient("pixels")).unwrap();
            session.execute("paint.gradient", gradient("mask")).unwrap();
            session
        }
        Kind::Shape => {
            let mut session = photocraft_engine::Session::new();
            session.execute("file.new", json!({"width": 64, "height": 64})).unwrap();
            session.execute("shape.create", json!({"kind": "rect", "rect": [16, 16, 32, 32]})).unwrap();
            session
        }
    }
}

/// The Properties panel over a session, drawn in the Pro theme, with the panel targeting `kind`.
fn harness(kind: Kind) -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(session_for(kind), crate::Services::default());
    app.ui.mask_target = kind == Kind::Pixel;
    app.ui.vector_mask_target = kind == Kind::Vector;
    let mut h = Harness::builder()
        .with_context(app.ctx().clone())
        .with_size(vec2(800.0, 1600.0))
        .with_step_dt(1.0 / 60.0)
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| crate::panels::properties::panel(app, ui), app);
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    frames(&mut h, 4);
    h
}

/// `n` frames as the app's frame runs them: the command states and catalog are published before the input
/// (a command button's label and enablement), and the commands the frame fired run after it.
fn frames(h: &mut Harness<'_, Box<PhotocraftApp>>, n: usize) {
    for _ in 0..n {
        let ctx = h.ctx.clone();
        h.state_mut().framework_before_input(&ctx);
        h.step();
        h.state_mut().framework_before_input(&ctx);
        crate::shortcuts::handle(h.state_mut(), &ctx);
    }
}

fn history(h: &Harness<'_, Box<PhotocraftApp>>) -> usize {
    h.state().session.active().unwrap().history.past_len()
}

/// The node of the Refine control `label`; fails the test when the row is not there at all.
fn control(h: &Harness<'_, Box<PhotocraftApp>>, label: &str) -> bool {
    h.query_all_by_label(label).next().is_some()
}

/// Document-wide row of mask coverage (`of_mask`) or of the layer's own red channel across the middle.
fn row(h: &Harness<'_, Box<PhotocraftApp>>, of_mask: bool) -> Vec<f32> {
    let s = h.state().session.active().unwrap();
    let layer = s.doc.layer(s.active_layer.unwrap()).unwrap();
    let surface = if of_mask { &layer.mask.as_ref().unwrap().surface } else { layer.surface().unwrap() };
    (0..64).map(|x| surface.sample_channel(x, 32, 0)).collect()
}

/// The vertical centre of the widget the panel shows for `label`, for the row's place and layout.
fn centre_y(h: &Harness<'_, Box<PhotocraftApp>>, label: &str) -> f32 {
    let node = h.query_all_by_label(label).next().unwrap_or_else(|| panic!("no {label} in the panel"));
    node.rect().center().y
}

/// Done-when 1: the Refine row is drawn for a vector mask and for a shape layer's path, below
/// Density and Feather, as one row.
#[test]
fn the_refine_row_is_drawn_below_density_and_feather_for_vector_and_shape() {
    for kind in [Kind::Vector, Kind::Shape] {
        let h = harness(kind);
        for label in ["Density", "Feather", SELECT_AND_MASK, COLOR_RANGE, INVERT_LABEL] {
            assert!(control(&h, label), "{kind:?}: no {label} in Properties");
        }
        let feather = centre_y(&h, "Feather");
        let row = centre_y(&h, SELECT_AND_MASK);
        assert!(row > feather, "{kind:?}: the Refine row (y {row}) is not below Feather (y {feather})");
        let other = centre_y(&h, INVERT_LABEL);
        assert!((row - other).abs() < 1.0, "{kind:?}: the Refine controls are not one row: {row} vs {other}");
    }
}

/// Done-when 2: in that row Select and Mask… and Color Range… are greyed and reported
/// unavailable to assistive technology.
#[test]
fn the_vector_refine_row_greys_select_and_mask_and_color_range() {
    for kind in [Kind::Vector, Kind::Shape] {
        let h = harness(kind);
        for label in [SELECT_AND_MASK, COLOR_RANGE] {
            let node = h.query_all_by_label(label).next().unwrap_or_else(|| panic!("{kind:?}: no {label}"));
            assert!(node.accesskit_node().is_disabled(), "{kind:?}: {label} is not greyed out");
        }
    }
}

/// Done-when 3: Invert in that row never edits the layer's pixels or its pixel mask. Its vector
/// action is *not measured*, so it is greyed too until a measurement says otherwise.
#[test]
fn the_vector_refine_row_never_edits_the_layer_or_its_pixel_mask() {
    let mut h = harness(Kind::Vector);
    let (pixels_before, mask_before) = (row(&h, false), row(&h, true));
    assert!(mask_before[8] < mask_before[56], "the pixel mask must vary across the document");
    let steps = history(&h);
    for label in [SELECT_AND_MASK, COLOR_RANGE, INVERT_LABEL] {
        let node = h.query_all_by_label(label).next().unwrap_or_else(|| panic!("no {label}"));
        assert!(node.accesskit_node().is_disabled(), "{label} is live on a vector mask");
        node.click();
        frames(&mut h, 3);
        assert_eq!(row(&h, false), pixels_before, "{label} changed the layer's pixels");
        assert_eq!(row(&h, true), mask_before, "{label} changed the layer's pixel mask");
        assert_eq!(history(&h), steps, "{label} left a history step");
    }
    let open = h.state().framework.dialogs.open_dialogs().iter().any(|d| d.key.as_deref() == Some("select.selectAndMask"));
    assert!(!open, "a greyed Select and Mask… opened its workspace");
}

/// Done-when 4: the pixel-mask Refine row keeps today's behaviour, live and editing the mask only.
#[test]
fn the_pixel_mask_refine_row_stays_live() {
    let mut h = harness(Kind::Pixel);
    for label in [SELECT_AND_MASK, COLOR_RANGE, INVERT_LABEL] {
        let node = h.query_all_by_label(label).next().unwrap_or_else(|| panic!("no {label}"));
        assert!(!node.accesskit_node().is_disabled(), "the pixel mask's {label} is greyed");
    }
    let (pixels_before, mask_before) = (row(&h, false), row(&h, true));
    let steps = history(&h);
    h.query_all_by_label(INVERT_LABEL).next().unwrap().click();
    frames(&mut h, 3);
    for (x, (before, after)) in mask_before.iter().zip(row(&h, true)).enumerate() {
        assert!((1.0 - before - after).abs() < 0.01, "mask at x={x}: {before} should invert to {}, got {after}", 1.0 - before);
    }
    assert_eq!(row(&h, false), pixels_before, "the layer's pixels must not be touched");
    assert_eq!(history(&h), steps + 1, "one undoable step");
    h.query_all_by_label(SELECT_AND_MASK).next().unwrap().click();
    frames(&mut h, 3);
    let open = h.state().framework.dialogs.open_dialogs().iter().any(|d| d.key.as_deref() == Some("select.selectAndMask"));
    assert!(open, "the pixel mask's Select and Mask… opened nothing");
}

/// A shape layer's own Density, read from its shape content.
fn shape_density(h: &Harness<'_, Box<PhotocraftApp>>) -> f32 {
    let s = h.state().session.active().unwrap();
    match &s.doc.layer(s.active_layer.unwrap()).unwrap().content {
        LayerContent::Shape(sh) => sh.density,
        other => panic!("not a shape: {}", other.kind_name()),
    }
}

/// Drags the slider named `label` through `fractions` of its track, pressing at the first and releasing at the last.
fn drag(h: &mut Harness<'_, Box<PhotocraftApp>>, label: &str, fractions: &[f32]) {
    let r = h
        .query_all_by_role(egui::accesskit::Role::Slider)
        .find(|n| n.accesskit_node().label().as_deref() == Some(label))
        .unwrap_or_else(|| panic!("no {label} slider"))
        .rect();
    let pos = |f: f32| egui::pos2(r.left() + 7.0 + (r.width() - 14.0) * f, r.center().y);
    let start = pos(fractions[0]);
    h.hover_at(start);
    frames(h, 1);
    h.event(egui::Event::PointerButton { pos: start, button: egui::PointerButton::Primary, pressed: true, modifiers: egui::Modifiers::NONE });
    frames(h, 1);
    for &f in &fractions[1..] {
        h.hover_at(pos(f));
        frames(h, 1);
    }
    h.event(egui::Event::PointerButton {
        pos: pos(*fractions.last().unwrap()),
        button: egui::PointerButton::Primary,
        pressed: false,
        modifiers: egui::Modifiers::NONE,
    });
    frames(h, 3);
}

/// The greyed row does not disturb the shape section it sits under: dragging its Density still runs
/// `layer.vectorMask.edit` on the shape's own path, as one undo step, and leaves no pixel mask.
#[test]
fn the_shape_section_keeps_editing_its_path() {
    let mut h = harness(Kind::Shape);
    let steps = history(&h);
    assert_eq!(shape_density(&h), 1.0, "a fresh shape starts at Density 100 %");
    drag(&mut h, "Density", &[1.0, 0.8, 0.5]);
    assert!((shape_density(&h) - 0.5).abs() < 0.02, "shape density {}", shape_density(&h));
    assert_eq!(history(&h), steps + 1, "one undo step for the drag");
    let s = h.state().session.active().unwrap();
    let layer = s.doc.layer(s.active_layer.unwrap()).unwrap();
    assert!(matches!(layer.content, LayerContent::Shape(_)), "the layer stopped being a shape");
    assert!(layer.mask.is_none(), "the drag made a pixel mask instead of editing the path");
    assert!(layer.vector_mask.is_none(), "the drag made a vector mask instead of editing the path");
}
