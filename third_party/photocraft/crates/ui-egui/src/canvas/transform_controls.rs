use super::PhotocraftApp;
use super::tools::selection::floating_outline;
use crate::state::Tool;
use craft::behavior::EditEvent;
use craft::behavior::geometry::quad::{BoxPart, BoxRules, BoxState, TransformMode};
use craft::behavior::kurbo::{self, BezPath};
use craft::draw::ui::transform::{RotateZone, TransformBox, TransformEdit};
use craft::ui::contract::{Bind, Props as _, Show as _};

// The hit-zone tests (`transform_hit_zone_tests.rs`, tools-w31) read `super::*`.
#[cfg(test)]
#[allow(unused_imports)]
use super::{Color32, LayerContent, Pos2, Rect, Stroke, Vec2, vec2};

/// View › Show › Layer Edges: a closed subpath for each targeted layer's content bounds.
/// During a Move drag the outline follows the offset of the displayed pixels (#2413).
pub(crate) fn layer_edges(app: &PhotocraftApp, idx: usize) -> Option<BezPath> {
    if !app.ui.view.shows(app.ui.view.show.layer_edges) {
        return None;
    }
    let st = app.session.documents().get(idx)?;
    let mut path = BezPath::new();
    for &id in st.selected_layers() {
        if st.doc.is_background(id) {
            continue;
        }
        let Some(layer) = st.doc.layer(id) else { continue };
        let bounds = match layer.surface() {
            Some(surface) => photocraft_compose::bounds::content_bounds(surface),
            None if layer.visible => photocraft_compose::layer_bounds(layer, st.doc.bounds()),
            None => continue,
        };
        if bounds.is_empty() {
            continue;
        }
        let (dx, dy) = crate::move_ui::shown_layer_offset(app, st.doc.id, st.revision, id).unwrap_or((0, 0));
        let b = bounds.translate(dx, dy);
        let (x0, y0, x1, y1) = (f64::from(b.x0), f64::from(b.y0), f64::from(b.x1), f64::from(b.y1));
        path.move_to((x0, y0));
        path.line_to((x1, y0));
        path.line_to((x1, y1));
        path.line_to((x0, y1));
        path.close_path();
    }
    (!path.elements().is_empty()).then_some(path)
}

#[cfg(test)]
/// The layers Move › Show Transform Controls frames: every selected layer, the Background too when
/// it is among several (a handle drag then refuses, [`begin_controls`]), but not the Background
/// alone (#11101) unless a selection frames its pixels, as Free Transform then takes them.
/// A corner radius drag hides the box, as in Photoshop. So does View › Extras (⌘H, #6699): the
/// controls are an Extra, hidden and inert until Extras comes back, while Show Transform Controls
/// keeps its setting.
pub(crate) fn frame_layers(app: &PhotocraftApp) -> Vec<&photocraft_doc::Layer> {
    framed_layers(app, false)
}

/// [`frame_layers`], with `pressed` keeping the frame while a canvas control holds a press: the
/// press that began on the controls' own box is one, and [`begin_controls`] still frames its layers.
fn framed_layers(app: &PhotocraftApp, pressed: bool) -> Vec<&photocraft_doc::Layer> {
    if app.ui.tool != Tool::Move
        || !app.ui.tool_options.move_show_transform
        || !app.ui.view.extras
        || app.ui.transform.is_some()
        || app.canvas_tools.mover.dragging()
        || (!pressed && crate::shape_controls::editing(app))
    {
        return Vec::new();
    }
    let Some(st) = app.session.active() else { return Vec::new() };
    let selected = st.selected_layers();
    let several = selected.len() > 1;
    let framed_pixels = st.doc.selection.is_some();
    // With a selection, a lone layer that moves whole (shape, type) shows no box, as in the
    // reference application: a drag on it moves it, and the selection with it (#21860).
    if framed_pixels && !several && selected.iter().filter_map(|&id| st.doc.layer(id)).any(photocraft_engine::transform_cmds::moves_whole) {
        return Vec::new();
    }
    selected.iter().filter_map(|&id| st.doc.layer(id)).filter(|l| several || framed_pixels || !crate::doc_props_ui::is_background(&st.doc, l)).collect()
}

/// Move tool › Show Transform Controls: the boxes Free Transform would open on the selected
/// layers, joined into one, in document units.
pub(crate) fn frame(app: &PhotocraftApp) -> Option<kurbo::Rect> {
    framed(app, false)
}

fn framed(app: &PhotocraftApp, pressed: bool) -> Option<kurbo::Rect> {
    let st = app.session.active()?;
    let layers = framed_layers(app, pressed);
    let b = layers.iter().map(|l| photocraft_engine::transform_cmds::transform_frame(&st.doc, l)).filter(|b| !b.is_empty()).reduce(|a, b| a.union(&b))?;
    // Floating selected pixels are framed by their outline, as their ants are (#7538), not by the
    // selection they were cut with; a frame round other selected layers too keeps them all.
    let alone = matches!(layers.as_slice(), [l] if photocraft_engine::float_cmds::floating(st).is_some_and(|f| f.layer == l.id));
    let b = app.session.active_index().filter(|_| alone).and_then(|idx| floating_outline(app, idx)).map_or(b, |o| o.content_bounds());
    let (dx, dy) = crate::move_ui::floating_offset(app).unwrap_or((0, 0));
    let b = b.translate(dx, dy);
    if b.is_empty() {
        return None;
    }
    Some(kurbo::Rect::new(f64::from(b.x0), f64::from(b.y0), f64::from(b.x1), f64::from(b.y1)))
}

/// What the Move tool's controls last read of a smart object's box, and the document state, layer and
/// revision they read it at ([`placed_controls`]).
pub(crate) struct PlacedBoxMemo {
    key: (photocraft_doc::DocId, u64, photocraft_doc::LayerId),
    shown: Option<([f64; 4], [[f64; 2]; 4])>,
}

/// The box over the single framed smart object: its source rect and where its placement puts it
/// (`smart_cmds::placed_box`), as Free Transform opens it. `None` for several layers, floating pixels
/// and any other layer. Reading the source's bounds can decode it (an SVG every time), so the answer is
/// kept for the document revision and layer it was read at.
fn placed_controls(app: &mut PhotocraftApp) -> Option<([f64; 4], [[f64; 2]; 4])> {
    let (key, shown) = {
        let st = app.session.active()?;
        let layers = framed_layers(app, false);
        let [layer] = layers.as_slice() else { return None };
        if photocraft_engine::float_cmds::floating(st).is_some() {
            return None;
        }
        // A linked layer's box frames its whole link group, as Free Transform's does (`begin`).
        let targets = photocraft_engine::transform_cmds::selection_targets(st);
        if photocraft_engine::transform_cmds::box_targets(&st.doc, &targets) != [layer.id] {
            return None;
        }
        let key = (st.doc.id, st.revision, layer.id);
        if let Some(memo) = app.placed_box_memo.as_ref().filter(|memo| memo.key == key) {
            return memo.shown;
        }
        (key, photocraft_engine::smart_cmds::placed_box(&st.doc, layer))
    };
    app.placed_box_memo = Some(PlacedBoxMemo { key, shown });
    shown
}

/// The frame and starting box of the Move tool's controls: a smart object's own bounds and its
/// placement ([`placed_controls`]), else `bounds` (what [`frame`] returned) as an upright box.
pub(crate) fn box_start(app: &mut PhotocraftApp, bounds: kurbo::Rect) -> (kurbo::Rect, BoxState) {
    match placed_controls(app) {
        Some((source, quad)) => (kurbo::Rect::new(source[0], source[1], source[2], source[3]), crate::state::placed_state(quad)),
        None => (bounds, BoxState::from_rect(bounds)),
    }
}

/// The reference application's alert when a Move-tool transform control is dragged on a frame
/// that holds the Background among other layers (measured, #11101).
pub(crate) const CONTROLS_LOCKED: &str = "Could not transform because the layer is locked.";

/// What a press on the Move tool's transform controls did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ControlsPress {
    /// Not on a control, or no session could start: the press is the Move tool's.
    Missed,
    /// A Free Transform session started; the press goes on to drive it.
    Started,
    /// Refused with the locked-layer alert: the press goes nowhere else (#11101).
    Refused,
}

/// Enter the existing Free Transform session on the first `Begin` of the controls' box: on every
/// selected layer, as the frame shows them (#6501). With the Background among them it shows the
/// locked-layer alert and changes nothing (#11101).
pub(crate) fn begin_controls(app: &mut PhotocraftApp, ctx: &egui::Context) -> ControlsPress {
    if framed(app, true).is_none() {
        return ControlsPress::Missed;
    }
    let background = app.session.active().is_some_and(|st| photocraft_engine::transform_cmds::background_among(&st.doc, st.selected_layers()).is_some());
    if background {
        // PLAN: assumed `dialogs::alerts::alert(app: &mut PhotocraftApp, message: &str)` (dialogs-w21).
        crate::dialogs::alerts::alert(app, tl!(CONTROLS_LOCKED));
        return ControlsPress::Refused;
    }
    match crate::transform_tool::begin_from_controls(app, ctx) {
        Ok(()) => ControlsPress::Started,
        Err(e) => {
            app.ui.status = e;
            ControlsPress::Missed
        }
    }
}

/// The Move tool's transform box in the accessibility tree.
const CONTROLS_LABEL: &str = "Transform controls";

/// The measured 100%-zoom zones, in screen points. Smaller boxes keep their original zones:
/// opposing 23.5-pixel outer reaches must fit without overlapping. Other zooms and rotated views
/// were not measured. Pixel distances divide by the display scale, not the document zoom.
/// Half-pixel boundaries treat opposite sides symmetrically: integer offsets 0..=7 belong to
/// the corner, 8..=10 to the edge, 11..=23 to rotation, and 24 and beyond to Move.
fn measured_bands(view: &craft::behavior::CanvasView, start: kurbo::Rect, pixels_per_point: f32) -> Option<[f32; 4]> {
    ((view.zoom * f64::from(pixels_per_point) - 1.0).abs() < 1e-6
        && view.rotation == 0.0
        && view.aspect == 1.0
        && start.width() > 47.0
        && start.height() > 47.0
        && pixels_per_point.is_finite()
        && pixels_per_point > 0.0)
        .then(|| [10.5, 10.5, 7.5, 23.5].map(|pixels| pixels / pixels_per_point))
}

/// The Move tool's controls box: `start` and `state` from [`box_start`], with the measured zones
/// ([`measured_bands`]) sized on the frame's on-canvas `bounds`.
fn controls_box(
    app: &PhotocraftApp,
    start: kurbo::Rect,
    state: BoxState,
    bounds: kurbo::Rect,
    view: &craft::behavior::CanvasView,
    pixels_per_point: f32,
    id: egui::Id,
) -> TransformBox<'static> {
    let settings = crate::transform_tool::settings(app);
    let rules = BoxRules::in_mode(TransformMode::Free).with_scale(settings.scale_rule()).with_aspect_linked(settings.aspect_linked);
    let control = TransformBox::new(CONTROLS_LABEL, Bind::given(state), start, 0.0)
        .rules(rules)
        .rotate_zone(RotateZone::Band)
        .reference_point(true)
        .inside_moves(false)
        .session_arrows(false)
        .id(id);
    if let Some([inside, outside, corner, rotate]) = measured_bands(view, bounds, pixels_per_point) {
        control.control_bands(inside, outside, corner, rotate)
    } else {
        control
    }
}

/// Move › Show Transform Controls over the canvas body `rect`: a `TransformBox` on [`frame`] whose inside and outside
/// (past the corner rotate bands) and arrow keys stay the Move tool's. Its centre is the reference point: a drag there
/// moves the point in a Free Transform session, not the layer (measured, #18161). Its first `Begin` runs [`begin_controls`]; once
/// a session starts, this pass's box events go to the session, and from the next pass the session's
/// `TransformOverlay`, given the same [`box_id`](crate::transform_tool::box_id), carries the drag on.
pub(crate) fn show(app: &mut PhotocraftApp, ui: &mut egui::Ui, rect: egui::Rect, session_box_shown: bool) {
    if session_box_shown {
        return;
    }
    let Some(bounds) = frame(app) else { return };
    let (start, state) = box_start(app, bounds);
    let Some(space) = craft::ui::canvas::canvas_space(&craft::ui::runtime::env::Env::of(ui).view()) else { return };
    // The rules a new session starts with (`TransformSession::box_rules` in Free mode), so the drag reads the same
    // before and after the hand-off.
    let out = controls_box(app, start, state, bounds, &space.view, ui.ctx().pixels_per_point(), crate::transform_tool::box_id(ui)).show_at(ui, rect);
    if !out.edit.events.iter().any(|event| matches!(event, EditEvent::Begin { .. })) {
        return;
    }
    if begin_controls(app, ui.ctx()) != ControlsPress::Started {
        return;
    }
    let now = ui.input(|i| i.time);
    if let Some(t) = app.ui.transform.as_mut() {
        // The session's box hides its reference point unless the setting shows it, and a hidden point takes no part
        // of the press: show it, so the session's box carries a drag that began on the centre (#18161).
        if out.held == Some(BoxPart::Pivot) {
            t.session.apply(TransformEdit::ReferencePoint(true), now);
        }
        for event in out.edit.events.iter().cloned() {
            t.session.apply(TransformEdit::Box(event), now);
        }
    }
}

#[cfg(test)]
#[path = "../transform_hit_zone_tests.rs"]
mod hit_zone_tests;

#[cfg(test)]
#[path = "transform_controls_zone_tests.rs"]
mod transform_controls_zone_tests;
