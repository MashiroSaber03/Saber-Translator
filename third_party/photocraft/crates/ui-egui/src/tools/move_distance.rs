//! Smart Guides › measuring distances, as in Photoshop (#4946): with Smart Guides on (View › Show
//! › Smart Guides, Extras on) and the Move tool, holding ⌘ (Ctrl off the Mac) with no button down
//! and hovering another layer shows the distances between the selected layers' bounds and that
//! layer's, as lines labelled with the value in the ruler unit. Over empty canvas (or the
//! Background) the distances run to the canvas edges instead, each ending there in an open arrowhead
//! (#19848); over the selection itself (or a
//! layer in a selected group) nothing shows (#16861). While an
//! ⌥-drag duplicates the layers, the distance between the original and the copy shows.
//!
//! It's an overlay only: nothing changes in the document and there is no command or History
//! state. The hovered layer is the one a click there would Auto-Select
//! (`pick_cmds::move_auto_select_target`), cached per document revision, selection and pointer pixel,
//! so a pointer resting on the canvas costs nothing per frame. The snapped lines of a move are the
//! tool host's; this overlay draws only the distances, their dotted extension lines and the outlines of
//! what they measure (the hovered layer or the canvas, or the ⌥-drag's original and copy, #16860).

use craft::behavior::Axis;
use craft::behavior::kurbo::{Point, Rect};
use craft::draw::ui::measure::box_distances;
use craft::ui::canvas::{CanvasSpace, tool_pass};
use craft::ui::canvas_controls::{Measure, SmartGuides};
use craft::ui::contract::Show as _;
use craft::ui::primitives::{RectSide, Rule};
use craft::ui::runtime::env::Env;
use craft::ui::style::{RuleLook, RuleWidth, rgba_color};
use egui::emath::GuiRounding as _;
use photocraft_doc::{DocId, LayerId};
use photocraft_engine::snap::union;

use crate::PhotocraftApp;
use crate::canvas::document_display::CanvasHost;
use crate::state::Tool;

/// The last answer: the boxes measured with the pointer at `at` on that revision and selection.
pub(crate) struct Cache {
    doc: DocId,
    revision: u64,
    at: [i32; 2],
    group: bool,
    selected: Vec<LayerId>,
    selected_bounds: Option<[f64; 4]>,
    boxes: Option<([f64; 4], [f64; 4])>,
    /// The second box is the canvas: no other layer is under the pointer.
    to_canvas: bool,
}

/// The selected layers' box and the box to measure it to with the pointer at `at` (document px):
/// the layer a click there would Auto-Select, or the canvas where that is no other layer.
/// `None` when that layer is part of the selection.
fn boxes(app: &mut PhotocraftApp, at: [f64; 2]) -> Option<([f64; 4], [f64; 4])> {
    if !at[0].is_finite() || !at[1].is_finite() {
        return None;
    }
    let at = [at[0].floor() as i32, at[1].floor() as i32];
    let group = app.ui.tool_options.move_target == "group";
    let st = app.session.active()?;
    let selected = st.selected_layers();
    let (doc, revision) = (st.doc.id, st.revision);
    if let Some(c) = app.move_distance.as_ref().filter(|c| c.doc == doc && c.revision == revision && c.at == at && c.group == group && c.selected == selected) {
        return c.boxes;
    }
    let d = &st.doc;
    let a = union(selected.iter().filter(|id| !d.is_background(**id)).filter_map(|id| crate::snap_ui::tree_rect(d, *id)));
    let canvas = [0.0, 0.0, d.size.width as f64, d.size.height as f64];
    let hovered = photocraft_engine::pick_cmds::move_auto_select_target(d, at[0], at[1], group).filter(|id| !d.is_background(*id));
    // The selection itself (or a layer in a selected group) isn't another layer: nothing to measure.
    let on_selection = hovered.is_some_and(|id| selected.iter().any(|s| *s == id || d.path_of(id).zip(d.path_of(*s)).is_some_and(|(p, q)| p.starts_with(&q))));
    let target = hovered.and_then(|id| crate::snap_ui::tree_rect(d, id));
    let boxes = a.filter(|_| !on_selection).map(|a| (a, target.unwrap_or(canvas)));
    let to_canvas = target.is_none();
    app.move_distance = Some(Cache { doc, revision, at, group, selected: selected.to_vec(), selected_bounds: a, boxes, to_canvas });
    boxes
}

fn rect([x0, y0, x1, y1]: [f64; 4]) -> Rect {
    Rect::new(x0, y0, x1, y1)
}

/// Whether the measurement `current` gave last runs to the canvas: ⌘ over empty canvas, not an ⌥-drag.
fn to_canvas(app: &PhotocraftApp) -> bool {
    duplicate_drag(app).is_none() && app.move_distance.as_ref().is_some_and(|cache| cache.to_canvas)
}

/// A distance to the canvas `canvas` ends in an open arrowhead where it meets a canvas edge, its tip on the edge
/// (#19848); its other end keeps the cap.
fn canvas_edge_heads(measure: Measure, canvas: Rect) -> Measure {
    let level = measure.a.y == measure.b.y;
    let on_edge = |p: Point| if level { p.x == canvas.x0 || p.x == canvas.x1 } else { p.y == canvas.y0 || p.y == canvas.y1 };
    let (start, end) = (on_edge(measure.a), on_edge(measure.b));
    let measure = if start { measure.with_start_arrowhead() } else { measure };
    if end { measure.with_end_arrowhead() } else { measure }
}

/// What to measure now: the ⌥-drag's original and copy while it duplicates, else, with ⌘ held
/// (`command`) and no button down (`pressed`), the selection and what's under the pointer `at`.
/// `None` when Smart Guides are off or another tool is current.
pub(crate) fn current(app: &mut PhotocraftApp, at: Option<[f64; 2]>, command: bool, pressed: bool) -> Option<(Rect, Rect)> {
    if app.ui.tool != Tool::Move || !app.ui.view.shows(app.ui.view.show.smart_guides) || app.ui.transform.is_some() {
        return None;
    }
    if let Some(pair) = duplicate_drag(app) {
        return Some(pair);
    }
    // A button down covers a canvas drag and a guide drag alike.
    if !command || pressed {
        return None;
    }
    let (a, b) = boxes(app, at?)?;
    Some((rect(a), rect(b)))
}

/// An ⌥-drag that has duplicated the layers: the original's box and the copy's where it is now.
fn duplicate_drag(app: &PhotocraftApp) -> Option<(Rect, Rect)> {
    if !crate::move_mods::duplicated(app) {
        return None;
    }
    let (r, d) = app.canvas_tools.mover.dragged_box()?;
    Some((rect(r), rect([r[0] + d[0], r[1] + d[1], r[2] + d[0], r[3] + d[1]])))
}

/// Bounds of the single selected layer at actual size, independent of the hover measurement's target.
fn selected_outline_bounds(app: &PhotocraftApp, space: CanvasSpace, canvas: egui::Id, hover: egui::Pos2) -> Option<egui::Rect> {
    if app.ui.tool != Tool::Move
        || !app.ui.view.shows(app.ui.view.show.smart_guides)
        || app.ui.transform.is_some()
        || duplicate_drag(app).is_some()
        || !space.view.rect.contains(hover)
    {
        return None;
    }
    let idx = app.session.active_index()?;
    if canvas != CanvasHost::primary(app, idx).canvas_id() {
        return None;
    }
    let st = app.session.active()?;
    let [layer] = st.selected_layers() else { return None };
    if st.doc.is_background(*layer) {
        return None;
    }

    let ppp = space.pixels_per_point;
    let actual_size = |zoom: f64| (zoom * f64::from(ppp) - 1.0).abs() <= 1e-8;
    // Keep the measured 100% upright case, on displays with any interface scale.
    if !(ppp.is_finite() && ppp > 0.0 && actual_size(space.view.zoom) && actual_size(space.view.zoom_x()) && space.view.rotation.abs() < 1e-8) {
        return None;
    }
    let cache = app.move_distance.as_ref().filter(|cache| cache.doc == st.doc.id && cache.revision == st.revision && cache.selected == st.selected_layers())?;
    let bounds = cache.selected_bounds?;
    let bounds = egui::Rect::from_points(&space.view.quad(rect(bounds))).round_to_pixels(ppp);
    bounds.is_positive().then_some(bounds)
}

/// The outline of a measured object's bounds `r` (document px) on the canvas `space`: a hairline on the pixels each
/// edge's coordinate falls in, as the measuring lines through them, so the right and bottom edges sit on the pixels
/// just outside the object. A turned view outlines the turned box.
fn measured_outline(space: &CanvasSpace, r: Rect, color: egui::Color32) -> Vec<egui::Shape> {
    let ppp = space.pixels_per_point;
    if !(ppp.is_finite() && ppp > 0.0) {
        return Vec::new();
    }
    if space.view.rotation.abs() >= 1e-8 {
        return vec![egui::Shape::closed_line(space.view.quad(r).to_vec(), egui::Stroke::new(1.0 / ppp, color))];
    }
    let [p0, p1] = [Point::new(r.x0, r.y0), Point::new(r.x1, r.y1)].map(|p| space.view.to_screen(p));
    // The physical pixels the edges fall in, the far ones included.
    let pixel = |v: f32| (v * ppp).floor();
    let pixels = egui::Rect::from_min_max(egui::pos2(pixel(p0.x), pixel(p0.y)), egui::pos2(pixel(p1.x) + 1.0, pixel(p1.y) + 1.0));
    let rule = RuleLook { color, width: RuleWidth::Hairline };
    [RectSide::Top, RectSide::Bottom, RectSide::Left, RectSide::Right].into_iter().flat_map(|side| Rule::edge(&rule, pixels / ppp, side, ppp)).collect()
}

fn outline_shapes(bounds: egui::Rect, ppp: f32, color: egui::Color32) -> impl Iterator<Item = egui::Shape> {
    // Rule::edge puts the hairline just inside this expanded rect, on the pixel immediately outside the layer.
    let outside = bounds.expand(1.0 / ppp);
    let rule = RuleLook { color, width: RuleWidth::Hairline };
    [RectSide::Top, RectSide::Bottom, RectSide::Left, RectSide::Right].into_iter().flat_map(move |side| Rule::edge(&rule, outside, side, ppp))
}

/// Shows the measurements over the canvas `rect`, in the Smart Guides colour. `pointer` is the
/// screen hover position.
pub(crate) fn show(app: &mut PhotocraftApp, ui: &mut egui::Ui, canvas: egui::Rect, pointer: Option<egui::Pos2>) {
    let modifiers = craft::ui::runtime::pointer::mods(ui.ctx());
    // Alt reserves hover for duplication. An active duplicate drag still supplies its own distances.
    let measure_hover = modifiers.cmd && !modifiers.alt;
    let pressed = crate::canvas::tools::in_gesture(app);
    let at = pointer.and_then(|p| crate::canvas::document_display::doc_point_at(app, p)).map(|p| [p.x, p.y]);
    let measurement = current(app, at, measure_hover, pressed);
    let outline = if measure_hover && !pressed {
        let env = Env::of(ui);
        let hover = pointer.filter(|pos| ui.ctx().layer_id_at(*pos).is_none_or(|layer| layer == ui.layer_id()));
        tool_pass(&env.view()).and_then(|pass| {
            let space = pass.space?;
            let bounds = selected_outline_bounds(app, space, pass.id, hover?)?;
            Some((bounds, space.pixels_per_point, env.tokens.color.data.magenta))
        })
    } else {
        None
    };
    if outline.is_none() && measurement.is_none() {
        return;
    }
    let color = crate::snap_ui::smart_guide_color(app);
    if let Some((bounds, ppp, fallback)) = outline {
        let ink = color.map_or_else(|| rgba_color(fallback), |color| color.0);
        ui.painter().with_clip_rect(canvas).extend(outline_shapes(bounds, ppp, ink));
    }
    let Some((a, b)) = measurement else { return };
    // What is measured gets an outline: the hovered layer or the canvas, or both boxes of an ⌥-drag.
    let measured = if duplicate_drag(app).is_some() { vec![a, b] } else { vec![b] };
    let env = Env::of(ui);
    if let Some(space) = tool_pass(&env.view()).and_then(|pass| pass.space) {
        let ink = color.map_or_else(|| rgba_color(env.tokens.color.data.magenta), |color| color.0);
        let painter = ui.painter().with_clip_rect(canvas);
        for r in measured {
            painter.extend(measured_outline(&space, r, ink));
        }
    }
    let Some(st) = app.session.active() else { return };
    let (dpi, size) = (f64::from(st.doc.resolution_dpi), st.doc.size);
    let ur = &app.session.prefs().units_and_rulers;
    let edge_heads = to_canvas(app);
    let (lines, measures) = box_distances(a, b, |len, axis| {
        let extent = (match axis {
            Axis::X => size.width,
            _ => size.height,
        }) as f64;
        format!("{} {}", ur.format(len, dpi, extent), ur.rulers.suffix())
    });
    let measures: Vec<Measure> = if edge_heads { measures.into_iter().map(|m| canvas_edge_heads(m, b)).collect() } else { measures };
    let guides = SmartGuides::new(&lines, &measures);
    let guides = match color {
        Some(color) => guides.color(color),
        None => guides,
    };
    guides.show_at(ui, canvas);
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// The `snap_ui` test document: a target box at (300..350, 200..260) and the selected mover
    /// at (40..90, 40..80) on a 400×300 canvas.
    fn app_with_boxes() -> Box<PhotocraftApp> {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
        app.run("layer.new.layer", json!({"name": "target"})).unwrap();
        app.run("select.rect", json!({"x": 300, "y": 200, "width": 50, "height": 60})).unwrap();
        app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
        app.run("layer.new.layer", json!({"name": "mover"})).unwrap();
        app.run("select.rect", json!({"x": 40, "y": 40, "width": 50, "height": 40})).unwrap();
        app.run("edit.fill", json!({"color": "#0000ff"})).unwrap();
        app.run("select.deselect", json!({})).unwrap();
        app.ui.tool = Tool::Move;
        app.ui.view.extras = true;
        app.ui.view.show.smart_guides = true;
        app
    }

    #[test]
    fn command_hover_over_another_layer_measures_to_it() {
        let mut app = app_with_boxes();
        let revision = app.session.active().unwrap().revision;
        let mover = Rect::new(40.0, 40.0, 90.0, 80.0);
        let canvas = Rect::new(0.0, 0.0, 400.0, 300.0);
        let (a, b) = current(&mut app, Some([320.5, 230.0]), true, false).unwrap();
        assert_eq!((a, b), (mover, Rect::new(300.0, 200.0, 350.0, 260.0)));
        // Over empty canvas (the Background): to the canvas.
        assert_eq!(current(&mut app, Some([200.0, 150.0]), true, false), Some((mover, canvas)));
        // Only an overlay: the document didn't change.
        assert_eq!(app.session.active().unwrap().revision, revision);
        let target = app.session.active().unwrap().doc.layers.iter().find(|l| l.name == "target").unwrap().id;
        app.run("layer.setProps", json!({"layer": target.0, "locks": {"position": true}})).unwrap();
        assert_eq!(current(&mut app, Some([320.5, 230.0]), true, false), Some((mover, canvas)), "a position-locked target measures to the canvas");
    }

    #[test]
    fn nothing_without_command_smart_guides_or_the_move_tool() {
        let mut app = app_with_boxes();
        let at = Some([320.5, 230.0]);
        assert!(current(&mut app, at, true, false).is_some());
        // ⌘ not held, or a button down (⌘-click auto-selects, unchanged).
        assert_eq!(current(&mut app, at, false, false), None);
        assert_eq!(current(&mut app, at, true, true), None);
        assert_eq!(current(&mut app, None, true, false), None);
        // Smart Guides off, or Extras off.
        app.ui.view.show.smart_guides = false;
        assert_eq!(current(&mut app, at, true, false), None);
        app.ui.view.show.smart_guides = true;
        app.ui.view.extras = false;
        assert_eq!(current(&mut app, at, true, false), None);
        app.ui.view.extras = true;
        // Another tool.
        app.ui.tool = Tool::Brush;
        assert_eq!(current(&mut app, at, true, false), None);
        // Nothing to measure from: the Background is selected (the Move tool doesn't move it).
        app.ui.tool = Tool::Move;
        let bg = app.session.active().unwrap().doc.walk().first().unwrap().2.id;
        app.run("layer.select", json!({"layer": bg.0})).unwrap();
        assert_eq!(current(&mut app, at, true, false), None);
    }

    #[test]
    fn alt_drag_duplicate_measures_from_the_original_to_the_copy() {
        use crate::canvas::{ToolEvent, tool_event};
        let mut app = app_with_boxes();
        app.sync_views();
        let alt = egui::Modifiers { alt: true, ..Default::default() };
        tool_event(&mut app, ToolEvent::Down { x: 60.0, y: 60.0, pressure: 1.0 }, alt);
        tool_event(&mut app, ToolEvent::Move { x: 160.0, y: 60.0, pressure: 1.0 }, alt);
        // The copy sits 100 px right of the original; a button is down and ⌘ isn't held.
        let original = Rect::new(40.0, 40.0, 90.0, 80.0);
        let copy = Rect::new(140.0, 40.0, 190.0, 80.0);
        assert_eq!(current(&mut app, None, false, true), Some((original, copy)));
        tool_event(&mut app, ToolEvent::Up { x: 160.0, y: 60.0 }, alt);
        assert_eq!(current(&mut app, None, false, false), None);
    }
}

#[cfg(test)]
#[path = "move_distance_self_tests.rs"]
mod move_distance_self_tests;

#[cfg(test)]
#[path = "move_distance_selected_outline_tests.rs"]
mod move_distance_selected_outline_tests;

#[cfg(test)]
#[path = "move_distance_ctrl_alt_tests.rs"]
mod move_distance_ctrl_alt_tests;

#[cfg(test)]
#[path = "move_distance_outline_tests.rs"]
mod move_distance_outline_tests;

#[cfg(test)]
#[path = "move_distance_overlap_tests.rs"]
mod move_distance_overlap_tests;

#[cfg(test)]
#[path = "move_distance_one_axis_tests.rs"]
mod move_distance_one_axis_tests;

#[cfg(test)]
#[path = "smart_guides_canvas_edge_arrowheads_tests.rs"]
mod smart_guides_canvas_edge_arrowheads_tests;
