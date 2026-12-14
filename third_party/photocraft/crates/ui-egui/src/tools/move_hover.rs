//! Move tool › Show Highlight on Rollover (Preferences › Tools, on by default): hovering the canvas
//! outlines the layer or group the Auto-Select hit test finds. Show Transform Controls also allows
//! the outline while Auto-Select is off and no modifier is held. The hit test is the click's own
//! (`pick_cmds::move_auto_select_target`), so a type layer is outlined anywhere inside its text, as it
//! is picked there (#2591). The answer is cached per document revision and pointer pixel: a
//! pointer resting on the canvas costs nothing per frame. The active layer itself is never outlined.
//!
//! Show Previous / Next Layer Boundary (`]` / `[` with the Move tool, #18432) step the outline
//! through the layers under the pointer ([`step`]); a plain Auto-Select click then picks the layer
//! the outline shows ([`cycled_layer`]).

use craft::behavior::kurbo;
use craft::ui::canvas_controls::{HoverOutline, HoverShape};
use craft::ui::contract::Show as _;
use photocraft_doc::{DocId, Document, Layer, LayerContent, LayerId};
use photocraft_geom::Rect;
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::state::Tool;

/// The cached rollover target at `at` on this document revision.
pub(crate) struct Hover {
    doc: DocId,
    revision: u64,
    at: [i32; 2],
    group: bool,
    target_layer: Option<LayerId>,
    bounds: Option<Rect>,
}

/// Show Previous Layer Boundary: one layer up the stack (`]`).
pub(crate) const PREVIOUS_BOUNDARY: &str = "move.showPreviousLayerBoundary";
/// Show Next Layer Boundary: one layer down the stack (`[`).
pub(crate) const NEXT_BOUNDARY: &str = "move.showNextLayerBoundary";

/// Where the boundary keys left the outline at a pointer pixel. `shown` is `None` once the cycle
/// reached the active layer: no outline, and the keys do nothing, until the pointer moves.
pub(crate) struct Cycle {
    doc: DocId,
    revision: u64,
    at: [i32; 2],
    /// The tool current when the cycle started: another tool ends it.
    tool: Tool,
    shown: Option<LayerId>,
}

/// A pointer move of this many document pixels (on either axis) ends a cycle: in the reference a
/// 1 px move kept it and a 4 px move ended it.
const CYCLE_SLACK: i32 = 2;

/// The cycle still in force with the pointer at `at` on revision `revision` of `doc`: `Some(shown)`.
/// A cycle of another document, revision or tool, or one the pointer moved away from, ends here.
fn live_cycle(app: &mut PhotocraftApp, doc: DocId, revision: u64, at: [i32; 2]) -> Option<Option<LayerId>> {
    let c = app.move_boundary.as_ref()?;
    if c.doc == doc && c.revision == revision && c.tool == app.ui.tool && (c.at[0] - at[0]).abs() < CYCLE_SLACK && (c.at[1] - at[1]).abs() < CYCLE_SLACK {
        return Some(c.shown);
    }
    app.move_boundary = None;
    None
}

/// A tool switch ends the boundary cycle (#18432): back on the Move tool the outline starts again
/// on the topmost layer, even if the pointer never moved.
pub(crate) fn tool_switched(app: &mut PhotocraftApp) {
    app.move_boundary = None;
}

/// Whether `id` is one of the two boundary commands; `Some(true)` for Show Previous Layer Boundary.
pub(crate) fn boundary_command(id: &str) -> Option<bool> {
    match id {
        PREVIOUS_BOUNDARY => Some(true),
        NEXT_BOUNDARY => Some(false),
        _ => None,
    }
}

/// The boundary command the fired brush-size key `id` runs instead: with the Move tool picking
/// layers, `]` and `[` step the outline (Photoshop's Tools shortcuts share the keys). Auto-Select:
/// Group keeps the brush-size keys, as do the other tools.
pub(crate) fn bracket_command(app: &PhotocraftApp, id: &str) -> Option<&'static str> {
    if app.ui.tool != Tool::Move || app.ui.tool_options.move_target == "group" {
        return None;
    }
    match id {
        "tools.increaseBrushSize" => Some(PREVIOUS_BOUNDARY),
        "tools.decreaseBrushSize" => Some(NEXT_BOUNDARY),
        _ => None,
    }
}

/// Runs Show Previous (`up`) or Show Next Layer Boundary with the pointer at `at` (document px):
/// the outline moves to the next layer with pixels there, or goes away when that is the active
/// layer. Changes no layer and adds no history state. `{"layer": null}` with no pointer on the
/// canvas, or after the cycle ended until the pointer moves. A `given` layer to step from replaces
/// the stored cycle: the step starts there, and its result is the cycle at this pointer pixel.
pub(crate) fn step(app: &mut PhotocraftApp, at: Option<[f64; 2]>, given: Option<LayerId>, up: bool) -> Result<Value, String> {
    let id = if up { PREVIOUS_BOUNDARY } else { NEXT_BOUNDARY };
    let Some(at) = at.filter(|p| p[0].is_finite() && p[1].is_finite()) else { return Ok(json!({"layer": null})) };
    let Some(st) = app.session.active() else { return app.run(id, json!({"x": at[0], "y": at[1], "from": given.map(|l| l.0)})) };
    let (doc, revision) = (st.doc.id, st.revision);
    let px = [at[0].floor() as i32, at[1].floor() as i32];
    let from = match given {
        Some(layer) => Some(layer),
        None => match live_cycle(app, doc, revision, px) {
            Some(None) => return Ok(json!({"layer": null})),
            Some(shown) => shown,
            None => None,
        },
    };
    let out = app.run(id, json!({"x": at[0], "y": at[1], "from": from.map(|l| l.0)}))?;
    if given.is_some() {
        app.move_boundary = None;
    }
    if out["layers"].as_array().is_some_and(|l| !l.is_empty()) {
        let shown = out["layer"].as_u64().map(LayerId);
        // A cycle already in force keeps its pixel, so steps of a resting pointer never drift.
        let at = app.move_boundary.as_ref().map_or(px, |c| c.at);
        app.move_boundary = Some(Cycle { doc, revision, at, tool: app.ui.tool, shown });
    }
    Ok(out)
}

/// The layer the boundary keys show with the pointer at `p` (document px), when it has pixels
/// there: a plain Auto-Select click picks it instead of the topmost layer.
pub(crate) fn cycled_layer(app: &mut PhotocraftApp, p: [f64; 2]) -> Option<LayerId> {
    if !(p[0].is_finite() && p[1].is_finite()) {
        return None;
    }
    let st = app.session.active()?;
    let (doc, revision) = (st.doc.id, st.revision);
    let at = [p[0].floor() as i32, p[1].floor() as i32];
    let shown = live_cycle(app, doc, revision, at)??;
    let st = app.session.active()?;
    photocraft_engine::pick_cmds::boundary_candidates(&st.doc, at[0], at[1]).contains(&shown).then_some(shown)
}

/// The document-space bounds to outline with the pointer at `at` (document px), or `None` when
/// nothing is highlighted: the preference is off, another tool is current, the hover mode is
/// inactive, the selected pixels move instead, a button is down, or a transform is under way.
pub(crate) fn target(app: &mut PhotocraftApp, at: Option<[f64; 2]>, command: bool, pressed: bool) -> Option<Rect> {
    let at = at.filter(|p| p[0].is_finite() && p[1].is_finite()).map(|p| [p[0].floor() as i32, p[1].floor() as i32]);
    // A pointer that leaves the cycle's pixel ends it (#18432), also while another tool is current,
    // a button is down or a transform box is open: back to the outline, it starts on the topmost
    // layer again.
    let cycle = match (at, app.session.active().map(|st| (st.doc.id, st.revision))) {
        (Some(px), Some((doc, revision))) => live_cycle(app, doc, revision, px),
        _ => None,
    };
    let options = &app.ui.tool_options;
    let hover_enabled = if options.move_auto_select { !command } else { command || options.move_show_transform };
    if !app.session.prefs().tools.show_highlight_on_rollover
        || app.ui.tool != Tool::Move
        || !options.move_show_hover_bounds
        || pressed
        || app.ui.transform.is_some()
        || !hover_enabled
        || crate::move_ui::moves_selected_pixels_with(app, Tool::Move)
    {
        app.canvas_hover_layer = None;
        return None;
    }
    let Some(at) = at else {
        app.canvas_hover_layer = None;
        return None;
    };
    let group = app.ui.tool_options.move_target == "group";
    let st = app.session.active()?;
    let (doc, revision, active) = (st.doc.id, st.revision, st.active_layer);
    let (target_layer, bounds) = match app.move_hover.as_ref().filter(|h| h.doc == doc && h.revision == revision && h.at == at && h.group == group) {
        Some(h) => (h.target_layer, h.bounds),
        None => {
            let target_layer = photocraft_engine::pick_cmds::move_auto_select_target(&st.doc, at[0], at[1], group);
            let bounds = target_layer.and_then(|id| outline(&st.doc, id));
            let target_layer = if bounds.is_some() { target_layer } else { None };
            app.move_hover = Some(Hover { doc, revision, at, group, target_layer, bounds });
            (target_layer, bounds)
        }
    };
    // The boundary keys' layer replaces the topmost one while the pointer stays (#18432). A layer
    // with no pixels at the pointer's new pixel is dropped with its cycle: the outline goes back to
    // the topmost hit, the layer a click there picks (`cycled_layer`).
    let cycle = cycle.filter(|_| !group).filter(|shown| {
        let Some(id) = shown else { return true };
        app.session.active().is_some_and(|st| photocraft_engine::pick_cmds::boundary_candidates(&st.doc, at[0], at[1]).contains(id))
    });
    if cycle.is_none() && !group {
        app.move_boundary = None;
    }
    let (target_layer, bounds) = match cycle {
        Some(shown) => {
            let st = app.session.active()?;
            let bounds = shown.and_then(|id| outline(&st.doc, id));
            (shown.filter(|_| bounds.is_some()), bounds)
        }
        None => (target_layer, bounds),
    };
    // The active layer is never outlined (#18433). Checked after the cache: picking another layer
    // doesn't change the document revision.
    if target_layer.is_some() && target_layer == active {
        app.canvas_hover_layer = None;
        return None;
    }
    app.canvas_hover_layer = target_layer;
    bounds
}

/// The outline of a picked layer: its visible content (a group's, its visible layers' together).
/// Not the Background: it fills the canvas, and the Move tool doesn't move it.
fn outline(doc: &Document, id: LayerId) -> Option<Rect> {
    let rows = doc.walk();
    let (prefix, _, top) = rows.iter().find(|(_, _, l)| l.id == id)?;
    if crate::doc_props_ui::is_background(doc, top) {
        return None;
    }
    let b = rows
        .iter()
        .filter(|(p, _, _)| p.starts_with(prefix) && (prefix.len()..=p.len()).all(|n| p.get(..n).and_then(|q| doc.layer_at(q)).is_some_and(|l| l.visible)))
        .fold(Rect::EMPTY, |acc, (_, _, l)| acc.union(&bounds(doc, l)));
    (!b.is_empty()).then_some(b)
}

fn bounds(doc: &Document, l: &Layer) -> Rect {
    if let Some(a) = l.artboard() {
        return a.rect;
    }
    let content = |s| photocraft_compose::bounds::content_bounds(s);
    match &l.content {
        LayerContent::Group(_) | LayerContent::Adjustment(_) => Rect::EMPTY,
        // A fill layer covers the canvas; its mask limits it.
        LayerContent::Fill(_) => l.mask.as_ref().filter(|m| m.enabled).map_or(doc.bounds(), |m| content(&m.surface)),
        _ => l.surface().map_or(Rect::EMPTY, content),
    }
}

/// The document-space bounds to outline: either a layer hovered in the Layers panel, or what a
/// click at `at` would pick with the Move tool.
pub(crate) fn active_outline(app: &mut PhotocraftApp, at: Option<[f64; 2]>, command: bool, pressed: bool) -> Option<Rect> {
    if !app.session.prefs().tools.show_highlight_on_rollover {
        app.canvas_hover_layer = None;
        return None;
    }
    // A layer hovered in the Layers panel takes precedence over canvas rollover.
    if let Some(id) = app.hover_layer
        && (app.ui.tool != Tool::Move || app.ui.tool_options.move_show_layers_hover_bounds)
        && !pressed
        && app.ui.transform.is_none()
        && let Some(st) = app.session.active()
    {
        return outline(&st.doc, id);
    }
    target(app, at, command, pressed)
}

/// Shows the highlight over the active document's canvas `canvas`; `pointer` is the screen hover
/// position. The Layers panel reads `canvas_hover_layer`, so a change of it asks for a repaint.
pub(crate) fn show(app: &mut PhotocraftApp, ui: &mut egui::Ui, canvas: egui::Rect, pointer: Option<egui::Pos2>) {
    let prev_canvas_hover = app.canvas_hover_layer;
    let command = craft::ui::runtime::pointer::mods(ui.ctx()).cmd;
    let pressed = crate::canvas::tools::in_gesture(app);
    let at = pointer.and_then(|p| crate::canvas::document_display::doc_point_at(app, p)).map(|p| [p.x, p.y]);
    let outline = active_outline(app, at, command, pressed);
    if app.canvas_hover_layer != prev_canvas_hover {
        ui.ctx().request_repaint();
    }
    let shape = outline.map(|b| HoverShape::Rect(kurbo::Rect::new(f64::from(b.x0), f64::from(b.y0), f64::from(b.x1), f64::from(b.y1))));
    HoverOutline::new(tl!("Layer rollover"), shape).show_at(ui, canvas);
}

#[cfg(test)]
#[path = "../move_hover_auto_select_off_tests.rs"]
mod move_hover_auto_select_off_tests;

#[cfg(test)]
#[path = "../move_hover_active_layer_tests.rs"]
mod move_hover_active_layer_tests;

#[cfg(test)]
#[path = "../move_layer_boundary_cycle_tests.rs"]
mod move_layer_boundary_cycle_tests;

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn rollover_outlines_the_layer_a_click_would_pick() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.session.execute("file.new", json!({"width": 64, "height": 64})).unwrap();
        app.session.execute("layer.new.layer", json!({})).unwrap();
        app.session
            .edit("paint", |doc, a| {
                doc.layer_mut(a.unwrap()).unwrap().surface_mut().unwrap().fill_rect(Rect::new(8, 8, 24, 24), &[1.0, 0.0, 0.0, 1.0]);
                Ok(())
            })
            .unwrap();
        app.session.execute("layer.new.layer", json!({})).unwrap();
        app.ui.tool = Tool::Move;
        let a = Rect::new(8, 8, 24, 24);
        // The empty top layer is clicked through to the painted one; the Background isn't outlined.
        assert_eq!(target(&mut app, Some([10.5, 12.0]), false, false), Some(a));
        assert_eq!(target(&mut app, Some([40.0, 40.0]), false, false), None);
        app.session
            .edit("paint top", |doc, active| {
                let top = doc.layer_mut(active.unwrap()).unwrap();
                top.surface_mut().unwrap().fill_rect(Rect::new(0, 0, 32, 32), &[0.0, 0.0, 1.0, 1.0]);
                top.locks.position = true;
                Ok(())
            })
            .unwrap();
        assert_eq!(target(&mut app, Some([10.5, 12.0]), false, false), Some(a), "the rollover skips the position-locked top layer");
        // Nothing while a button is down or a drag runs.
        assert_eq!(target(&mut app, Some([10.5, 12.0]), false, true), None);
        // Auto-Select off: only with ⌘ held.
        app.ui.tool_options.move_auto_select = false;
        assert_eq!(target(&mut app, Some([10.5, 12.0]), false, false), None);
        assert_eq!(target(&mut app, Some([10.5, 12.0]), true, false), Some(a));
        // Preferences › Tools › Show Highlight on Rollover off.
        app.session.edit_prefs(|p| p.tools.show_highlight_on_rollover = false);
        assert_eq!(target(&mut app, Some([10.5, 12.0]), true, false), None);
    }

    #[test]
    fn layer_panel_hover_outlines_layer_on_canvas() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.session.execute("file.new", json!({"width": 64, "height": 64})).unwrap();
        app.session.execute("layer.new.layer", json!({})).unwrap();
        app.session
            .edit("paint", |doc, a| {
                doc.layer_mut(a.unwrap()).unwrap().surface_mut().unwrap().fill_rect(Rect::new(8, 8, 24, 24), &[1.0, 0.0, 0.0, 1.0]);
                Ok(())
            })
            .unwrap();
        let target_layer = app.session.active().unwrap().active_layer.unwrap();
        let a = Rect::new(8, 8, 24, 24);

        // Even with a different tool (e.g. Brush) and no canvas hover, hovering the layer in the panel outlines it:
        app.ui.tool = Tool::Brush;
        assert_eq!(active_outline(&mut app, None, false, false), None);
        app.hover_layer = Some(target_layer);
        assert_eq!(active_outline(&mut app, None, false, false), Some(a));

        // While a button is down (a drag), no outline:
        assert_eq!(active_outline(&mut app, None, false, true), None);

        // When rollover preference is disabled, no outline:
        app.session.edit_prefs(|p| p.tools.show_highlight_on_rollover = false);
        assert_eq!(active_outline(&mut app, None, false, false), None);
    }

    #[test]
    fn canvas_hover_sets_canvas_hover_layer() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.session.execute("file.new", json!({"width": 64, "height": 64})).unwrap();
        app.session.execute("layer.new.layer", json!({})).unwrap();
        app.session
            .edit("paint", |doc, a| {
                doc.layer_mut(a.unwrap()).unwrap().surface_mut().unwrap().fill_rect(Rect::new(8, 8, 24, 24), &[1.0, 0.0, 0.0, 1.0]);
                Ok(())
            })
            .unwrap();
        let target_layer = app.session.active().unwrap().active_layer.unwrap();
        // An empty layer on top takes the active layer: the active layer isn't outlined.
        app.session.execute("layer.new.layer", json!({})).unwrap();
        app.ui.tool = Tool::Move;

        // Hovering over painted layer sets canvas_hover_layer:
        assert!(target(&mut app, Some([10.5, 12.0]), false, false).is_some());
        assert_eq!(app.canvas_hover_layer, Some(target_layer));

        // Hovering empty area clears canvas_hover_layer:
        assert!(target(&mut app, Some([40.0, 40.0]), false, false).is_none());
        assert_eq!(app.canvas_hover_layer, None);
    }
}
