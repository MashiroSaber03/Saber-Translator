//! Properties panel for pixel (and other bounded) layers, Photoshop 2026 style: a Transform section
//! (W/H/X/Y of the layer content, or with Path Selection of the selected path components' box, editable), Align and
//! Distribute, the kind's sections and Quick Actions. Edits dispatch `edit.transform`, `layer.translate`,
//! `path.transform` (the selected components), `layer.align.*` and selection commands.

use craft::behavior::geometry::quad::BoxState;
use craft::behavior::kurbo::{Point, Rect, Size};
use craft::behavior::{ColumnWidth, EditEvent, EditEvents, Mixed, RulerUnits, Ticks};
use craft::draw::ui::{SizeUnit, TransformFields, TransformGroups, TransformRow};
use craft::ui::buttons::{Button, IconButton};
use craft::ui::canvas::{CanvasRulers, RulerText};
use craft::ui::contract::{Bind, MemoKey, MemoProps, MemoView, Props as _, Show as _, ShowContainer as _, Sizing};
use craft::ui::layout_components::Grid;
use craft::ui::runtime::commands::CommandRef;
use craft::ui::sections::Section;
use photocraft_doc::{Layer, LayerContent, LayerId};
use photocraft_engine::prefs::Unit;
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::prefs::unit_kind;

/// The panel width, in points, from which Quick Actions take two columns.
const TWO_COLUMNS_FROM: f32 = 360.0;
/// Quick Actions in two columns that share the width.
const TWO_COLUMNS: &[ColumnWidth] = &[ColumnWidth::fill(1.0), ColumnWidth::fill(1.0)];
/// Quick Actions in one column.
const ONE_COLUMN: &[ColumnWidth] = &[ColumnWidth::fill(1.0)];

/// `edit.transform` params that scale the content box `b` = [x0, y0, x1, y1] to `w` x `h`, keeping
/// the top-left corner (Photoshop's Properties W/H fields), or `layer.translate` params for X/Y.
/// `tol` is the smallest change, in px, that counts as an edit (see [`edit_tolerance`]).
pub fn transform_params(layer: u64, b: [f64; 4], w: Option<f32>, h: Option<f32>, linked: bool, tol: f32) -> Option<Value> {
    // Keep the transform geometry in f64. Rounding the linked W/H ratio and
    // quad corners to f32 can introduce a tiny anisotropic scale, which makes
    // a diagonal live ArrowLine lose its editable parameters after resizing.
    let (bw, bh) = (b[2] - b[0], b[3] - b[1]);
    if !bw.is_finite() || !bh.is_finite() || bw <= 0.0 || bh <= 0.0 {
        return None;
    }
    let (mut nw, mut nh) = (w.map(f64::from).unwrap_or(bw).max(1.0), h.map(f64::from).unwrap_or(bh).max(1.0));
    if linked {
        if w.is_some() {
            nh = (nw * bh / bw).max(1.0);
        } else if h.is_some() {
            nw = (nh * bw / bh).max(1.0);
        }
    }
    if (nw - bw).abs() < f64::from(tol) && (nh - bh).abs() < f64::from(tol) {
        return None;
    }
    let (x0, y0) = (b[0], b[1]);
    let quad = [[x0, y0], [x0 + nw, y0], [x0 + nw, y0 + nh], [x0, y0 + nh]];
    Some(json!({"layer": layer, "rect": b, "quad": quad}))
}

/// The smallest W/H change, in px, that counts as an edit. A pixel frame is whole pixels: under
/// half a pixel is noise. A shape's path is fractional and is scaled to exactly the typed size,
/// so anything past the field's own rounding (half its last shown decimal) is an edit: 400.25 px
/// typed as 400 applies, while focusing and leaving the field (which re-reads its rounded text)
/// doesn't. `step_px` is one shown decimal step of the ruler unit, in px.
fn edit_tolerance(layer: &Layer, step_px: f64) -> f32 {
    match &layer.content {
        LayerContent::Shape(sh) if !sh.path.inverted => (step_px as f32 + 1e-3).min(0.5),
        _ => 0.5,
    }
}

/// The box the Transform fields show and edit, [x0, y0, x1, y1]: the layer's pixel frame `px`,
/// or for a shape its path's geometry, as Photoshop's Properties shows it, without the pixels its
/// stroke adds around it; W/H then scale the path to exactly the typed size.
fn frame(layer: &Layer, px: photocraft_geom::Rect) -> [f64; 4] {
    let path = match &layer.content {
        LayerContent::Shape(sh) if !sh.path.inverted => sh.path.control_bounds().filter(|c| c.2 > c.0 && c.3 > c.1),
        _ => None,
    };
    path.map_or([f64::from(px.x0), f64::from(px.y0), f64::from(px.x1), f64::from(px.y1)], |c| [c.0, c.1, c.2, c.3])
}

/// The Units & Rulers unit, the document's resolution and the points per inch: what a length shown in
/// the rulers' unit needs.
fn ruler_unit(app: &PhotocraftApp) -> (Unit, f64, f64) {
    let ur = &app.session.prefs().units_and_rulers;
    let dpi = app.session.active().map_or(72.0, |s| f64::from(s.doc.resolution_dpi));
    (ur.rulers, dpi, ur.point_size.per_inch())
}

/// The framework's text for lengths in `unit` along an axis `extent` px long (the 100% of percent).
fn ruler_text(unit: Unit, dpi: f64, ppi: f64, extent: f64) -> RulerText {
    RulerText::new(RulerUnits::new(unit.from_px(1.0, dpi, extent, ppi), Ticks::decimal(unit == Unit::Pixels)), unit_kind(unit))
}

/// The width and height of a row's box.
fn box_size(row: &TransformRow) -> (f64, f64) {
    let q = &row.state.quad;
    ((q[1] - q[0]).hypot(), (q[3] - q[0]).hypot())
}

/// Runs a command; a refusal goes to the status line.
fn run(app: &mut PhotocraftApp, id: &str, params: Value) {
    if let Err(e) = app.run(id, params) {
        app.ui.status = e;
        app.ui.status_error = true;
    }
}

/// The layer's Transform box as it is now, read again after an edit of the same pass.
fn current_frame(app: &mut PhotocraftApp, id: LayerId) -> Option<[f64; 4]> {
    let doc = app.session.active()?.doc.clone();
    let layer = doc.layer(id)?;
    let surface = layer.surface()?;
    Some(frame(layer, app.layer_frame_bounds(layer, surface)))
}

/// Applies the edits the Transform fields committed in this pass: a W or H change past `tol` is one
/// `edit.transform`, an X or Y change one `layer.translate`. A commit that left the box where it was
/// (a click with no change, a value the field rounds back to the shown one) changes nothing.
fn apply_transform(app: &mut PhotocraftApp, layer: &Layer, linked: bool, tol: (f32, f32), events: &EditEvents<TransformRow>) {
    for event in events.iter() {
        let (EditEvent::Commit { before: Mixed::Same(before), after, .. } | EditEvent::Set { before: Mixed::Same(before), after, .. }) = event else {
            continue;
        };
        let (bw, bh) = box_size(before);
        let (aw, ah) = box_size(after);
        let w_changed = (aw - bw).abs() >= f64::from(tol.0);
        let h_changed = (ah - bh).abs() >= f64::from(tol.1);
        if w_changed || h_changed {
            // Linked, the typed side carries the other one along.
            let w = w_changed.then_some(aw as f32);
            let h = (h_changed && !(linked && w.is_some())).then_some(ah as f32);
            let tolerance = match (w, h) {
                (Some(_), None) => tol.0,
                (None, Some(_)) => tol.1,
                _ => tol.0.min(tol.1),
            };
            if let Some(bb) = current_frame(app, layer.id)
                && let Some(params) = transform_params(layer.id.0, bb, w, h, linked, tolerance)
            {
                run(app, "edit.transform", params);
            }
        }
        let (dx, dy) = ((after.state.pivot.x - before.state.pivot.x).round() as i32, (after.state.pivot.y - before.state.pivot.y).round() as i32);
        if dx != 0 || dy != 0 {
            let params = crate::move_ui::pattern_wrap(app, json!({"layer": layer.id.0, "dx": dx, "dy": dy}));
            run(app, "layer.translate", params);
        }
    }
}

/// The Transform section: X, Y, W and H with the aspect link, in the Units & Rulers unit. The reference
/// point is the box's top-left corner, so W and H scale from it and X and Y are its position.
///
/// The edits are the ones the fields report in this pass, applied once after the section has shown. A
/// pass that reruns inside the frame gets no input events, so it applies nothing a second time.
///
/// The section is a memoized view keyed by everything it shows: the layer, its box, the unit, the document's size
/// and resolution, the link and the language. A command that changes none of them (a layer's opacity, its blend
/// mode) replays it while the rest of the panel runs. It applies its edits in its run, so a replay applies none.
fn transform_section(app: &mut PhotocraftApp, ui: &mut egui::Ui, layer: &Layer, bb: [f64; 4]) {
    let (unit, dpi, ppi) = ruler_unit(app);
    let (dw, dh) = app.session.active().map_or((1.0, 1.0), |s| (f64::from(s.doc.size.width), f64::from(s.doc.size.height)));
    let step = |extent: f64| (unit.to_px(0.05, dpi, extent, ppi) - unit.to_px(0.0, dpi, extent, ppi)).abs();
    let tol = (edit_tolerance(layer, step(dw)), edit_tolerance(layer, step(dh)));
    let mut key = MemoKey::new();
    key.feed_hash(&(layer.id, bb.map(f64::to_bits), format!("{unit:?}"), [dpi, ppi, dw, dh].map(f64::to_bits), tol.0.to_bits(), tol.1.to_bits()));
    key.feed_hash(&(app.ui.properties_linked, app.session.prefs.settings_rev(), crate::i18n::current().code()));
    let body = TransformBody { key: key.finish(), app, layer, bb, unit: (unit, dpi, ppi), doc: (dw, dh), tol };
    let _ = MemoView::new(("photocraft.properties.transform", layer.id.0), body, transform_body).show(ui);
}

/// The Transform section's props: its key and what it reads, which the key stands for.
#[derive(MemoProps)]
struct TransformBody<'a> {
    key: u128,
    #[memo_props(covered_by = "key", reason = "the key holds the layer, its box, the unit, the document and the link")]
    app: &'a mut PhotocraftApp,
    #[memo_props(covered_by = "key", reason = "the key holds the layer's id and the tolerance its kind sets")]
    layer: &'a Layer,
    #[memo_props(covered_by = "key", reason = "the key holds the box")]
    bb: [f64; 4],
    #[memo_props(covered_by = "key", reason = "the key holds the unit, the resolution and the points per inch")]
    unit: (Unit, f64, f64),
    #[memo_props(covered_by = "key", reason = "the key holds the document's size")]
    doc: (f64, f64),
    #[memo_props(covered_by = "key", reason = "the key holds the tolerances")]
    tol: (f32, f32),
}

/// The Transform section's run: the fields, then the edits they report.
fn transform_body(body: &mut TransformBody<'_>, ui: &mut egui::Ui) {
    let TransformBody { app, layer, bb, unit: (unit, dpi, ppi), doc: (dw, dh), tol, .. } = body;
    let (unit, dpi, ppi, dw, dh, bb) = (*unit, *dpi, *ppi, *dw, *dh, *bb);
    let (x_text, y_text) = (ruler_text(unit, dpi, ppi, dw), ruler_text(unit, dpi, ppi, dh));
    // `TransformGroups` is non-exhaustive: start from none and switch the shown groups on.
    let mut groups = TransformGroups::NONE;
    groups.position = true;
    groups.size = true;
    let rect = Rect::new(bb[0], bb[1], bb[2], bb[3]);
    let corners = [Point::new(bb[0], bb[1]), Point::new(bb[2], bb[1]), Point::new(bb[2], bb[3]), Point::new(bb[0], bb[3])];
    let row = TransformRow::new(BoxState::new(corners, corners[0]), 0.0);
    let shown = Section::new(tl!("Transform")).show(ui, |ui, _| {
        TransformFields::new(tl!("Transform"), Bind::given(row), rect, Bind::bound(&mut app.ui.properties_linked))
            .groups(groups)
            .document(Size::new(dw, dh))
            .rulers(CanvasRulers::new(x_text, y_text, Point::ZERO))
            .size_unit(SizeUnit::length(x_text, y_text))
            .show(ui)
    });
    let Some(out) = shown.inner else { return };
    // The bound link already holds this pass's toggle; a toggle carries no edit.
    let linked = app.ui.properties_linked;
    apply_transform(app, layer, linked, *tol, &out.events);
}

/// Properties body for a non-adjustment layer: Transform, Align and Distribute, the kind's own
/// sections (Character/Paragraph/Type Options for type, Appearance/Shape for shapes), then Quick
/// Actions, all with the same collapsible headers (#155). `components`: the Transform of selected path components is
/// already shown, in place of the layer's.
pub fn properties(app: &mut PhotocraftApp, ui: &mut egui::Ui, layer: &Layer, components: bool) {
    if !components && let Some(s) = layer.surface() {
        let bb = frame(layer, app.layer_frame_bounds(layer, s));
        transform_section(app, ui, layer, bb);
    }
    // Gradient fills: their gradient first, as in Photoshop's Properties panel.
    if matches!(layer.content, LayerContent::Fill(photocraft_doc::Fill::Gradient { .. })) {
        crate::gradient_ui::properties(app, ui, layer);
    } else {
        align_and_distribute(app, ui);
    }
    match &layer.content {
        LayerContent::Text(_) => crate::type_tool::type_properties(app, ui),
        LayerContent::Shape(_) => {
            crate::vector_ui::shape_properties(app, ui, layer.id);
            crate::mask_props_ui::shape_properties(app, ui, layer);
        }
        _ => {}
    }
    // Re-read: a section above may have changed the layer (e.g. point to paragraph type).
    let content = app.session.active().and_then(|s| s.doc.layer(layer.id)).map_or_else(|| layer.content.clone(), |l| l.content.clone());
    quick_actions_section(app, ui, &content);
}

/// The Transform section of the path components Path Selection has selected, when there are any: for a layer's path
/// and for its targeted vector mask, whose Properties show the mask's own sections below it (#13296).
pub(crate) fn components_transform(app: &mut PhotocraftApp, ui: &mut egui::Ui) -> bool {
    let Some(bb) = component_box(app) else { return false };
    components_transform_section(app, ui, bb);
    true
}

/// The box of the path components Path Selection has selected, which the Transform section shows and edits instead of
/// the layer's (#13296); `None` with none selected, with another tool, or for a live shape's components, which keep
/// the shape's own Properties.
fn component_box(app: &PhotocraftApp) -> Option<[f64; 4]> {
    if app.ui.tool != crate::state::Tool::PathSelection {
        return None;
    }
    let (r, bb) = crate::path_components::selected_bounds(app)?;
    if let crate::direct_select::PathRef::Layer(id) = r {
        let mask = crate::vector_ui::targeted_vector_mask(app).is_some_and(|(m, _)| m == id);
        let live =
            app.session.active().and_then(|st| st.doc.layer(LayerId(id))).is_some_and(|l| matches!(&l.content, LayerContent::Shape(sh) if sh.live.is_some()));
        if live && !mask {
            return None;
        }
    }
    Some(bb)
}

/// The Transform section over the selected path components' box `bb`: X, Y, W and H as for a layer (the box's top-left
/// is the reference point, W and H scale from it), each edit one `path.transform` of only those components (#13296).
fn components_transform_section(app: &mut PhotocraftApp, ui: &mut egui::Ui, bb: [f64; 4]) {
    let (unit, dpi, ppi) = ruler_unit(app);
    let (dw, dh) = app.session.active().map_or((1.0, 1.0), |s| (f64::from(s.doc.size.width), f64::from(s.doc.size.height)));
    let (x_text, y_text) = (ruler_text(unit, dpi, ppi, dw), ruler_text(unit, dpi, ppi, dh));
    let mut groups = TransformGroups::NONE;
    groups.position = true;
    groups.size = true;
    let rect = Rect::new(bb[0], bb[1], bb[2], bb[3]);
    let corners = [Point::new(bb[0], bb[1]), Point::new(bb[2], bb[1]), Point::new(bb[2], bb[3]), Point::new(bb[0], bb[3])];
    let row = TransformRow::new(BoxState::new(corners, corners[0]), 0.0);
    // The fields stay put while other components are selected: the selection is their edit target, so a value typed
    // and not committed is dropped when it changes, not applied to the new components.
    let target = (app.session.active().map(|s| s.doc.id), crate::path_components::selected(app).map(|(r, _, heads)| (r, heads)));
    let shown = Section::new(tl!("Transform")).show(ui, |ui, _| {
        TransformFields::new(tl!("Transform"), Bind::given(row), rect, Bind::bound(&mut app.ui.properties_linked))
            .groups(groups)
            .document(Size::new(dw, dh))
            .rulers(CanvasRulers::new(x_text, y_text, Point::ZERO))
            .size_unit(SizeUnit::length(x_text, y_text))
            .edit_target(target.clone())
            .show(ui)
    });
    let Some(out) = shown.inner else { return };
    let linked = app.ui.properties_linked;
    for event in out.events.iter() {
        let (EditEvent::Commit { before: Mixed::Same(before), after, .. } | EditEvent::Set { before: Mixed::Same(before), after, .. }) = event else {
            continue;
        };
        // Each edit maps the components as they are now: an earlier edit of the same pass has already moved them.
        let Some((_, bb)) = crate::path_components::selected_bounds(app) else { break };
        let (cw, ch) = (bb[2] - bb[0], bb[3] - bb[1]);
        let ((bw, bh), (aw, ah)) = (box_size(before), box_size(after));
        let (w_typed, h_typed) = ((aw - bw).abs() > 1e-9, (ah - bh).abs() > 1e-9);
        // A box with no width or height has nothing to scale: say so instead of dropping the typed size.
        if (w_typed && cw <= 0.0) || (h_typed && ch <= 0.0) {
            app.ui.status = tl!("The selected components have no width or height to resize").to_string();
            app.ui.status_error = true;
        }
        // A typed size keeps at least one pixel, as the layer fields do: 0 would flatten the components for good. The
        // ratio is to the box as it is now, not as the pass began with.
        let sx = if w_typed && cw > 0.0 { aw.max(1.0) / cw } else { 1.0 };
        let sy = if h_typed && ch > 0.0 { ah.max(1.0) / ch } else { 1.0 };
        // Linked, the typed side carries the other one along.
        let (sx, sy) = match (linked, w_typed, h_typed) {
            (true, true, false) if ch > 0.0 => (sx, sx),
            (true, false, true) if cw > 0.0 => (sy, sy),
            _ => (sx, sy),
        };
        // The edit's move applies to where the box is now, so an earlier edit of the pass is not undone.
        let x0 = bb[0] + (after.state.pivot.x - before.state.pivot.x);
        let y0 = bb[1] + (after.state.pivot.y - before.state.pivot.y);
        let matrix = [sx, 0.0, 0.0, sy, x0 - sx * bb[0], y0 - sy * bb[1]];
        if matrix == [1.0, 0.0, 0.0, 1.0, 0.0, 0.0] {
            continue;
        }
        if let Some(Err(e)) = crate::path_components::transform_selected(app, matrix) {
            app.ui.status = e;
            app.ui.status_error = true;
        }
    }
}

/// The Align and Distribute section: the framework's align bar. The align commands are app commands
/// that `crate::align_bar` states and runs, so the section only shows the bar.
fn align_and_distribute(app: &PhotocraftApp, ui: &mut egui::Ui) {
    Section::new(tl!("Align and Distribute")).show(ui, |ui, _| {
        crate::align_bar::bar(app, ui);
    });
}

/// The Layer menu's operations for several selected layers, with the same command state and dispatch.
/// Activations go through the frame's command queue; merging shapes never removes a layer during this panel pass.
pub(super) fn combine_shapes(app: &PhotocraftApp, ui: &mut egui::Ui) {
    Section::new(tl!("Combine Shapes")).show(ui, |ui, _| {
        ui.horizontal_wrapped(|ui| {
            for (command, icon, label) in [
                ("layer.combineShapes.unite", "path-op-combine", "Unite Shapes"),
                ("layer.combineShapes.subtractFrontShape", "path-op-subtract", "Subtract Front Shape"),
                ("layer.combineShapes.intersectShapeAreas", "path-op-intersect", "Unite Shapes at Overlap"),
                ("layer.combineShapes.excludeOverlappingShapes", "path-op-exclude", "Subtract Shapes at Overlap"),
                ("layer.combineShapes.mergeShapeComponents", "path-op-merge", "Merge Shape Components"),
            ] {
                IconButton::command(craft::behavior::IconId::new(icon), CommandRef::new(command))
                    .enabled(crate::menus::is_enabled(app, command))
                    .tooltip(craft::ui::contract::TooltipSpec::new(tl!(label).to_string()))
                    .show(ui);
            }
        });
    });
}

/// Several layers selected with the Background active: Photoshop's Properties keeps Align and
/// Distribute for the selection there, above the Document properties (#4608).
pub fn selection_align(app: &PhotocraftApp, ui: &mut egui::Ui) {
    align_and_distribute(app, ui);
}

/// The Quick Actions a layer kind offers, as (label, command id), Photoshop-style: pixel layers get
/// subject selection, type layers its conversions, shapes and smart objects their own.
pub fn quick_actions(content: &LayerContent) -> &'static [(&'static str, &'static str)] {
    match content {
        LayerContent::Raster(_) => &[("Remove Background", "layer.removeBackground"), ("Select Subject", "select.subject")],
        LayerContent::Text(_) => &[
            ("Convert to Shape", "type.convertToShape"),
            ("Convert to Paragraph Text", "type.convertToParagraphText"),
            ("Convert to Point Text", "type.convertToPointText"),
            ("Create Warped Text", "type.warpText"),
            ("Rasterize Type", "type.rasterizeTypeLayer"),
        ],
        LayerContent::Shape(_) => &[("Rasterize Shape", "layer.rasterize.shape"), ("Convert to Smart Object", "layer.smartObjects.convertToSmartObject")],
        LayerContent::Smart(_) => &[
            ("Edit Contents", "layer.smartObjects.editContents"),
            ("Convert to Layers", "layer.smartObjects.convertToLayers"),
            ("Rasterize Smart Object", "layer.rasterize.smartObject"),
        ],
        LayerContent::Group(_) => &[("Ungroup Layers", "layer.ungroupLayers"), ("Convert to Smart Object", "layer.smartObjects.convertToSmartObject")],
        LayerContent::Fill(_) => &[("Rasterize Fill Content", "layer.rasterize.fillContent")],
        LayerContent::Adjustment(_) => &[],
    }
}

/// The Quick Actions shown right now: the kind's list, limited to commands that exist and are
/// enabled (Convert to Paragraph Text only for point type, and vice versa).
pub fn visible_quick_actions(app: &PhotocraftApp, content: &LayerContent) -> Vec<(&'static str, &'static str)> {
    quick_actions(content).iter().copied().filter(|(_, id)| crate::menus::is_live(id) && crate::menus::is_enabled(app, id)).collect()
}

/// The Quick Actions section: one command button per shown action, two columns when the panel is
/// wide enough. A click fires the command, which the menus run (the ones with dialogs open them).
fn quick_actions_section(app: &PhotocraftApp, ui: &mut egui::Ui, content: &LayerContent) {
    let actions = visible_quick_actions(app, content);
    if actions.is_empty() {
        return;
    }
    Section::new(tl!("Quick Actions")).show(ui, |ui, _| {
        let columns = if ui.available_width() >= TWO_COLUMNS_FROM { TWO_COLUMNS } else { ONE_COLUMN };
        Grid::new(columns).label(tl!("Quick Actions")).sizing(Sizing::FillWidth).show(ui, |ui, _| {
            for (_, id) in &actions {
                Button::command(CommandRef::new(*id)).sizing(Sizing::FillWidth).show(ui);
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A document with one layer of each kind; returns the session and the ids by kind.
    fn kinds() -> (photocraft_engine::Session, Vec<(&'static str, u64)>) {
        let mut s = photocraft_engine::Session::new();
        s.execute("file.new", json!({"width": 400, "height": 300})).unwrap();
        let id = |v: serde_json::Value| v["layer"].as_u64().unwrap();
        let pixel = id(s.execute("layer.new.layer", json!({"name": "Paint"})).unwrap());
        s.execute("select.rect", json!({"x": 10, "y": 10, "width": 100, "height": 60})).unwrap();
        s.execute("edit.fill", json!({"contents": "color", "color": "#336699"})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();
        let shape = id(s.execute("shape.create", json!({"kind": "rect", "rect": [20, 30, 80, 40], "fill": "#ff0000"})).unwrap());
        let ty = id(s.execute("type.create", json!({"text": "Headline", "size": 48, "x": 40, "y": 200})).unwrap());
        (s, vec![("pixel", pixel), ("shape", shape), ("type", ty)])
    }

    fn layer_of(app: &PhotocraftApp, id: u64) -> Layer {
        app.session.active().unwrap().doc.layer(LayerId(id)).unwrap().clone()
    }

    /// Every kind's Quick Actions are live commands (a renamed id would show a dead button), Select
    /// Subject and Remove Background are for pixel layers only, and the shown list drops disabled ones.
    #[test]
    fn every_quick_action_is_a_live_command_and_only_enabled_ones_show() {
        let (s, layers) = kinds();
        let mut app = PhotocraftApp::new(s, crate::Services::default());
        let ids = |layer: &Layer| quick_actions(&layer.content).iter().map(|(_, id)| *id).collect::<Vec<_>>();
        for (kind, id) in &layers {
            let layer = layer_of(&app, *id);
            for command in ids(&layer) {
                assert!(crate::menus::is_live(command), "{kind}: {command} is not a live command");
            }
            let pixel_only = ids(&layer).iter().any(|c| matches!(*c, "select.subject" | "layer.removeBackground"));
            assert_eq!(pixel_only, *kind == "pixel", "{kind}");
        }
        let pixel = layers.iter().find(|(k, _)| *k == "pixel").unwrap().1;
        app.run("layer.select", json!({"layer": pixel})).unwrap();
        let shown: Vec<&str> = visible_quick_actions(&app, &layer_of(&app, pixel).content).iter().map(|(_, id)| *id).collect();
        assert!(shown.contains(&"layer.removeBackground"), "{shown:?}");
        let ty = layers.iter().find(|(k, _)| *k == "type").unwrap().1;
        app.run("layer.select", json!({"layer": ty})).unwrap();
        let shown: Vec<&str> = visible_quick_actions(&app, &layer_of(&app, ty).content).iter().map(|(l, _)| *l).collect();
        assert_eq!(shown, ["Convert to Shape", "Convert to Paragraph Text", "Create Warped Text", "Rasterize Type"], "point type has no Convert to Point Text");
    }

    #[test]
    fn width_edit_scales_from_the_top_left() {
        let p = transform_params(7, [10.0, 20.0, 110.0, 70.0], Some(200.0), None, true, 0.5).unwrap();
        assert_eq!(p["layer"], 7);
        assert_eq!(p["quad"], json!([[10.0, 20.0], [210.0, 20.0], [210.0, 120.0], [10.0, 120.0]]));
        let p = transform_params(7, [10.0, 20.0, 110.0, 70.0], None, Some(25.0), false, 0.5).unwrap();
        assert_eq!(p["quad"][2], json!([110.0, 45.0]));
        assert!(transform_params(7, [10.0, 20.0, 110.0, 70.0], Some(100.0), None, true, 0.5).is_none());
        assert!(transform_params(7, [0.0, 0.0, 0.0, 0.0], Some(5.0), None, true, 0.5).is_none());
    }

    #[test]
    fn transform_params_resize_a_layer_in_the_engine() {
        let mut s = photocraft_engine::Session::new();
        s.execute("file.new", json!({"width": 200, "height": 200, "background": "transparent"})).unwrap();
        s.execute("select.rect", json!({"x": 10, "y": 20, "width": 100, "height": 50})).unwrap();
        s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();
        let st = s.active().unwrap();
        let id = st.active_layer.unwrap();
        let p = transform_params(id.0, [10.0, 20.0, 110.0, 70.0], Some(50.0), None, true, 0.5).unwrap();
        s.execute("edit.transform", p).unwrap();
        let b = s.active().unwrap().doc.layer(id).unwrap().surface().unwrap().content_bounds();
        assert_eq!((b.x0, b.y0, b.width(), b.height()), (10, 20, 50, 25));
    }

    /// Linked W/H edits must generate a truly uniform affine scale, not one
    /// rounded independently on each axis to f32 precision.
    #[test]
    fn linked_transform_preserves_scale_precision() {
        let b = [203.6, 171.7, 712.4, 690.3];
        let p = transform_params(7, b, Some(600.0), None, true, 0.05).unwrap();
        let x0 = p["quad"][0][0].as_f64().unwrap();
        let y0 = p["quad"][0][1].as_f64().unwrap();
        let x1 = p["quad"][1][0].as_f64().unwrap();
        let y1 = p["quad"][2][1].as_f64().unwrap();
        let sx = (x1 - x0) / (b[2] - b[0]);
        let sy = (y1 - y0) / (b[3] - b[1]);
        assert!((sx - sy).abs() < 1e-12, "linked resize produced different scales: {sx} and {sy}");
    }

    /// A diagonal arrow must remain live after a proportional width edit in
    /// Properties, while its outline is transformed by the engine as usual.
    #[test]
    fn linked_properties_resize_keeps_diagonal_arrow_editable() {
        let mut s = photocraft_engine::Session::new();
        s.execute("file.new", json!({"width": 1200, "height": 1200})).unwrap();
        s.execute(
            "shape.create",
            json!({
                "kind": "line",
                "from": [203.6, 171.7],
                "to": [712.4, 690.3],
                "weight": 20.0,
                "arrowStart": false,
                "arrowEnd": true,
                "arrowWidth": 55.0,
                "arrowLength": 85.0,
                "arrowConcavity": 50.0
            }),
        )
        .unwrap();
        let (id, b) = {
            let st = s.active().unwrap();
            let id = st.active_layer.unwrap();
            let layer = st.doc.layer(id).unwrap();
            let LayerContent::Shape(shape) = &layer.content else { panic!("expected shape layer") };
            assert!(matches!(shape.live.as_ref(), Some(photocraft_doc::vector::LiveShape::ArrowLine { .. })));
            let px = photocraft_compose::bounds::content_bounds(layer.surface().unwrap());
            (id, frame(layer, px))
        };
        let p = transform_params(id.0, b, Some(600.0), None, true, 0.05).unwrap();
        s.execute("edit.transform", p).unwrap();
        let layer = s.active().unwrap().doc.layer(id).unwrap();
        let LayerContent::Shape(shape) = &layer.content else { panic!("expected shape layer") };
        assert!(
            matches!(shape.live.as_ref(), Some(photocraft_doc::vector::LiveShape::ArrowLine { .. })),
            "proportional Properties resize must preserve live arrow settings"
        );

        // The next live-property edit must still be accepted after resizing.
        s.execute("shape.edit", json!({"layer": id.0, "arrowConcavity": 40.0})).unwrap();
        let layer = s.active().unwrap().doc.layer(id).unwrap();
        let LayerContent::Shape(shape) = &layer.content else { panic!("expected shape layer") };
        assert!(matches!(shape.live.as_ref(), Some(photocraft_doc::vector::LiveShape::ArrowLine { concavity, .. }) if (*concavity - 40.0).abs() < 1e-9));
    }

    /// A stroked shape's Transform fields show its path, not the stroke's pixels, and a W edit
    /// scales the path to that width, as in Photoshop.
    #[test]
    fn shape_fields_show_and_scale_the_path_without_its_stroke() {
        let mut s = photocraft_engine::Session::new();
        s.execute("file.new", json!({"width": 800, "height": 600})).unwrap();
        s.execute("shape.create", json!({"kind": "rect", "rect": [200, 150, 400, 300], "fill": "#3366cc", "stroke": {"width": 15, "color": "#000000"}}))
            .unwrap();
        let st = s.active().unwrap();
        let id = st.active_layer.unwrap();
        let layer = st.doc.layer(id).unwrap();
        let px = photocraft_compose::bounds::content_bounds(layer.surface().unwrap());
        assert!(px.width() > 400, "the stroke's pixels reach past the path: {px:?}");
        let bb = frame(layer, px);
        assert_eq!(bb, [200.0, 150.0, 600.0, 450.0]);
        s.execute("edit.transform", transform_params(id.0, bb, Some(200.0), None, true, 0.5).unwrap()).unwrap();
        let LayerContent::Shape(sh) = &s.active().unwrap().doc.layer(id).unwrap().content else { panic!("still a shape") };
        let c = sh.path.control_bounds().unwrap();
        assert_eq!((c.0, c.1, c.2 - c.0, c.3 - c.1), (200.0, 150.0, 200.0, 150.0), "the path is exactly 200 × 150");
    }

    /// #9181 review: a shape's fractional path takes a W edit smaller than half a pixel (400.25
    /// px typed as 400), while a pixel layer still ignores sub-pixel noise.
    #[test]
    fn a_shape_path_takes_a_width_edit_under_half_a_pixel() {
        let mut s = photocraft_engine::Session::new();
        s.execute("file.new", json!({"width": 800, "height": 600})).unwrap();
        s.execute("shape.create", json!({"kind": "rect", "rect": [200, 150, 400.25, 100], "fill": "#3366cc"})).unwrap();
        let st = s.active().unwrap();
        let id = st.active_layer.unwrap();
        let layer = st.doc.layer(id).unwrap();
        // One shown decimal step of the pixel ruler at 72 ppi.
        let step_px = 0.05;
        let bb = frame(layer, photocraft_compose::bounds::content_bounds(layer.surface().unwrap()));
        assert_eq!(bb[2] - bb[0], 400.25);
        let tol = edit_tolerance(layer, step_px);
        assert!(tol < 0.25, "{tol}");
        let p = transform_params(id.0, bb, Some(400.0), None, false, tol).expect("a quarter-pixel edit applies");
        s.execute("edit.transform", p).unwrap();
        let LayerContent::Shape(sh) = &s.active().unwrap().doc.layer(id).unwrap().content else { panic!("still a shape") };
        let c = sh.path.control_bounds().unwrap();
        assert!((c.2 - c.0 - 400.0).abs() < 1e-6, "the path is exactly 400 wide: {c:?}");
        // The field's own rounding (400.25 shown as 400.3) is not an edit.
        assert!(transform_params(id.0, bb, Some(400.3), None, false, tol).is_none());
        s.execute("layer.new.layer", json!({})).unwrap();
        let st = s.active().unwrap();
        assert_eq!(edit_tolerance(st.doc.layer(st.active_layer.unwrap()).unwrap(), step_px), 0.5, "a pixel layer keeps half a pixel");
    }
}

#[cfg(test)]
#[path = "path_components_properties_tests.rs"]
mod path_components_properties_tests;
