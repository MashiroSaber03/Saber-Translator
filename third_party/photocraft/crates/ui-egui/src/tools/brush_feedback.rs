//! The brush feedback the Canvas body shows after the displays: the stroke's footprint trail, the
//! Clone Source crosshair and overlay, the smoothing string, the Object Finder highlight, the ⇧
//! line preview and the brush-resize preview. It also shows the tip cell outline of the Pencil, or
//! the Eraser in Pencil or Block mode, in place of a pointer the tool's cursor hid: not after the
//! displays but right after the tools run, before the picture ([`show_tip_cell`]). Each part reads
//! its own state and shows nothing when its input is absent, so a pass without a stroke, marker,
//! finder, ⇧, resize or hidden pointer costs only the checks. The module is `brush_feedback`
//! because `crate::tool_feedback` is the canvas's own.

use craft::behavior::geometry::Homography;
use craft::behavior::kurbo::{self, Point, Shape as _};
use craft::behavior::{Cursor, PaintedCursor};
use craft::ui::canvas::RasterDisplay;
use craft::ui::canvas_controls::brush::{SourceMarker, TipCell};
use craft::ui::canvas_controls::{HoverOutline, HoverShape, StraightLinePreview};
use craft::ui::contract::Show as _;
use craft::ui::style::DataColor;

use crate::PhotocraftApp;
use crate::state::Tool;

/// Shows the brush feedback over the canvas body. `rect` is the body's rect and `pointer` its
/// hover position this pass; the parts that follow the pointer show only on the active document's
/// main canvas. `active` is whether this canvas shows the active document: the Object Finder's
/// preview and the live stroke's string are that document's, so only its canvases show them.
/// Called once per pass after the displays, in the order the parts stack. The tip cell is not one
/// of them: the canvas shows it with [`show_tip_cell`] right after the tools run.
pub(crate) fn show(ui: &mut egui::Ui, app: &mut PhotocraftApp, rect: egui::Rect, pointer: Option<egui::Pos2>, active: bool) {
    crate::stroke_trail::show(ui, app, rect);
    show_source_marker(ui, app, rect);
    let at = pointer.filter(|p| rect.contains(*p)).and_then(|p| crate::canvas::document_display::doc_point_at(app, p));
    // The Clone Source panel's X/Y read the pairing at the last hover point (#13124): a new point
    // repaints so the panel shows it.
    if let Some(at) = at
        && crate::preset_panels::remember_clone_cursor(app, [at.x, at.y])
    {
        ui.ctx().request_repaint();
    }
    show_clone_overlay(ui, app, at, rect);
    if active {
        show_smoothing_string(ui, app, rect);
        crate::object_finder::show(ui, app, rect, at);
    }
    if let Some(at) = at {
        let shift = craft::ui::runtime::pointer::mods(ui.ctx()).shift;
        let tool = app.ui.tool;
        crate::stroke_constraint::show_line_preview(ui, app, at, tool, shift);
    }
    app.brush_resize.show_preview(ui, app, rect);
}

/// The Clone Source crosshair, while a Clone Stamp or Healing Brush stroke paints.
fn show_source_marker(ui: &mut egui::Ui, app: &PhotocraftApp, rect: egui::Rect) {
    let Some(at) = crate::canvas::paint_tool::stroking(app).and_then(|s| s.points.last()).map(|p| [p[0], p[1]]) else { return };
    let Some(p) = crate::retouch_ui::source_marker_point(app, Some(at)) else { return };
    SourceMarker::new(tl!("Clone source"), Point::new(p[0], p[1])).show_at(ui, rect);
}

/// The Clone Source overlay under the brush: the source's pixels at the hover point, shown through
/// a mapped raster display. It hides while the brush is being resized and while Alt is held (Alt
/// picks a new source).
fn show_clone_overlay(ui: &mut egui::Ui, app: &mut PhotocraftApp, at: Option<Point>, rect: egui::Rect) {
    let Some(at) = at else { return };
    if !matches!(app.ui.tool, Tool::CloneStamp | Tool::Healing) {
        return;
    }
    if app.brush_resize.active() || craft::ui::runtime::pointer::mods(ui.ctx()).alt {
        return;
    }
    let Some(source) = crate::canvas::strokes::clone_source(app, [at.x, at.y]) else { return };
    let corners = source.corners.map(|c| Point::new(c[0], c[1]));
    let Some(frame) = Homography::unit_to_quad(corners) else { return };
    RasterDisplay::new(tl!("Clone source overlay"), &source).mapped(frame, 1).show_at(ui, rect);
}

/// The brush leash: the line from the brush end to the pointer's end, in the Brush Leash colour with
/// no halo, while a stroke's live preview lags and Show Brush Leash While Smoothing is on. In Pulled
/// String Mode the brush end is ringed with the string's reach from the press on, leash or not, so
/// a stroke that has not pulled the string taut yet still shows why it paints nothing (#21276).
fn show_smoothing_string(ui: &mut egui::Ui, app: &PhotocraftApp, rect: egui::Rect) {
    let Some(idx) = app.session.active_index() else { return };
    let Some(live) = crate::canvas::strokes::live_stroke(app, idx) else { return };
    let cursors = &app.session.prefs().cursors;
    let leash = live.smoothing_string().filter(|_| cursors.show_brush_leash_while_smoothing);
    let pulled = live.pulled_string();
    let (brush_end, pointer_end) = match (leash, pulled) {
        (Some(ends), _) => ends,
        // No leash: a line of no length draws only the ring.
        (None, Some((brush_end, _))) => (brush_end, brush_end),
        (None, None) => return,
    };
    let [r, g, b] = crate::color_picker_ui::parse_hex(&cursors.brush_leash_color).map_or([255, 74, 255], |c| c.map(|v| (v * 255.0).round() as u8));
    let mut line = StraightLinePreview::new(tl!("Brush Leash"), Point::new(brush_end[0], brush_end[1]), Point::new(pointer_end[0], pointer_end[1]))
        .color(DataColor::new(egui::Color32::from_rgb(r, g, b)));
    if let Some((_, reach)) = pulled {
        line = line.ring(reach);
    }
    line.show_at(ui, rect);
}

/// The pixel cell of the Pencil, or the Eraser in Pencil or Block mode, under a pointer the tool's cursor hid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TipCellOutline {
    /// The cell, in document units.
    pub(crate) cell: kurbo::Rect,
    /// A disc rather than a square.
    pub(crate) round: bool,
    /// The cell's screen bounding box is its outline: the view is turned a multiple of 90°, so a square's edges lie
    /// along the screen's axes, and a disc's pixels are square, so it stays a circle.
    pub(crate) boxed: bool,
}

/// The pixel cell of the Pencil, or the Eraser in Pencil or Block mode, in the place of the pointer the tool's cursor
/// hid this pass (`brush_cursor::cursor`): without it nothing shows where the pointer is (#21130). Called after the
/// tools run, with the cursor they asked for; `app.tip_cell` is cleared before they run.
pub(crate) fn show_tip_cell(ui: &mut egui::Ui, app: &mut PhotocraftApp, rect: egui::Rect, cursor: Option<&Cursor>) {
    let Some(tip) = app.tip_cell.take() else { return };
    if cursor != Some(&Cursor::Painted(PaintedCursor::Hidden)) {
        return;
    }
    if tip.boxed {
        TipCell::new(tip.cell, tip.round).show_at(ui, rect);
        return;
    }
    // `TipCell` outlines the cell's screen bounding box, as a circle for a disc: in a turned view that box is upright
    // and wider than the cell, and with non-square pixels a disc is an ellipse. The same halo-and-line outline along
    // the cell's own path through the view instead.
    let path = if tip.round { kurbo::Circle::new(tip.cell.center(), tip.cell.width() / 2.0).to_path(1e-3) } else { tip.cell.to_path(0.0) };
    HoverOutline::new(tl!("Tip cell"), Some(HoverShape::Path(path))).show_at(ui, rect);
}
