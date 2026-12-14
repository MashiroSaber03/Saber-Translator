//! The canvas's tool dispatcher. Every tool is a framework `CanvasTool` built for one pass over the app; the framework's
//! `ToolHost` runs it (press arena, momentary Hand and Zoom, stand-ins, autoscroll, snapping, readouts). This module
//! picks the tool for the pass, wraps it in the press preflight, runs the host and hands what the host reports to the
//! families that keep state between passes.
//!
//! A family tool holds the [`ToolScope`] and its own state, never a `&mut PhotocraftApp`: the scope gives the app to one
//! method at a time (`with_app`), so the host can borrow the app's `Ui` and the tool in the same pass.

// PLAN: the sheet's Files row says "no `mod crop`", but canvas-widgets-w20's decision (cw.P5) makes `canvas/tools/crop.rs`
// the adapter `run` calls (`crop::pass`, `crop::finish`); the `mod` line is declared here.
pub(crate) mod crop;
pub(crate) mod dialog;
pub(crate) mod move_tool;
pub(crate) mod retouch;
pub(crate) mod selection;

#[cfg(test)]
mod momentary_zoom_scrubby_tests;

use std::cell::RefCell;

use craft::behavior::geometry::SnapLine;
use craft::behavior::kurbo::Size;
use craft::behavior::{CancelReason, Cursor, GesturePhase, PointerButton};
use craft::draw::ui::{CropShown, CropToolPass};
use craft::keymap::{Key, Mods};
use craft::ui::canvas::{
    Autoscroll, CanvasTool, HandTool, Momentary, MomentaryCommands, NavigationOptions, NoTool, RotateViewTool, Snap, StandInKey, ToolAccess, ToolAction,
    ToolClaims, ToolContext, ToolHost, ToolHostResponse, ToolKey, ToolPass, ToolPath, ToolPointer, ToolRegion, ZoomTool,
};
use craft::ui::primitives::Draw;
use craft::ui::runtime::{keys, pointer};

use super::document_display::{self, CanvasHost};
use super::paint_mouse::{ColorHudPress, color_hud_press};
use super::scroll_all_windows::{self, Source};
use super::zoom_all_windows;
use crate::PhotocraftApp;
use crate::state::Tool;

/// A family tool built for one pass: it borrows the pass's [`ToolScope`] and its family's state.
pub(crate) type FamilyTool<'a> = Box<dyn CanvasTool + 'a>;

/// A tool borrowed for the host's run.
type DynTool<'x> = &'x mut (dyn CanvasTool + 'x);

/// The tool of the selection a canvas gesture began with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GesturePick {
    /// The armed pick of the top dialog.
    Dialog,
    /// The open Free Transform session's tool.
    Transform,
    /// The open symmetry session's tool.
    Symmetry,
    /// The selected family's tool.
    Selected,
}

/// Every canvas family's state between passes. `run` takes it out of the app for a pass (`std::mem::take`), so a family
/// reads its own state through the tool it is given, and readers outside a pass read the fields through the app.
// PLAN: each family module's `tool(scope, state, host)` / `drain(app, state, response)` path and state type follow cw.P1's
// family shape; the owners' sheets (w18 selection, w21 move, w22 retouch, w25 paint, w27 eyedropper, tools-w22 type,
// tools-w33 vector, tools-w44 gradient, tools-w51 analysis, tools-w66 artboard, tools-w6x frame, slice, perspective crop)
// fix the names.
pub(crate) struct CanvasTools {
    /// The Space, Cmd+Space and Alt+Space Hand and Zoom, held in place of the selected tool.
    pub(crate) momentary: Momentary,
    /// The Hand tool.
    pub(crate) hand: HandTool,
    /// The Zoom tool.
    pub(crate) zoom: ZoomTool,
    /// The Rotate View tool.
    pub(crate) rotate: RotateViewTool,
    /// The selection tools.
    pub(crate) selection: selection::SelectionTools,
    /// The Move tool, also the Command stand-in of the tools that take ⌘ as Move.
    pub(crate) mover: move_tool::MoveTool,
    /// The armed pick of the top dialog.
    pub(crate) dialog: dialog::DialogTools,
    /// Which tool of the selection the canvas's gesture in progress began with: set at each pass with no gesture, so
    /// a dialog pick, a Free Transform or a symmetry session that opens during another tool's drag leaves that drag
    /// its tool until it ends (the host keeps a gesture's tool only for stand-ins and momentary tools).
    gesture_pick: GesturePick,
    /// Brush, pencil, eraser, bucket and the other painting tools.
    pub(crate) paint: super::paint_tool::PaintState,
    /// The Eyedropper, also the Alt stand-in of the painting tools that sample.
    pub(crate) eyedropper: super::eyedropper_tool::EyedropperState,
    /// Pen, Freeform, Curvature, Path Selection and the shape tools.
    pub(crate) vector: crate::vector_ui::VectorTools,
    /// Type, Vertical Type and the two Type Masks.
    pub(crate) type_tool: crate::type_tool::TypeState,
    /// The live Gradient.
    pub(crate) gradient: crate::gradient_ui::tool::GradientDraw,
    /// Ruler, Color Sampler, Count and Note.
    pub(crate) analysis: crate::analysis::canvas::AnalysisTools,
    /// The Artboard tool.
    pub(crate) artboard: craft::draw::ui::artboard::ArtboardTool,
    /// The Frame tool.
    pub(crate) frame: crate::frame_tool::FrameTool,
    /// The Slice and Slice Select tools.
    pub(crate) slice: craft::draw::ui::slice::SliceTool,
    /// Patch, Content-Aware Move, Red Eye, Object Selection and the Clone Stamp and Healing source pick.
    pub(crate) retouch: retouch::RetouchTools,
    /// The Perspective Crop tool.
    pub(crate) perspective: crate::perspective_crop_ui::PerspectiveCrop,
    /// The Crop tool.
    pub(crate) crop: crate::crop_ui::CropHost,
    /// The document and canvas a running gesture began on: the canvas pass ends it with `tool_changed` once another
    /// document is the one shown.
    gesture_on: Option<(u64, CanvasHost)>,
    /// The active document which an inactive Eyedropper gesture deliberately left active.
    inactive_eyedropper_from: Option<u64>,
    /// The app context's frame loop for the canvas test driver (`canvas::testing`).
    #[cfg(test)]
    pub(crate) frames: Option<craft::ui::testing::Frames>,
    /// What the host reported in the document's own canvas pass, for the test driver's `tool_event`.
    #[cfg(test)]
    pub(crate) last_response: Option<ToolHostResponse>,
}

impl Default for CanvasTools {
    fn default() -> Self {
        let options = NavigationOptions::default();
        Self {
            momentary: Momentary::new(options),
            hand: HandTool::new(options),
            zoom: ZoomTool::new(options),
            rotate: RotateViewTool::default(),
            selection: Default::default(),
            mover: Default::default(),
            dialog: Default::default(),
            gesture_pick: GesturePick::Selected,
            paint: Default::default(),
            eyedropper: Default::default(),
            vector: Default::default(),
            type_tool: Default::default(),
            gradient: Default::default(),
            analysis: Default::default(),
            artboard: Default::default(),
            frame: Default::default(),
            slice: Default::default(),
            retouch: Default::default(),
            perspective: Default::default(),
            crop: Default::default(),
            gesture_on: None,
            inactive_eyedropper_from: None,
            #[cfg(test)]
            frames: None,
            #[cfg(test)]
            last_response: None,
        }
    }
}

/// The tool families: each has one module that builds its tool and drains what the host reported.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Family {
    /// Marquees, lassos, Magic Wand and Quick Selection.
    Selection,
    /// The Move tool.
    Move,
    /// The Hand tool.
    Hand,
    /// The Zoom tool.
    Zoom,
    /// The Rotate View tool.
    RotateView,
    /// The Crop tool.
    Crop,
    /// The Perspective Crop tool.
    PerspectiveCrop,
    /// Brushes, erasers, stamps, the toning tools, Gradient-less fills and the healing brushes.
    Paint,
    /// The Eyedropper.
    Eyedropper,
    /// Pen, Freeform, Curvature, anchor tools, Path Selection and the shape tools.
    Vector,
    /// The four Type tools.
    Type,
    /// The Gradient tool.
    Gradient,
    /// Ruler, Color Sampler, Count and Note.
    Analysis,
    /// The Artboard tool.
    Artboard,
    /// The Frame tool.
    Frame,
    /// Slice and Slice Select.
    Slice,
    /// Patch, Content-Aware Move, Red Eye and Object Selection.
    Retouch,
    /// The Edit Toolbar pseudo-tool (#17833): it does nothing on the canvas.
    Inert,
}

/// The family `tool` belongs to. Clone Stamp and Healing are painting tools whose Alt press is the retouch source pick;
/// Quick Selection paints its selection with a brush stroke, as they paint pixels.
pub(crate) fn family(tool: Tool) -> Family {
    match tool {
        Tool::RectMarquee
        | Tool::EllipseMarquee
        | Tool::SingleRowMarquee
        | Tool::SingleColumnMarquee
        | Tool::Lasso
        | Tool::PolygonLasso
        | Tool::MagneticLasso
        | Tool::MagicWand => Family::Selection,
        Tool::Move => Family::Move,
        Tool::Hand => Family::Hand,
        Tool::Zoom => Family::Zoom,
        Tool::RotateView => Family::RotateView,
        Tool::Crop => Family::Crop,
        Tool::PerspectiveCrop => Family::PerspectiveCrop,
        Tool::Eyedropper => Family::Eyedropper,
        Tool::ColorSampler | Tool::Ruler | Tool::Note | Tool::Count => Family::Analysis,
        Tool::Gradient => Family::Gradient,
        Tool::Type | Tool::VerticalType | Tool::HorizontalTypeMask | Tool::VerticalTypeMask => Family::Type,
        Tool::Artboard => Family::Artboard,
        Tool::Frame => Family::Frame,
        Tool::Slice | Tool::SliceSelect => Family::Slice,
        Tool::Patch | Tool::ContentAwareMove | Tool::RedEye | Tool::ObjectSelection => Family::Retouch,
        Tool::Pen
        | Tool::FreeformPen
        | Tool::CurvaturePen
        | Tool::AddAnchorPoint
        | Tool::DeleteAnchorPoint
        | Tool::ConvertPoint
        | Tool::PathSelection
        | Tool::DirectSelection
        | Tool::Rectangle
        | Tool::EllipseShape
        | Tool::Triangle
        | Tool::Polygon
        | Tool::Star
        | Tool::Line
        | Tool::CustomShape => Family::Vector,
        Tool::EditToolbar => Family::Inert,
        _ => Family::Paint,
    }
}

/// Whether holding ⌘ (Ctrl off the Mac) over `tool` makes the Move tool take the press: every tool but the ones ⌘ means
/// something else to (Hand, Rotate View, the crops, Slice, the path and shape tools, the Type tools) and the Edit
/// Toolbar pseudo-tool, which does nothing on the canvas. The Zoom tool is not one of them (#9931): ⌘ alone means
/// nothing to it, and ⌘Space is the momentary Zoom's key, which wins. Rotate View hands off
/// only drags, so it keeps the ordinary press behavior around guides and other controls. Perspective Crop hands off
/// only while nothing is pending (`perspective_crop_ui::hands_command_to_move`), so `run` reads its state. The
/// selection tools read ⌘ per press themselves and hand the press to the stand-in (`Ignored`) where ⌘ moves the layer.
/// `run` installs the Command stand-in by it. Snapping also considers the Rotate View and Perspective Crop handoffs.
pub(crate) fn takes_command_stand_in(tool: Tool) -> bool {
    !tool.is_type()
        && !matches!(family(tool), Family::Move | Family::Hand | Family::RotateView | Family::Crop | Family::PerspectiveCrop | Family::Slice | Family::Inert)
        && family(tool) != Family::Vector
}

/// The app for one tool method at a time. A tool in the pass holds the scope instead of `&mut PhotocraftApp`, so the
/// canvas's `Ui` and the tool coexist.
pub(crate) struct ToolScope<'a> {
    app: RefCell<&'a mut PhotocraftApp>,
    ctx: egui::Context,
}

impl<'a> ToolScope<'a> {
    fn new(app: &'a mut PhotocraftApp, ctx: egui::Context) -> Self {
        Self { app: RefCell::new(app), ctx }
    }

    /// A scope for a family tool's unit test, with no canvas pass.
    // PLAN: the contract takes `&PhotocraftApp`, but `with_app` hands out `&mut PhotocraftApp`; the constructor takes `&mut`.
    #[cfg(test)]
    pub(crate) fn for_test(app: &'a mut PhotocraftApp) -> Self {
        let ctx = super::testing::ctx(app);
        Self::new(app, ctx)
    }

    /// Runs `f` on the app. A nested call panics: a tool method calls `with_app` once at a time.
    pub(crate) fn with_app<R>(&self, f: impl FnOnce(&mut PhotocraftApp) -> R) -> R {
        f(&mut self.app.borrow_mut())
    }

    /// The egui context of the pass.
    pub(crate) fn ctx(&self) -> &egui::Context {
        &self.ctx
    }
}

/// Why a press with `tool` must not start: it would paint on or move a hidden target layer (the engine refuses the
/// command; refusing the press keeps the live stroke from drawing first).
fn hidden_target(app: &PhotocraftApp, tool: Tool) -> Option<&'static str> {
    let cmd = match tool {
        Tool::Move => "layer.translate",
        // The live Gradient makes a new Gradient Fill layer above the target, which Photoshop allows over a hidden
        // layer; only the classic one paints the target itself.
        Tool::Gradient if !app.ui.tool_options.gradient_classic => return None,
        // Every painting command follows the same target (layer, mask or channel) as a stroke.
        t if t.is_brushlike() || matches!(t, Tool::Gradient | Tool::PaintBucket | Tool::MagicEraser) => "paint.stroke",
        _ => return None,
    };
    photocraft_engine::hidden_target::refusal(&app.session, cmd, &serde_json::json!({}))
}

/// The press-time refusals: a hidden target layer, and for the tools with an alert in `brush_refusal` a locked layer or
/// a group's pixels. Those tools say why in an alert; the other tools say a hidden target in the status bar. True when
/// the press is refused.
fn press_refused(app: &mut PhotocraftApp, tool: Tool) -> bool {
    let hidden = hidden_target(app, tool);
    if let Some(message) = crate::brush_refusal::alert(app, tool, hidden.is_some()) {
        let _ = crate::dialogs::alerts::alert(app, message);
        return true;
    }
    if let Some(why) = hidden {
        if !quiet_hidden_refusal(app, tool) {
            app.ui.status = why.into();
            app.ui.status_error = true;
        }
        return true;
    }
    false
}

/// A Remove press on a hidden active pixel layer does nothing and says nothing, as in Photoshop (#12554). Only that
/// case was measured: a layer inside a hidden group, a targeted mask, Sample All Layers and the other layer kinds keep
/// the status-bar error. Hidden is checked before the lock, so a hidden layer with Lock All is quiet too.
fn quiet_hidden_refusal(app: &PhotocraftApp, tool: Tool) -> bool {
    if crate::brush_refusal::spot_healing_quiet(app, tool) {
        return true;
    }
    if tool != Tool::Remove || app.ui.tool_options.sample_all.remove || super::paint_target(app) != serde_json::json!("pixels") {
        return false;
    }
    let Some(st) = app.session.active() else { return false };
    let Some(id) = st.active_layer.filter(|&id| st.doc.layer(id).is_some_and(|l| matches!(l.content, photocraft_doc::LayerContent::Raster(_)))) else {
        return false;
    };
    let Some(path) = st.doc.path_of(id) else { return false };
    (1..path.len()).all(|n| path.get(..n).and_then(|p| st.doc.layer_at(p)).is_some_and(|l| l.visible))
}

/// A press with `tool` that would paint the pixels of a group (the active layer, with neither its mask, an alpha channel
/// nor the Quick Mask targeted): a group has none, so the press is refused with Photoshop's message. Returns whether it
/// was refused.
fn refuse_group(app: &mut PhotocraftApp, tool: Tool) -> bool {
    let group = crate::rasterize_prompt::paints_pixels(app, tool)
        && super::paint_target(app) == serde_json::json!("pixels")
        && app.session.active().and_then(|st| st.doc.layer(st.active_layer?)).is_some_and(photocraft_doc::Layer::is_group);
    if group {
        let message = crate::i18n::fmt(tl!("Could not use the {tool} because the target layer is a group."), &[("tool", tl!(tool.label()))]);
        crate::dialogs::alerts::alert(app, message);
    }
    group
}

/// The press preflight around the pass's tool (M21): the quick-pick chord and the press refusals come before any tool
/// or stand-in sees the press, and an arrow key the tool did not take nudges as the Move tool does.
struct Preflight<'a, 'x> {
    scope: &'a ToolScope<'a>,
    inner: DynTool<'x>,
    tool: Tool,
    /// A hosted dialog's pick runs the pass: its presses are the dialog's own, so the painting refusals and the quick-pick
    /// chord (which belong to the selected tool) do not apply.
    dialog: bool,
    /// The selected tool owns the normal canvas, with no dialog or session tool standing in.
    selected_canvas: bool,
    /// The selection tools' outline is open (a Polygonal or Magnetic Lasso being drawn): an arrow nudges it, not the
    /// layer. Read before the pass takes the families' state out of the app.
    outline_open: bool,
    /// The pass has an Alt stand-in, so a press the preflight hands on (`Ignored`) reaches it.
    alt_stand_in: bool,
    /// The pass's tool is the framework's Zoom tool, which takes every primary press, and the pass has a Command
    /// stand-in: a ⌘ primary press is the Move tool's (#9931).
    command_yields: bool,
    /// Rotate View's primary drag can go to Move when the unmodified Command chord is held.
    rotate_view_stand_in: bool,
    /// Perspective Crop with nothing pending gives a primary ⌘ press to Move; with ⌥ as well it still draws its box.
    perspective_stand_in: bool,
    /// The selected tool's own family tool takes the press: no dialog pick, open Free Transform or symmetry session
    /// stands in for it, so a press is a stroke attempt of the selected tool.
    own_tool: bool,
}

impl CanvasTool for Preflight<'_, '_> {
    fn each_pass(&mut self, cx: &mut ToolContext<'_>) {
        self.inner.each_pass(cx);
    }

    fn press(&mut self, pointer: &ToolPointer, cx: &mut ToolContext<'_>) -> ToolAction {
        let tool = self.tool;
        let doc = cx.space().map(|space| space.view.to_doc(pointer.pos));
        if self.selected_canvas
            && let Some(press) = color_hud_press(tool, pointer.button, pointer.mods)
        {
            if let ColorHudPress::Open = press
                && let Some(doc) = doc
            {
                self.scope.with_app(|app| crate::color_hud::open_for_canvas_tool(app, tool, pointer.pos, [doc.x, doc.y]));
            }
            // The HUD owns the held pointer independently. Spending the secondary press prevents
            // the underlying tool from dragging or issuing a context menu on release.
            return ToolAction::Done;
        }
        if pointer.button == PointerButton::Primary
            && !self.dialog
            && let Some(doc) = doc
        {
            if self.scope.with_app(|app| super::quick_pick::press(app, pointer, doc)) {
                return ToolAction::Done;
            }
            let at = [doc.x, doc.y];
            // Paint Bucket ⇧-click on the pasteboard sets the pasteboard colour (#12534): a
            // preference, so it runs before the painting refusals, as quick pick does.
            if tool == Tool::PaintBucket && self.scope.with_app(|app| super::paint_tool::bucket_pasteboard_click(app, at, pointer.mods)) {
                return ToolAction::Done;
            }
            // Let the Eyedropper take an Alt press that samples the shape tool's Fill.
            if self.alt_stand_in && self.scope.with_app(|app| super::cursor_policy::shape_alt_samples(app, pointer.mods, at[0], at[1])) {
                return ToolAction::Ignored;
            }
            // The Control+Alt resize drag changes the brush, not the layer: it runs where a stroke would be refused
            // (a hidden layer, a Clone Stamp without a source), as quick pick does before it.
            let resizes = crate::brush_resize::PaintResize::chord(tool, pointer.button, pointer.mods);
            if !resizes && self.refused(pointer, at) {
                return ToolAction::Done;
            }
        }
        self.inner.press(pointer, cx)
    }

    fn drag(&mut self, pointer: &ToolPointer, cx: &mut ToolContext<'_>) {
        self.inner.drag(pointer, cx);
    }

    fn release(&mut self, pointer: &ToolPointer, cx: &mut ToolContext<'_>) {
        self.inner.release(pointer, cx);
    }

    fn hover(&mut self, pointer: &ToolPointer, cx: &mut ToolContext<'_>) {
        self.inner.hover(pointer, cx);
    }

    fn cancel(&mut self, reason: CancelReason, cx: &mut ToolContext<'_>) {
        self.inner.cancel(reason, cx);
    }

    fn claims(&self) -> ToolClaims {
        self.inner.claims()
    }

    fn regions(&self) -> Vec<ToolRegion> {
        self.inner.regions()
    }

    fn key(&mut self, key: &ToolKey, cx: &mut ToolContext<'_>) -> bool {
        if self.inner.key(key, cx) {
            return true;
        }
        let ToolKey::Nudge { direction, mods, .. } = key else { return false };
        if cx.gesture_id().is_some() {
            return false;
        }
        let time = self.scope.ctx().input(|i| i.time);
        let outline_open = self.outline_open;
        self.scope.with_app(|app| crate::move_mods::arrow_key(app, *direction, *mods, time, outline_open))
    }

    fn paint(&self, draw: &Draw<'_>, cx: &ToolContext<'_>) {
        self.inner.paint(draw, cx);
    }

    fn cursor(&self, cx: &ToolContext<'_>) -> Cursor {
        self.inner.cursor(cx)
    }

    fn takes(&self, button: PointerButton, mods: Mods) -> bool {
        if self.selected_canvas && color_hud_press(self.tool, button, mods).is_some() {
            return true;
        }
        if !self.dialog && self.scope.with_app(|app| super::quick_pick::takes(app, mods)) {
            return true;
        }
        if self.command_yields && button == PointerButton::Primary && mods.cmd {
            return false;
        }
        if self.rotate_view_stand_in && button == PointerButton::Primary && mods == Mods::CMD {
            return false;
        }
        if self.perspective_stand_in && button == PointerButton::Primary && mods.cmd && !mods.alt {
            return false;
        }
        self.inner.takes(button, mods)
    }

    /// A quick-pick chord keeps the pointer: the press is the preflight's.
    fn lends(&self, cx: &ToolContext<'_>) -> bool {
        (self.dialog || !self.scope.with_app(|app| super::quick_pick::takes(app, cx.mods))) && self.inner.lends(cx)
    }

    fn autoscrolls(&self) -> bool {
        self.inner.autoscrolls()
    }

    fn autoscrolls_on_hover(&self) -> bool {
        self.inner.autoscrolls_on_hover()
    }

    fn view_only(&self) -> bool {
        self.inner.view_only()
    }

    fn takes_every_move(&self) -> bool {
        self.inner.takes_every_move()
    }

    fn access(&self, cx: &ToolContext<'_>) -> Option<ToolAccess> {
        self.inner.access(cx)
    }

    fn command_form(&self) -> ToolPath {
        self.inner.command_form()
    }
}

impl Preflight<'_, '_> {
    /// The refusals of a painting press: a hidden or locked target, a layer that must be rasterized first, a group, a
    /// Clone Stamp with no source, the Spot Healing Brush's Alt-click, and the first Mixer Brush stroke under a symmetry
    /// (its one-time alert). Each says why itself; true when the press is refused.
    fn refused(&self, pointer: &ToolPointer, at: [f64; 2]) -> bool {
        let tool = self.tool;
        let pressure = pointer.sample.pressure;
        let mods = pointer.mods;
        self.scope.with_app(|app| {
            // The Adjustment Brush paints a new layer's mask whatever the active layer is (hidden, locked, a group or
            // type): only Indexed Color refuses it (#12519).
            if tool == Tool::AdjustmentBrush {
                return crate::adjustment_brush::press_refused(app);
            }
            // Auto-Select's press picks the layer to move, so the hidden active layer is not its target.
            let picks = tool == Tool::Move && !crate::move_ui::moves_selected_pixels_with(app, tool) && app.ui.tool_options.move_auto_select != mods.cmd;
            // The Spot Healing Brush's Alt-click heals nothing whatever the target is, so its alert comes before the
            // target-painting refusals (#12563).
            crate::retouch_ui::spot_healing_alt_click(app, tool, mods)
                || (!picks && press_refused(app, tool))
                || crate::rasterize_prompt::intercept(app, tool, at[0], at[1], pressure)
                || refuse_group(app, tool)
                || crate::retouch_ui::clone_stamp_without_source(app, tool)
                || (self.own_tool && crate::symmetry_ui::unsupported_tool_alert(app, tool, mods))
        })
    }
}

/// What the canvas body reported for the host's pass of the same frame.
#[derive(Default)]
pub(crate) struct BodyShown {
    /// The Crop tool's frame.
    pub(crate) crop: Option<CropShown>,
    /// The canvas snap supplied to the Rotate View Move stand-in.
    pub(crate) move_snap: Option<Snap>,
    /// The snap lines of the open Free Transform's box, which its canvas tool hands to the host.
    pub(crate) transform_snapped: Vec<SnapLine>,
    /// The open Free Transform's preview, which the body adds to the canvas's picture slot after the document.
    pub(crate) transform_picture: Vec<egui::Shape>,
}

/// Borrows a family tool as the host's `dyn`.
fn dynamic<'x>(tool: &'x mut FamilyTool<'_>) -> DynTool<'x> {
    &mut **tool
}

/// Builds the pass's tool and the stand-ins, wraps the tool in the preflight and calls `f` with it and the tool host
/// over the momentary set and the stand-ins, so the pass (`run`) and the cancel (`tool_changed`) pick from the same
/// tools. The tool is, in order: the top dialog's armed pick, the open Free Transform's tool, the painting tool with a
/// symmetry session, else the selected tool's family. The crop pass finishes after `f`, with the app free again.
fn with_rig<R>(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    host: CanvasHost,
    tools: &mut CanvasTools,
    stand_ins: bool,
    shown: BodyShown,
    f: impl FnOnce(&mut dyn CanvasTool, ToolHost<'_>) -> R,
) -> R {
    let tool = app.ui.tool;
    let fam = family(tool);
    let primary = host.is_primary(app);
    let scale_ruler = crate::analysis::canvas::scale_ruler_on(app, host);
    let in_gesture = ToolHost::in_gesture(ctx, host.canvas_id());
    // The one Zoom tool keeps the press of the canvas it began on, and its pass advances that press; another
    // canvas (an Arrange tile beside it) runs no Zoom tool until the press ends, or it would take the press's view.
    let zoom_elsewhere = tools.gesture_on.is_some_and(|(_, on)| on != host && ToolHost::in_gesture(ctx, on.canvas_id()));
    // Tools that own state the app lends nobody are built before the scope takes the app. The Crop tool edits the active
    // document's frame, so only that document's canvas runs it (#18368); a gesture keeps it to its cancel.
    let crops_here = app.session.active_index() == Some(host.idx) || in_gesture;
    let crop_run = (fam == Family::Crop && crops_here).then(|| crate::crop_ui::CropRun::of(app)).flatten();
    let mut crop_tool = crop_run.as_ref().map(|_| std::mem::take(&mut tools.crop.tool));
    if in_gesture && tools.gesture_pick == GesturePick::Dialog {
        dialog::end_if_disarmed(app, &mut tools.dialog, host);
    }
    // The open Free Transform session moves into the pass and back after it, so its tool borrows the session, not the
    // app. Only the primary canvas draws and drives the box; a secondary window's tool is the selected tool's own. A
    // gesture another pick began leaves it in the app, where that tool edits it: the Frame tool's press on an image
    // handle opens the session and its drag moves the box.
    let transform_open = app.ui.transform.is_some();
    let lends_transform = stand_ins && !scale_ruler && (!in_gesture || tools.gesture_pick == GesturePick::Transform);
    let free_transform = if lends_transform { app.ui.transform.take() } else { None };
    let BodyShown { crop: crop_shown, move_snap, transform_snapped, .. } = shown;
    let mut transform = free_transform.as_ref().map(|session| crate::transform_tool::canvas_tool(session, transform_snapped));
    // The symmetry session moves into the pass the same way.
    let symmetry_transform = if stand_ins && fam == Family::Paint { app.ui.symmetry_transform.take() } else { None };
    let mut symmetry = symmetry_transform.as_ref().and_then(|t| crate::symmetry_ui::session_tool(app, t));
    let mut crop_pass = match (crop_tool.as_mut(), crop_run.as_ref()) {
        (Some(tool), Some(run)) => Some(crop::pass(tool, run, ctx, crop_shown)),
        _ => None,
    };
    let rotate_view = fam == Family::RotateView;
    // No stand-in at all while anything is pending: the tool answers a press off its quad `Ignored`, and the host hands
    // an ignored press to the stand-in of a held key.
    let perspective_idle = fam == Family::PerspectiveCrop && crate::perspective_crop_ui::hands_command_to_move(&tools.perspective);
    let command_wanted = stand_ins && !scale_ruler && !transform_open && (rotate_view || perspective_idle || takes_command_stand_in(tool));
    let alt_wanted = stand_ins && !transform_open && super::cursor_policy::alt_eyedropper(tool);
    let source_wanted = stand_ins && matches!(tool, Tool::CloneStamp | Tool::Healing);

    let CanvasTools {
        momentary,
        hand,
        zoom,
        rotate,
        selection,
        mover,
        dialog,
        gesture_pick,
        paint,
        eyedropper,
        vector,
        type_tool,
        gradient,
        analysis,
        artboard,
        frame,
        slice,
        retouch,
        perspective,
        ..
    } = tools;
    let outline_open = selection.outline_open();
    let result = {
        let scope = ToolScope::new(app, ctx.clone());
        let mut boxed: Option<FamilyTool<'_>> = None;
        let mut command_t: Option<FamilyTool<'_>> = None;
        let mut alt_t: Option<FamilyTool<'_>> = None;
        let mut mover = Some(mover);
        let mut eyedropper = Some(eyedropper);
        let mut retouch = Some(retouch);
        // A gesture keeps the pick it began with; with none running the dialog's pick, then a Free Transform, then a
        // symmetry session, then the family's tool.
        let began = in_gesture.then_some(*gesture_pick);
        let may = |pick: GesturePick| began.is_none_or(|began| began == pick);
        let dialog_picked = may(GesturePick::Dialog)
            && dialog::dialog_tool(&scope, dialog, host).is_some_and(|picked| {
                boxed = Some(picked);
                true
            });
        let transform_picked = !dialog_picked && transform.is_some() && may(GesturePick::Transform);
        let symmetry_picked = !dialog_picked && !transform_picked && symmetry.is_some() && may(GesturePick::Symmetry);
        if !in_gesture {
            *gesture_pick = match (dialog_picked, transform_picked, symmetry_picked) {
                (true, _, _) => GesturePick::Dialog,
                (_, true, _) => GesturePick::Transform,
                (_, _, true) => GesturePick::Symmetry,
                _ => GesturePick::Selected,
            };
        }
        let selected: DynTool<'_> = 'select: {
            if dialog_picked && let Some(picked) = boxed.as_mut() {
                break 'select dynamic(picked);
            }
            if transform_picked && let Some(t) = transform.as_mut() {
                break 'select t as &mut dyn CanvasTool;
            }
            if symmetry_picked && let Some(t) = symmetry.as_mut() {
                break 'select t as &mut dyn CanvasTool;
            }
            match fam {
                Family::Hand => hand as &mut dyn CanvasTool,
                Family::Zoom if zoom_elsewhere => dynamic(boxed.insert(Box::new(NoTool))),
                Family::Zoom => zoom as &mut dyn CanvasTool,
                Family::RotateView => rotate as &mut dyn CanvasTool,
                Family::Crop => match crop_pass.as_mut() {
                    Some(pass) => pass as &mut dyn CanvasTool,
                    None => dynamic(boxed.insert(Box::new(NoTool))),
                },
                Family::Selection => dynamic(boxed.insert(selection::tool(&scope, selection, host))),
                Family::Move => match mover.take() {
                    Some(state) => dynamic(boxed.insert(move_tool::tool(&scope, state, host, false, None))),
                    None => dynamic(boxed.insert(Box::new(NoTool))),
                },
                Family::Paint => dynamic(boxed.insert(super::paint_tool::tool(&scope, paint, host))),
                Family::Eyedropper => match eyedropper.take() {
                    Some(state) => {
                        // The points are the active document's: another document's canvas carries none.
                        let active = scope.with_app(|app| app.session.active_index() == Some(host.idx));
                        let samplers = if active { crate::analysis::canvas::sampler_pass(&scope, analysis) } else { None };
                        dynamic(boxed.insert(super::eyedropper_tool::tool(&scope, state, host, samplers)))
                    }
                    None => dynamic(boxed.insert(Box::new(NoTool))),
                },
                Family::Vector => dynamic(boxed.insert(crate::vector_ui::host::tool(&scope, vector, host))),
                Family::Type => dynamic(boxed.insert(crate::type_tool::tool(&scope, type_tool, host))),
                Family::Gradient => dynamic(boxed.insert(crate::gradient_ui::tool::tool(&scope, gradient, host))),
                Family::Analysis => dynamic(boxed.insert(crate::analysis::canvas::tool(&scope, analysis, host))),
                Family::Artboard => dynamic(boxed.insert(crate::artboard_tool::tool(&scope, artboard, host))),
                Family::Frame => dynamic(boxed.insert(crate::frame_tool::tool(&scope, frame, host))),
                Family::Slice => dynamic(boxed.insert(crate::slice_ui::tool(&scope, slice, host))),
                Family::Retouch => match retouch.take() {
                    Some(state) => dynamic(boxed.insert(retouch::tool(&scope, state, host))),
                    None => dynamic(boxed.insert(Box::new(NoTool))),
                },
                Family::PerspectiveCrop => dynamic(boxed.insert(crate::perspective_crop_ui::tool(&scope, perspective, host))),
                Family::Inert => dynamic(boxed.insert(Box::new(NoTool))),
            }
        };
        if command_wanted
            && !dialog_picked
            && let Some(state) = mover.take()
        {
            command_t = Some(move_tool::tool(&scope, state, host, rotate_view, move_snap.as_ref()));
        }
        if alt_wanted
            && !dialog_picked
            && let Some(state) = eyedropper.take()
        {
            alt_t = Some(super::eyedropper_tool::stand_in_tool(&scope, state, host));
        } else if source_wanted
            && !dialog_picked
            && let Some(state) = retouch.take()
        {
            alt_t = Some(retouch::source_tool(&scope, state, host));
        }
        let alt_stand_in = alt_t.is_some();
        let command_yields = command_t.is_some() && fam == Family::Zoom;
        let rotate_view_stand_in = rotate_view && command_t.is_some();
        let perspective_stand_in = perspective_idle && command_t.is_some();
        let mut pre = Preflight {
            scope: &scope,
            inner: selected,
            tool,
            dialog: dialog_picked || scale_ruler,
            selected_canvas: primary && !(dialog_picked || scale_ruler || transform_picked || symmetry_picked),
            outline_open,
            alt_stand_in,
            command_yields,
            rotate_view_stand_in,
            perspective_stand_in,
            own_tool: !dialog_picked && !transform_picked && !symmetry_picked,
        };
        let mut tool_host = ToolHost::new().momentary(momentary);
        if let Some(mover) = command_t.as_mut() {
            tool_host = tool_host.stand_in(StandInKey::Command, dynamic(mover));
        }
        if let Some(stand_in) = alt_t.as_mut() {
            tool_host = tool_host.stand_in(StandInKey::Alt, dynamic(stand_in));
        }
        f(&mut pre, tool_host)
    };
    let transform_keys = transform.as_mut().map(|t| t.take_keys());
    drop(transform);
    // A session a tool opened in the pass (no session was lent) stays.
    if free_transform.is_some() {
        app.ui.transform = free_transform;
    }
    if let Some(keys) = transform_keys {
        crate::transform_tool::tool_keys(app, keys);
    }
    let symmetry_events = symmetry.as_mut().map(|t| t.take_events());
    drop(symmetry);
    if symmetry_transform.is_some() {
        app.ui.symmetry_transform = symmetry_transform;
    }
    if let Some(events) = symmetry_events {
        crate::symmetry_ui::finish_tool(app, events);
    }
    if let Some(pass) = crop_pass {
        let output = CropToolPass::finish(pass);
        if let Some(tool) = crop_tool {
            tools.crop.tool = tool;
        }
        crop::finish(app, &mut tools.crop.tool, output);
    }
    result
}

/// Runs the tool host for the canvas `host` on the canvas's tool input `out`, in the canvas's body after its controls
/// (`shown` is what they reported) and before its picture, and applies what it reports: the view a tool or the
/// autoscroll moved (in the response's `view`), the Scroll All Windows follow, and each family's drain, which feeds
/// the picture of the same pass. Tools are active only on the document's own canvas (`CanvasHost::primary`).
pub(crate) fn run(app: &mut PhotocraftApp, ui: &egui::Ui, host: CanvasHost, out: &ToolPass, shown: BodyShown) -> ToolHostResponse {
    let ctx = ui.ctx().clone();
    let scoped_eyedropper = super::sampling::has_inactive_source(app);
    if app.ui.tool == Tool::Eyedropper && app.session.active_index() != Some(host.idx) && !scoped_eyedropper {
        // Let the pane or window activate the document without running the Eyedropper.
        // The host still records the view and reports ordinary secondary context requests.
        return ToolHost::new().run(ui, out, &mut NoTool);
    }
    let primary = host.is_primary(app);
    let mut tools = std::mem::take(&mut app.canvas_tools);
    let tool = app.ui.tool;
    if primary
        && !ToolHost::in_gesture(&ctx, host.canvas_id())
        && (!matches!(tool, Tool::RectMarquee | Tool::EllipseMarquee | Tool::SingleRowMarquee | Tool::SingleColumnMarquee) || app.current_zoom() != 1.0)
    {
        tools.selection.cancel_rectangle_scan();
    }
    // A tool switch ends the other lassos' outlines between presses; a gesture keeps its tool (`ToolHost`).
    if primary && !ToolHost::in_gesture(&ctx, host.canvas_id()) {
        tools.selection.end_outlines_but(tool);
    }
    let navigation = document_display::navigation(app);
    // A pick a dialog arms on the canvas stands in for the selected tool, so the Hand's Cmd and Alt zoom is not in effect.
    let dialog_picks = app.session.active_index() == Some(host.idx) && crate::dialogs::canvas_input::armed(app).is_some();
    // Shift+Alt+right belongs to the selected Hand's HUD. Alt+primary still lends the Zoom tool,
    // and an actual held Space command still routes independently inside Momentary.
    let hand_hud_press =
        primary && tool == Tool::Hand && out.press.phase.start().is_some_and(|start| color_hud_press(tool, start.button, out.press.mods).is_some());
    tools.momentary.hand_selected(tool == Tool::Hand && app.ui.transform.is_none() && !dialog_picks && !hand_hud_press);
    let mut momentary_navigation = navigation;
    if !app.ui.tool_options.zoom_scrubby {
        let mods = pointer::mods(&ctx);
        // Use the same held Space and modifiers as ToolHost. ZoomDrag keeps this choice from the pointer press.
        if (mods.cmd || mods.ctrl) && !mods.alt && tools.momentary.held() != Some(MomentaryCommands::ZoomOut) && keys::held(&ctx).contains(&Key::Space) {
            momentary_navigation.scrubby_zoom = false;
        }
    }
    tools.momentary.set_options(momentary_navigation);
    tools.hand.options = navigation;
    // The selected Zoom tool has its own direction and uses the option even without a held Space.
    tools.zoom.out = !app.ui.tool_options.zoom_in && !crate::spring_tools::holds(app, Tool::Zoom);
    tools.zoom.options = navigation;
    tools.zoom.options.scrubby_zoom = app.ui.tool_options.zoom_scrubby;
    // At the minimum, a zoom-out click steps up once and the next one returns. Only the selected tool's clicks do:
    // View > Zoom Out and the held-key zooms keep stopping at the minimum.
    tools.zoom.options.zoom_out_click_toggles_minimum = true;
    let smart = super::snap_ui::smart_guide_color(app);
    // A Zoom tool held by its key (spring-loaded) zooms only its own view: Zoom All Windows is the selected tool's.
    let temporary = crate::spring_tools::holds(app, tool);
    let mut response = with_rig(app, &ctx, host, &mut tools, primary, shown, |selected, tool_host| {
        tool_host.smart_guide_color(smart).temporary_tool(temporary).run(ui, out, selected)
    });
    // The autoscroll moves the view the pass ended with; the caller copies the response's view into its own.
    if let (Some(scroll), Some(space)) = (response.scroll, out.space.as_ref()) {
        let size = app.session.documents().get(host.idx).map(|state| Size::new(f64::from(state.doc.size.width), f64::from(state.doc.size.height)));
        if let Some(size) = size {
            let mut view = response.view.unwrap_or(space.view);
            if Autoscroll::scroll(&mut view, scroll, size).is_some() {
                response.view = Some(view);
            }
        }
        craft::ui::runtime::frame::request_repaint(&ctx);
    }
    match response.gesture {
        Some(GesturePhase::Begin) => {
            tools.gesture_on = app.session.documents().get(host.idx).map(|state| (state.doc.id.0, host));
            tools.inactive_eyedropper_from = if scoped_eyedropper { app.session.active().map(|state| state.doc.id.0) } else { None };
        }
        Some(GesturePhase::Commit | GesturePhase::Cancel) if tools.gesture_on.is_none_or(|(_, owner)| owner == host) => {
            tools.gesture_on = None;
            tools.inactive_eyedropper_from = None;
        }
        _ => {}
    }
    after_run(app, &mut tools, host, &response);
    #[cfg(test)]
    if primary {
        tools.last_response = Some(response.clone());
    }
    app.canvas_tools = tools;
    response
}

/// The regions the tool of the canvas `host`'s next pass claims over the canvas controls (`CanvasTool::regions`), for
/// `Canvas::tool_regions`: asked before the canvas shows, from the same pick as the pass (`with_rig`). Tools run in the
/// document's own canvas only (`CanvasHost::primary`), so the other canvases claim nothing.
pub(crate) fn claimed_regions(app: &mut PhotocraftApp, ctx: &egui::Context, host: CanvasHost) -> Vec<ToolRegion> {
    let primary = host.is_primary(app);
    if !primary {
        return Vec::new();
    }
    let mut tools = std::mem::take(&mut app.canvas_tools);
    let regions = with_rig(app, ctx, host, &mut tools, primary, BodyShown::default(), |selected, _| selected.regions());
    app.canvas_tools = tools;
    regions
}

/// Ends a gesture that began on another document than the one the canvas `host` shows now: a document switch while the
/// button is down. Call it at the start of the canvas pass of the active document.
pub(crate) fn end_foreign_gesture(app: &mut PhotocraftApp, ctx: &egui::Context, shown: u64) {
    let Some((started, host)) = app.canvas_tools.gesture_on else { return };
    if app.canvas_tools.inactive_eyedropper_from == Some(shown) && inactive_eyedropper_owns(app, host) {
        return;
    }
    if started != shown {
        app.canvas_tools.gesture_on = None;
        app.canvas_tools.inactive_eyedropper_from = None;
        tool_changed(app, ctx, host);
    }
}

/// A held inactive Eyedropper drag retains its source even after the pointer or modifiers move.
pub(super) fn inactive_eyedropper_owns(app: &PhotocraftApp, host: CanvasHost) -> bool {
    app.ui.tool == Tool::Eyedropper
        && !app.dialog_open()
        && app.canvas_tools.inactive_eyedropper_from.is_some()
        && app.canvas_tools.inactive_eyedropper_from == app.session.active().map(|state| state.doc.id.0)
        && app
            .canvas_tools
            .gesture_on
            .is_some_and(|(doc, owner)| owner == host && app.session.documents().get(host.idx).is_some_and(|state| state.doc.id.0 == doc))
        && ToolHost::in_gesture(app.ctx(), host.canvas_id())
}

/// What the app does with a finished pass of the host: each family takes its gesture's events (the painting family
/// first, so a fed stroke shows in the pass's picture), and a pan or a Zoom click follows into the other windows when
/// Scroll All Windows or Zoom All Windows asks.
pub(crate) fn after_run(app: &mut PhotocraftApp, tools: &mut CanvasTools, host: CanvasHost, response: &ToolHostResponse) {
    super::paint_tool::drain(app, &mut tools.paint, response);
    selection::drain(app, &mut tools.selection, response);
    super::eyedropper_tool::drain(app, &mut tools.eyedropper, response);
    crate::vector_ui::host::drain(app, &mut tools.vector, response);
    crate::type_tool::drain(app, &mut tools.type_tool, response);
    crate::gradient_ui::tool::drain(app, &mut tools.gradient, response);
    crate::analysis::canvas::drain(app, &mut tools.analysis, response);
    crate::artboard_tool::drain(app, &mut tools.artboard, &mut tools.mover, response);
    crate::frame_tool::drain(app, &mut tools.frame, response);
    crate::slice_ui::drain(app, &mut tools.slice, response);
    retouch::drain(app, &mut tools.retouch, response);
    crate::perspective_crop_ui::drain(app, &mut tools.perspective, response);
    // The other views follow the canvas `host` the pass ran on: the document's own canvas or a New Window for Document.
    let source = host.window.map_or(Source::Main(host.idx), Source::Window);
    if let Some(pan) = response.pan {
        scroll_all_windows::follow(app, source, pan);
    }
    if let Some(step) = response.zoom_step {
        zoom_all_windows::follow(app, source, step);
    }
    // PLAN: the sheet sends `response.ignored_press` under Blur Gallery to the momentary Zoom (p01 §2.2 dialog row); the
    // framework gives a press no way to start a momentary tool, so the press stays ignored.
}

/// Ends the gesture of the canvas `host` now, without a commit: the tool or the document changed. Call it before the
/// app replaces the tool, with `app.ui.tool` still the selected tool of the gesture's pass. The host is built with the
/// pass's stand-ins and momentary set, so a gesture the ⌘ Move, an Alt stand-in or a held Hand runs is cancelled on
/// that tool. The one cancel path of the canvas tools.
pub(crate) fn tool_changed(app: &mut PhotocraftApp, ctx: &egui::Context, host: CanvasHost) {
    let mut tools = std::mem::take(&mut app.canvas_tools);
    let id = host.canvas_id();
    let primary = host.is_primary(app);
    with_rig(app, ctx, host, &mut tools, primary, BodyShown::default(), |selected, tool_host| {
        // A cancel asks for nothing the app acts on: no PhotoCraft tool opens a link when its gesture is cancelled.
        let _ = tool_host.cancel(ctx, id, selected, CancelReason::HostChanged);
    });
    app.canvas_tools = tools;
}

/// Cancels the gesture that belongs to `doc`, using its original canvas even if the document has closed.
pub(crate) fn cancel_document_gesture(app: &mut PhotocraftApp, ctx: &egui::Context, doc: photocraft_doc::DocId) {
    let Some((_, host)) = app.canvas_tools.gesture_on.filter(|(owner, _)| *owner == doc.0) else { return };
    app.canvas_tools.gesture_on = None;
    app.canvas_tools.inactive_eyedropper_from = None;
    if ToolHost::in_gesture(ctx, host.canvas_id()) {
        tool_changed(app, ctx, host);
    }
}

/// Whether the active document's own canvas has a gesture running, for the readers with no `Context` at hand.
pub(crate) fn in_gesture(app: &PhotocraftApp) -> bool {
    let Some(idx) = app.session.active_index() else { return false };
    ToolHost::in_gesture(app.ctx(), CanvasHost::primary(app, idx).canvas_id())
}
