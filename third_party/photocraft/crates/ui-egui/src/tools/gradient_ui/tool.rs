//! The Gradient tool's canvas gesture: a drag draws a gradient. In live mode it makes a Gradient Fill layer
//! (`gradient.fill.create`) or redraws the active one (`gradient.fill.set`); in classic mode it paints the pixels
//! (`paint.gradient`). The handles of an existing gradient are the canvas body's (`live_overlay`), which takes a press
//! on them before it reaches this tool.

use craft::behavior::kurbo::Point;
use craft::behavior::{CancelReason, Cursor, CursorIcon, GesturePhase, PointerButton};
use craft::keymap::{Key, Mods};
use craft::ui::canvas::{CanvasTool, ContextSource, ToolAccess, ToolAction, ToolContext, ToolHostResponse, ToolPath, ToolPointer};
use craft::ui::primitives::{DataWidth, Draw, PaintShape};
use craft::ui::style::DataColor;
use egui::{Color32, Pos2};
use photocraft_doc::LayerId;
use serde_json::json;

use super::{active_gradient, cmds, create_params, dist, live_mode};
use crate::PhotocraftApp;
use crate::canvas::document_display::CanvasHost;
use crate::canvas::tools::{FamilyTool, ToolScope};

/// The Info panel instructions for Gradient and its temporary Move tool.
pub(crate) fn info_hint(mods: Mods) -> [Option<&'static str>; 2] {
    if mods.cmd && cfg!(target_os = "macos") {
        [Some(tl!("Drag to move the layer or selection.")), Some(tl!("Shift and Option change the move options."))]
    } else if mods.cmd {
        [Some(tl!("Drag to move the layer or selection.")), Some(tl!("Shift and Alt change the move options."))]
    } else if mods.is_none() {
        [Some(tl!("Drag to fill with a gradient.")), None]
    } else {
        [None, None]
    }
}

/// How far, in screen pixels, the pointer must move from the press before the drag starts, as in the reference
/// application (#17520): a press, a smaller move and a release change nothing. At 100 % zoom that is 4 document
/// pixels on any display.
const MIN_DRAG: f32 = 4.0;

/// The drag in progress, kept in `CanvasTools::gradient`. Points are document pixels.
#[derive(Debug, Default)]
pub(crate) struct GradientDraw {
    /// Where the press landed; `None` while no drag runs.
    pub(crate) from: Option<[f32; 2]>,
    /// Where the pointer is now, ⇧-snapped to 45° from `from`.
    pub(crate) to: [f32; 2],
    /// The active gradient layer the drag redraws (live mode), else it makes a new one.
    pub(crate) redraw: Option<LayerId>,
    /// Whether the last sample snapped to 45°.
    pub(crate) shift: bool,
    /// Whether this press draws or redraws a live fill, which Space can translate.
    live: bool,
    /// The previous unsnapped pointer sample, for translating both endpoints by the same delta.
    last_pointer: [f32; 2],
    /// Whether the pointer has moved `MIN_DRAG` screen pixels from the press: only then does the release draw (unless
    /// it ends back on the press point).
    pub(crate) started: bool,
    /// Whether the drag has started and is not back on its press point, so a right press that ends it makes the
    /// gradient, as a release there would.
    far: bool,
    /// The first qualifying line, before any Space translation: a new fill keeps it on Escape (#17522).
    first: Option<([f32; 2], [f32; 2])>,
    /// Whether this pass's right press ended the drag, so the canvas menu stays closed for it.
    ended_by_right_press: bool,
}

impl GradientDraw {
    fn clear(&mut self) {
        *self = GradientDraw::default();
    }

    /// Whether this pass's right press ended the drag: the canvas menu does not open for it.
    pub(crate) fn ended_by_right_press(&self) -> bool {
        self.ended_by_right_press
    }
}

/// The Gradient tool for one pass.
pub(crate) fn tool<'a>(scope: &'a ToolScope<'a>, state: &'a mut GradientDraw, _host: CanvasHost) -> FamilyTool<'a> {
    Box::new(GradientTool { scope, state })
}

/// Ends the drag when the host reports its end. The tool clears it at release and cancel itself; this covers a gesture
/// the host ended without a call, so none is left behind.
///
/// A right press during the drag reaches the app as the host's context request while the left press goes on. With no
/// modifier held it ends the drag there (#18703): the gradient is made at once, as a release would make it, and the
/// rest of the left press changes nothing. A drag that has not started (see [`MIN_DRAG`]) or is back on its press
/// point makes nothing, as such a release.
pub(crate) fn drain(app: &mut PhotocraftApp, state: &mut GradientDraw, response: &ToolHostResponse) {
    state.ended_by_right_press = false;
    if let Some(request) = response.context
        && request.source == ContextSource::Pointer
        && request.momentary.is_none()
        && request.mods.is_none()
        && let Some(from) = state.from
    {
        let (to, redraw, far) = (state.to, state.redraw, state.far);
        state.clear();
        state.ended_by_right_press = true;
        if far {
            commit(app, from, to, redraw);
        }
    }
    if matches!(response.gesture, Some(GesturePhase::Commit | GesturePhase::Cancel)) {
        let ended = state.ended_by_right_press;
        state.clear();
        state.ended_by_right_press = ended;
    }
}

struct GradientTool<'a> {
    scope: &'a ToolScope<'a>,
    state: &'a mut GradientDraw,
}

/// The document point under screen position `pos`.
fn doc_at(cx: &ToolContext<'_>, pos: Pos2) -> Option<[f32; 2]> {
    let p = cx.space()?.view.to_doc(pos);
    Some([p.x as f32, p.y as f32])
}

/// `to` moved onto the nearest 45° ray from `from` while ⇧ is held (the classic drag's snap).
fn snapped(from: [f32; 2], to: [f32; 2], shift: bool) -> [f32; 2] {
    if !shift {
        return to;
    }
    let c = crate::stroke_constraint::snap45([f64::from(from[0]), f64::from(from[1])], [f64::from(to[0]), f64::from(to[1])]);
    [c[0] as f32, c[1] as f32]
}

/// Runs the drag `from`→`to` as the active mode does: the live Gradient Fill layer, or the classic paint.
fn commit(app: &mut PhotocraftApp, from: [f32; 2], to: [f32; 2], redraw: Option<LayerId>) {
    let target = crate::canvas::paint_target(app);
    if live_mode(app) {
        if target.as_str() == Some("pixels")
            && let Some(message) = app.session.active().and_then(|state| cmds::create_mode_refusal(state.doc.mode))
        {
            let _ = crate::dialogs::alerts::alert(app, tl!(message));
            return;
        }
        let result = match redraw {
            Some(id) => app.run(cmds::SET, json!({"layer": id.0, "from": from, "to": to})),
            None => {
                let p = create_params(app, from, to);
                app.run(cmds::CREATE, p)
            }
        };
        report(app, result);
        return;
    }
    let o = app.ui.tool_options.clone();
    // A stored Behind paints Normal on a mask, a channel or Quick Mask, where the bar greys it.
    let mode = if o.gradient_behind && target == json!("pixels") { "behind" } else { o.gradient_blend_mode.label() };
    let params = json!({
        "from": from, "to": to, "style": o.gradient_style, "reverse": o.gradient_reverse, "dither": o.gradient_dither,
        "opacity": o.fill_opacity, "mode": mode, "target": target, "classic": o.gradient_classic,
    });
    let status = (app.ui.status.clone(), app.ui.status_error);
    let result = app.run("paint.gradient", params);
    // In Gradient mode a hidden or Lock All layer's mask is refused with the reference's alert (#18637); Classic keeps
    // its press-time alerts and the status bar.
    if !o.gradient_classic
        && let Err(error) = &result
    {
        use photocraft_engine::hidden_target::{GRADIENT_MASK_HIDDEN, GRADIENT_MASK_LOCKED};
        let text = error.to_string();
        if let Some(message) = [GRADIENT_MASK_HIDDEN, GRADIENT_MASK_LOCKED].into_iter().find(|m| text.contains(m)) {
            // The alert says it; `run` put it on the status bar too.
            (app.ui.status, app.ui.status_error) = status;
            let _ = crate::dialogs::alerts::alert(app, tl!(message).to_string());
            return;
        }
    }
    report(app, result);
}

/// Says in the status line why a drag changed nothing (a locked layer, no pixels to paint).
fn report<T, E: std::fmt::Display>(app: &mut PhotocraftApp, result: Result<T, E>) {
    if let Err(error) = result {
        app.ui.status = error.to_string();
        app.ui.status_error = true;
    }
}

impl CanvasTool for GradientTool<'_> {
    fn press(&mut self, pointer: &ToolPointer, cx: &mut ToolContext<'_>) -> ToolAction {
        let Some(at) = doc_at(cx, pointer.pos) else { return ToolAction::Ignored };
        let (live, redraw) = self.scope.with_app(|app| {
            let live = live_mode(app);
            (live, if live { active_gradient(app).map(|(layer, ..)| layer.id) } else { None })
        });
        self.state.live = live;
        self.state.redraw = redraw;
        self.state.from = Some(at);
        self.state.to = at;
        self.state.last_pointer = at;
        self.state.started = false;
        self.state.shift = pointer.mods.shift;
        ToolAction::Claimed
    }

    fn drag(&mut self, pointer: &ToolPointer, cx: &mut ToolContext<'_>) {
        let (Some(mut from), Some(at)) = (self.state.from, doc_at(cx, pointer.pos)) else { return };
        let previous = std::mem::replace(&mut self.state.last_pointer, at);
        let translate_live = self.state.live && self.state.started && cx.held(Key::Space);
        if !self.state.started {
            let Some(space) = cx.space() else { return };
            let press = space.view.to_screen(Point::new(f64::from(from[0]), f64::from(from[1])));
            // Screen points to pixels: the view's 100 % is one document pixel per screen pixel.
            let ppp = self.scope.with_app(|app| app.ctx().pixels_per_point());
            let ppp = if ppp.is_finite() && ppp > 0.0 { ppp } else { 1.0 };
            if press.distance(pointer.pos) * ppp < MIN_DRAG {
                return;
            }
            self.state.started = true;
        }
        if translate_live {
            let delta = [at[0] - previous[0], at[1] - previous[1]];
            let translate = |p: [f32; 2]| [p[0] + delta[0], p[1] + delta[1]];
            from = translate(from);
            self.state.from = Some(from);
            self.state.to = translate(self.state.to);
        } else {
            self.state.shift = pointer.mods.shift;
            self.state.to = snapped(from, at, pointer.mods.shift);
        }
        self.state.far = from != self.state.to;
        self.state.first.get_or_insert((from, self.state.to));
    }

    fn release(&mut self, pointer: &ToolPointer, cx: &mut ToolContext<'_>) {
        self.drag(pointer, cx);
        let (from, to, redraw, started) = (self.state.from, self.state.to, self.state.redraw, self.state.started);
        self.state.clear();
        let Some(from) = from.filter(|_| started) else { return };
        // A drag that came back to its press point has no direction: it draws nothing, as on main.
        if from == to {
            return;
        }
        self.scope.with_app(|app| commit(app, from, to, redraw));
    }

    /// Escape in Gradient mode, once the drag has started, keeps the gradient as the reference application does
    /// (#17522): a new fill ends where the drag started, a redrawn one where the pointer is now. The gesture is over, so
    /// later moves and the release change nothing. Classic mode, a drag that has not started and any other cancel make
    /// nothing.
    fn cancel(&mut self, reason: CancelReason, _cx: &mut ToolContext<'_>) {
        let state = std::mem::take(&mut *self.state);
        let (CancelReason::Escape, Some(from), Some(first)) = (reason, state.from, state.first) else { return };
        let (from, to) = if state.redraw.is_some() { (from, state.to) } else { first };
        if from != to {
            self.scope.with_app(|app| {
                if live_mode(app) {
                    commit(app, from, to, state.redraw);
                }
            });
        }
    }

    fn paint(&self, draw: &Draw<'_>, cx: &ToolContext<'_>) {
        let (Some(from), Some(space)) = (self.state.from, cx.space()) else { return };
        let screen = |p: [f32; 2]| space.view.to_screen(Point::new(f64::from(p[0]), f64::from(p[1])));
        let (a, b) = (screen(from), screen(self.state.to));
        if a == b {
            return;
        }
        draw.stroke(&PaintShape::Path(vec![a, b]), DataWidth::points(3.0), DataColor::new(Color32::from_black_alpha(140)));
        draw.stroke(&PaintShape::Path(vec![a, b]), DataWidth::points(1.0), DataColor::new(Color32::WHITE));
        for end in [a, b] {
            draw.data_fill(&PaintShape::Circle(end, 3.0), DataColor::new(Color32::WHITE));
        }
    }

    fn cursor(&self, _cx: &ToolContext<'_>) -> Cursor {
        Cursor::System(CursorIcon::Crosshair)
    }

    /// ⌘ is the Move tool's stand-in and ⌥ the Eyedropper's: with either held the press belongs to the stand-in.
    fn takes(&self, button: PointerButton, mods: Mods) -> bool {
        button == PointerButton::Primary && !mods.cmd && !crate::canvas::alt_samples(crate::state::Tool::Gradient, mods)
    }

    fn access(&self, _cx: &ToolContext<'_>) -> Option<ToolAccess> {
        let from = self.state.from?;
        let access = ToolAccess::new(tl!("Gradient").to_string()).value(format!("{:.0} px", dist(from, self.state.to)));
        Some(if self.state.shift { access.description(tl!("Snapped to 45°").to_string()) } else { access })
    }

    fn command_form(&self) -> ToolPath {
        ToolPath::Command("the New Gradient Fill Layer command")
    }
}

#[cfg(test)]
#[path = "../gradient_mask_target_alerts_tests.rs"]
mod gradient_mask_target_alerts_tests;

#[cfg(test)]
#[path = "drag_threshold_tests.rs"]
mod drag_threshold_tests;

#[cfg(test)]
#[path = "escape_drag_tests.rs"]
mod escape_drag_tests;

#[cfg(test)]
#[path = "space_move_tests.rs"]
mod space_move_tests;
