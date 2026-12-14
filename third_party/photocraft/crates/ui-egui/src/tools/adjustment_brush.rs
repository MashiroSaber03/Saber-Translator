//! The Adjustment Brush Tool (#12519): its options bar and its stroke. Painting runs
//! `paint.adjustmentBrush`, which makes an adjustment layer of the dropdown's kind whose mask is
//! the stroke, or paints into the mask of the active adjustment layer of that kind. The stroke
//! shows as the painting tools' trail while it is drawn and is applied on release.

use craft::behavior::IconId;
use craft::behavior::kurbo::{Point, Rect};
use craft::imaging::ui::select::SelectWords;
use craft::ui::buttons::ToggleButton;
use craft::ui::canvas::ToolContext;
use craft::ui::canvas_controls::{Marquee, TaskBar};
use craft::ui::choice::{Checkbox, Segmented};
use craft::ui::contract::{Bind, Entry, Props as _, Show as _, bind_tracked};
use craft::ui::display::Divider;
use craft::ui::pickers::Select;
use photocraft_engine::adjustment_brush_cmds::{self as ab, ENTRIES, INDEXED_ALERT};
use photocraft_engine::paint::MAX_BRUSH_SIZE;
use serde_json::json;

use super::option_cells;
use crate::PhotocraftApp;
use crate::state::{TaskBarContext, Tool};

/// The kind a stroke paints: the dropdown's entry, or the first offered one when the document's
/// colour mode or bit depth greys it.
pub fn kind(app: &PhotocraftApp) -> &'static str {
    let stored = ab::entry_of(&app.ui.tool_options.adjustment_brush_kind).map_or(ab::DEFAULT_KIND, |e| e.kind);
    match app.session.active() {
        Some(st) => ab::offered_kind(stored, st.doc.mode, st.doc.depth),
        None => stored,
    }
}

/// Selecting an adjustment layer sets the dropdown to its kind, once per selection, so a later
/// pick in the dropdown sticks.
pub fn follow_active_layer(app: &mut PhotocraftApp) {
    let active = app.session.active().and_then(|st| st.active_layer).map(|l| l.0);
    if app.ui.tool_options.adjustment_brush_followed == active {
        return;
    }
    app.ui.tool_options.adjustment_brush_followed = active;
    if let Some(k) = ab::active_kind(&app.session) {
        app.ui.tool_options.adjustment_brush_kind = k.into();
    }
}

/// Subtract (black over white) or Add (white over black): the mode and the colours the stroke
/// paints the mask with.
pub fn set_subtract(app: &mut PhotocraftApp, subtract: bool) {
    app.ui.tool_options.adjustment_brush_subtract = subtract;
    let (fg, bg) = if subtract { ("#000000", "#ffffff") } else { ("#ffffff", "#000000") };
    if let Err(e) = app.run("tools.setColors", json!({"foreground": fg, "background": bg})) {
        app.ui.status = e;
        app.ui.status_error = true;
    }
}

/// The reference application's alert for a press in an Indexed Color document, in the UI language.
fn indexed_alert() -> &'static str {
    tl!(
        "Could not complete your request because the tool does not work with Indexed Color images. Please convert the image to RGB or another supported mode before using."
    )
}

/// A press in an Indexed Color document: the reference application's alert, and no stroke.
pub fn press_refused(app: &mut PhotocraftApp) -> bool {
    let indexed = app.session.active().is_some_and(|st| st.doc.mode == photocraft_doc::ColorMode::Indexed);
    if indexed {
        let _ = crate::dialogs::alerts::alert(app, indexed_alert());
    }
    indexed
}

/// Whether a press of `tool` is a "Choose an object" click or drag (#17619, #17620): the Adjustment
/// Brush with its button on.
pub fn choosing(app: &PhotocraftApp, tool: Tool) -> bool {
    tool == Tool::AdjustmentBrush && app.ui.tool_options.adjustment_brush_choose_object
}

/// The rectangle a "Choose an object" drag spans, from its first point to its last, in document
/// pixels; `None` for a click (under 2 px either way, as Object Selection tells a click from a
/// rectangle).
pub fn choose_rect(points: &[[f64; 3]]) -> Option<Rect> {
    let (a, b) = (points.first()?, points.last()?);
    let r = Rect::from_points(Point::new(a[0], a[1]), Point::new(b[0], b[1]));
    (r.width() >= 2.0 && r.height() >= 2.0).then_some(r)
}

/// The W and H of a "Choose an object" drag beside the pointer (#17620), in the selection marquee's
/// words and units; Show Transformation Values hides it, as it hides the marquee's.
pub fn choose_readout(app: &PhotocraftApp, tool: Tool, points: &[[f64; 3]], cx: &mut ToolContext<'_>) {
    let Some(r) = choose_rect(points).filter(|_| choosing(app, tool)) else { return };
    let (words, units) = (cx.words::<SelectWords>(), cx.units());
    cx.readout(vec![(words.width.clone(), units.pixels(r.width())), (words.height.clone(), units.pixels(r.height()))]);
}

/// The dashed rectangle of a "Choose an object" drag (#17620), over the canvas `canvas`.
pub fn show_choose_rect(app: &PhotocraftApp, ui: &mut egui::Ui, canvas: egui::Rect) {
    let Some(stroke) = crate::canvas::paint_tool::stroking(app).filter(|s| choosing(app, s.tool)) else { return };
    if let Some(r) = choose_rect(&stroke.points) {
        Marquee::rect(tl!("Choose an object rectangle"), r).show_at(ui, canvas);
    }
}

/// The reference application's alert for a "Choose an object" rectangle with no object in it, in
/// the UI language: the words of Object Selection's own alert.
fn no_object_alert() -> &'static str {
    tl!("Couldn't find an object to select. There might not be enough edge contrast, or the object might be too small.")
}

/// The "Don't show again" of the alert for a "Choose an object" rectangle that finds nothing.
pub const NO_OBJECT_PREF: &str = "adjustmentBrush.notFound";

/// Applies a finished drag. Returns false for another tool.
pub fn finish_stroke(app: &mut PhotocraftApp, tool: Tool, points: &[[f64; 3]], line: bool) -> bool {
    if tool != Tool::AdjustmentBrush {
        return false;
    }
    follow_active_layer(app);
    let choose = app.ui.tool_options.adjustment_brush_choose_object;
    let mut p = json!({
        "kind": kind(app),
        "subtract": app.ui.tool_options.adjustment_brush_subtract,
        "zoom": app.point_zoom(),
    });
    let rect = choose.then(|| choose_rect(points)).flatten();
    if let Some(r) = rect {
        // "Choose an object" drag (#17620): the object inside the rectangle, by the engine's `rect`
        // param, so this is headless too.
        p["rect"] = json!([r.x0, r.y0, r.width(), r.height()]);
    } else if choose {
        // "Choose an object" click (#17619): the release point, where the hover tint was last. The
        // engine's `point` param does the work, so this is headless too.
        if let Some(last) = points.last() {
            p["point"] = json!([last[0], last[1]]);
        }
    } else {
        p["points"] = json!(points);
        crate::canvas::unsmoothed_line(&mut p, line);
    }
    match app.run("paint.adjustmentBrush", p) {
        // An object was applied: the button is a one-shot and the mask is targeted.
        Ok(r) if choose && r.get("object") == Some(&json!(true)) => {
            app.ui.tool_options.adjustment_brush_choose_object = false;
            app.ui.mask_target = true;
            app.ui.vector_mask_target = false;
            app.ui.tool_options.adjustment_brush_followed = app.session.active().and_then(|st| st.active_layer).map(|l| l.0);
        }
        // A click that found no object: the reference application adds one history state, targets
        // nothing and keeps the button on. A rectangle also shows its alert (#17620).
        Ok(_) if choose => {
            if rect.is_some() {
                let _ = crate::dialogs::alerts::alert_once(app, no_object_alert(), NO_OBJECT_PREF);
            }
        }
        Ok(_) => {
            // The layer painted is active with its mask targeted, as after a New Adjustment Layer.
            app.ui.mask_target = true;
            app.ui.vector_mask_target = false;
            app.ui.tool_options.adjustment_brush_followed = app.session.active().and_then(|st| st.active_layer).map(|l| l.0);
        }
        Err(e) if e.contains(INDEXED_ALERT) => {
            let _ = crate::dialogs::alerts::alert(app, indexed_alert());
        }
        Err(e) => {
            app.ui.status = e;
            app.ui.status_error = true;
        }
    }
    true
}

/// The Adjustment dropdown's rows: the entries in their groups, those the document can't take greyed.
fn kind_entries(mode: photocraft_doc::ColorMode, depth: photocraft_doc::SampleType) -> Vec<Entry<&'static str>> {
    let mut rows = Vec::new();
    for e in ENTRIES.iter() {
        rows.push(Entry::new(e.kind, tl!(e.label).to_owned()).enabled(ab::enabled_in(e.kind, mode, depth)));
        if e.separator_after {
            rows.push(Entry::separator());
        }
    }
    rows
}

/// The Adjustment dropdown named `name`, over the tool's kind: the options bar's and the task bar's.
/// Choosing an entry is no history state; a greyed entry can't be picked.
fn kind_select(ui: &mut egui::Ui, app: &mut PhotocraftApp, name: &str) {
    let (mode, depth) = app.session.active().map_or((photocraft_doc::ColorMode::Rgb, photocraft_doc::SampleType::U8), |st| (st.doc.mode, st.doc.depth));
    let entries = kind_entries(mode, depth);
    let picked = Select::new(name.to_owned(), Bind::given(kind(app)), &entries).show(ui).events.committed().copied();
    if let Some(k) = picked.filter(|k| ab::enabled_in(k, mode, depth)) {
        app.ui.tool_options.adjustment_brush_kind = k.into();
    }
}

/// Whether the Adjustment Brush's contextual task bar can show now (#17621): the tool with a document
/// open, Window › Contextual Task Bar ticked, the chrome shown, no dialog, and no Free Transform box,
/// shape layer bar or Frame bar in its place.
pub fn task_bar_eligible(app: &PhotocraftApp) -> bool {
    app.ui.tool == Tool::AdjustmentBrush
        && app.ui.panels.context_task_bar
        && app.session.active().is_some()
        && !app.dialog_open()
        && !crate::view_cmds::chrome_hiding(app)
        && !crate::transform_task_bar::eligible(app)
        && !crate::shape_task_bar::eligible(app)
        && crate::frame_tool::task_bar::wanted(app).is_none()
}

/// The Adjustment Brush's contextual task bar (#17621), centred under the canvas like the image bar.
/// Left to right as in the reference application: the grip, the Adjustment dropdown, "Apply to
/// object" and the brush size, then the ⋯ menu. All three are the options bar's own state, so a
/// change in one bar shows in the other. Returns whether it showed.
pub fn task_bar(app: &mut PhotocraftApp, ui: &mut egui::Ui, area: egui::Rect) -> bool {
    if !task_bar_eligible(app) {
        return false;
    }
    let Some(st) = app.session.active() else { return false };
    let doc = st.doc.id.0;
    let b = st.doc.bounds();
    let (x0, y0, x1, y1) = (f64::from(b.x0), f64::from(b.y0), f64::from(b.x1), f64::from(b.y1));
    let corners = [Point::new(x0, y0), Point::new(x1, y0), Point::new(x1, y1), Point::new(x0, y1)];
    // Another document is a new context: an unpinned bar goes back to automatic placement.
    app.ui.enter_task_bar_context(TaskBarContext::AdjustmentBrush { doc });
    let mut place = app.ui.panels.task_bar;
    let shown = TaskBar::new(tl!("Contextual Task Bar"), &corners, Bind::bound(&mut place)).show(ui, area, |ui, cx| {
        task_bar_contents(app, ui);
        cx.more_menu(ui);
    });
    app.ui.panels.task_bar = place;
    if shown.output.hide {
        app.ui.panels.context_task_bar = false;
        return true;
    }
    let r = shown.output.rect;
    app.ui.task_bar_shown = Some([r.min.x, r.min.y, r.max.x, r.max.y]);
    true
}

fn task_bar_contents(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    follow_active_layer(app);
    kind_select(ui, app, tl!("Adjustment"));
    // The options bar's "Choose an object" under its own visible label: one state, both pressed or both released.
    ToggleButton::new(tl!("Apply to object").to_owned(), bind_tracked!(app.ui.tool_options => adjustment_brush_choose_object))
        .icon(IconId::new("square-dashed-mouse-pointer"))
        .tooltip(tl!("Choose an object and have the adjustment applied to it").to_owned())
        .show(ui);
    Divider::vertical().show(ui);
    let before = app.session.tools.brush.clone();
    let mut brush = before.clone();
    let out = option_cells::number(tl!("Size:"), Bind::bound(&mut brush.size), 1.0..=f64::from(MAX_BRUSH_SIZE)).whole().unit("px").show(ui);
    let key = out.events.iter().find_map(|e| crate::history_keys::coalesce("brush", e));
    // The field writes only an edit, and an unchanged brush sends nothing.
    crate::brush_panel::commit_keyed(app, &before, &brush, key);
    if let Some(alert) = &out.out_of_range {
        option_cells::range_alert(app, ui, alert);
    }
}

/// The options bar, left to right as in the reference application: (the tool preset picker) ·
/// Adjustment · Subtract / Add · Brush Preset · Pressure for Size · Choose an object · Overlay ·
/// Opacity · Pressure for Opacity · Flow · Airbrush. Returns false for another tool.
pub fn options_bar(ui: &mut egui::Ui, app: &mut PhotocraftApp, tool: Tool) -> bool {
    if tool != Tool::AdjustmentBrush {
        return false;
    }
    follow_active_layer(app);
    kind_select(ui, app, tl!("Adjustment:"));
    let modes = [
        Entry::new(true, tl!("Subtract from mask areas to remove adjustment from areas of the image").to_owned()).icon(IconId::new("minus")),
        Entry::new(false, tl!("Add to mask areas to apply adjustment to more of the image").to_owned()).icon(IconId::new("plus")),
    ];
    let subtract = app.ui.tool_options.adjustment_brush_subtract;
    if let Some(next) = Segmented::new(tl!("Mask mode").to_owned(), Bind::given(subtract), &modes).show(ui).value().copied()
        && next != subtract
    {
        set_subtract(app, next);
    }
    Divider::vertical().show(ui);
    crate::brush_picker::show_field(ui, app, true);
    crate::brush_picker::settings_toggle(ui, app);

    let before = app.session.tools.brush.clone();
    let mut brush = before.clone();
    let mut key = None;
    let pressure =
        ToggleButton::new(tl!("Always use pressure for size").to_owned(), Bind::given(brush.pressure_size)).icon(IconId::new("target")).icon_only().show(ui);
    if let Some(on) = pressure.value().copied() {
        brush.pressure_size = on;
        key = pressure.events.iter().find_map(|e| crate::history_keys::coalesce("brush", e));
    }
    Divider::vertical().show(ui);
    // The "Choose an object" toggle (#17619): on, the cursor becomes Object Selection's, hovering
    // tints the object the finder shows on the composite, and the click applies the adjustment to
    // it. It is a one-shot: applying an object turns it off again.
    let choose = tl!("Choose an object and have the adjustment applied to it");
    ToggleButton::new(choose.to_owned(), bind_tracked!(app.ui.tool_options => adjustment_brush_choose_object))
        .icon(IconId::new("square-dashed-mouse-pointer"))
        .icon_only()
        .tooltip(choose.to_owned())
        .show(ui);
    // On, the canvas tints what the active adjustment layer's mask reveals (`raster_source::MaskTint`, #12520).
    Checkbox::new(bind_tracked!(app.ui.tool_options => adjustment_brush_overlay))
        .label(tl!("Overlay").to_owned())
        .tooltip(tl!("Show or hide the painted mask areas").to_owned())
        .show(ui);
    Divider::vertical().show(ui);

    let mut alerts = Vec::new();
    let mut opacity = (brush.opacity * 100.0).round();
    let out = option_cells::number(tl!("Opacity:"), Bind::bound(&mut opacity), 1.0..=100.0).whole().unit("%").show(ui);
    key = out.events.iter().find_map(|e| crate::history_keys::coalesce("brush", e)).or(key);
    brush.opacity = opacity / 100.0;
    alerts.extend(out.out_of_range);
    let pressure = ToggleButton::new(tl!("Always use pressure for opacity").to_owned(), Bind::given(brush.pressure_opacity))
        .icon(IconId::new("target"))
        .icon_only()
        .show(ui);
    if let Some(on) = pressure.value().copied() {
        brush.pressure_opacity = on;
        key = pressure.events.iter().find_map(|e| crate::history_keys::coalesce("brush", e)).or(key);
    }
    let mut flow = brush.flow * 100.0;
    let out = option_cells::number(tl!("Flow:"), Bind::bound(&mut flow), 1.0..=100.0).unit("%").show(ui);
    key = out.events.iter().find_map(|e| crate::history_keys::coalesce("brush", e)).or(key);
    brush.flow = flow / 100.0;
    alerts.extend(out.out_of_range);
    let airbrush = ToggleButton::new(tl!("Enable airbrush-style build-up effects").to_owned(), Bind::given(brush.build_up))
        .icon(IconId::new("sparkles"))
        .icon_only()
        .show(ui);
    if let Some(on) = airbrush.value().copied() {
        brush.build_up = on;
        key = airbrush.events.iter().find_map(|e| crate::history_keys::coalesce("brush", e)).or(key);
    }
    // A field shown without an edit keeps the brush's exact value (no rounding by showing the bar).
    if out_unchanged(&before, &brush) {
        return true;
    }
    crate::brush_panel::commit_keyed(app, &before, &brush, key);
    for alert in &alerts {
        option_cells::range_alert(app, ui, alert);
    }
    true
}

/// Whether showing the bar left the brush as it was, up to the rounding of the percent fields.
fn out_unchanged(before: &photocraft_engine::BrushSettings, after: &photocraft_engine::BrushSettings) -> bool {
    let near = |a: f32, b: f32| (a - b).abs() < 0.005;
    near(before.opacity, after.opacity)
        && near(before.flow, after.flow)
        && before.pressure_size == after.pressure_size
        && before.pressure_opacity == after.pressure_opacity
        && before.build_up == after.build_up
}

#[cfg(test)]
#[path = "../adjustment_brush_task_bar_tests.rs"]
mod adjustment_brush_task_bar_tests;

#[cfg(test)]
#[path = "../adjustment_brush_choose_object_tests.rs"]
mod adjustment_brush_choose_object_tests;

#[cfg(test)]
#[path = "../adjustment_brush_choose_rect_tests.rs"]
mod adjustment_brush_choose_rect_tests;

#[cfg(test)]
#[path = "../adjustment_brush_tool_tests.rs"]
mod adjustment_brush_tool_tests;
