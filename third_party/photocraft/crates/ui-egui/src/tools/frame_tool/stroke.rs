//! The frame's stroke cells: the check box, colour well, width and alignment shared by the options bar and the
//! Properties section, the frame task bar's swatch, width and alignment, and the stroke's JSON for the engine.

use crate::PhotocraftApp;
use craft::behavior::EditEvents;
use craft::color_ui::ui::{ColorPopover, PaintChip, PickedColor};
use craft::theme::Srgba;
use craft::ui::choice::Checkbox;
use craft::ui::contract::{Bind, Entry, Props as _, Show as _, ShowContainer as _};
use craft::ui::form::Field;
use craft::ui::pickers::Select;
use craft::ui::runtime::env::UnitKind;
use craft::ui::text::NumberField;
use egui::Ui;
use photocraft_doc::{Color, Fill, ShapeStroke, StrokeAlign};
use photocraft_engine::presets::PresetsExt as _;
use serde_json::{Value, json};

/// A pass in which a stroke cell changed the value.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Change {
    /// The history coalesce key of the edit's gesture; `None` for a one-step `Set`, which is its own engine step.
    pub coalesce: Option<String>,
}

/// The value an edit pass lands on and its change, from the pass's last event; `None` when nothing landed (a
/// `Begin`, or no edit). A `Cancel` lands on the value from before the gesture under the gesture's key.
pub(super) fn land<T: Clone>(key: &str, events: &EditEvents<T>) -> Option<(T, Change)> {
    let last = events.last()?;
    let value = last.landed()?.clone();

    Some((value, Change { coalesce: crate::history_keys::coalesce(key, last) }))
}

/// The engine's `stroke` parameter: `Null` removes the stroke. Opacity is in percent. The colour is left out for a
/// non-solid paint, so the engine keeps the paint.
pub(super) fn param(stroke: &Option<ShapeStroke>) -> Value {
    stroke.as_ref().map_or(Value::Null, json)
}

/// A stroke as the engine's `stroke` object.
pub(super) fn json(s: &ShapeStroke) -> Value {
    let align = match s.align {
        StrokeAlign::Inside => "inside",
        StrokeAlign::Outside => "outside",
        _ => "center",
    };
    let mut v = json!({"width": s.width, "opacity": s.opacity * 100., "align": align});
    if let Fill::Solid(c) = &s.paint {
        let [r, g, b] = c.to_rgb();
        v["color"] = json!([r, g, b, c.alpha]);
    }
    v
}

/// The stroke check box and, with a stroke, its colour (with alpha), width and alignment. `key` prefixes the
/// coalesce key of each gesture. Returns the change made in this pass; a pass applies only its own input.
pub(super) fn cells(ui: &mut Ui, value: &mut Option<ShapeStroke>, key: &str) -> Option<Change> {
    let mut change = None;
    let on = Checkbox::new(Bind::given(value.is_some())).label(tl!("Stroke")).show(ui).events;
    if let Some((on, c)) = land(key, &on) {
        *value = on.then(ShapeStroke::default);
        change = Some(c);
    }
    let Some(s) = value else { return change };

    let color = match s.paint {
        Fill::Solid(c) => c,
        _ => Color::BLACK,
    };
    let [r, g, b] = color.to_rgb();
    let well =
        ColorPopover::new(tl!("Stroke Color"), Bind::given(PickedColor::rgb(Srgba::new(r, g, b, color.alpha)))).picker(|p| p.alpha(true)).show(ui).events;
    if let Some((picked, c)) = land(key, &well) {
        let p = picked.color;
        s.paint = Fill::Solid(Color::rgba(p.r, p.g, p.b, p.a));
        change = Some(c);
    }

    let width = Field::new(tl!("Stroke:"))
        .show(ui, |ui, _| {
            NumberField::new(tl!("Stroke:"), Bind::given(Some(f64::from(s.width)))).range(0.0..=1000.0).unit_kind(UnitKind::Pixels).show(ui).edit.events
        })
        .inner
        .unwrap_or_default();
    if let Some((Some(w), c)) = land(key, &width) {
        s.width = w as f32;
        change = Some(c);
    }

    let aligns =
        [Entry::new(StrokeAlign::Inside, tl!("Inside")), Entry::new(StrokeAlign::Center, tl!("Center")), Entry::new(StrokeAlign::Outside, tl!("Outside"))];
    let picked = Select::new(tl!("Align"), Bind::given(s.align), &aligns).show(ui).events;
    if let Some((align, c)) = land(key, &picked) {
        s.align = align;
        change = Some(c);
    }
    change
}

/// The frame stroke a task-bar pass landed on, and its change.
pub(super) struct BarEdit {
    /// The frame's new stroke; `None` removes it.
    pub stroke: Option<ShapeStroke>,
    pub change: Change,
}

/// The frame task bar's stroke cells (#19676), the options bar's own: the stroke swatch (No Color for no stroke)
/// with the recent colours and the swatches, the width (0 to 288 px, decimals kept, a typed value outside clamped
/// with an alert) and the alignment, for the selected frame's `stroke`. Without a stroke the width and alignment
/// show the options bar's defaults, greyed; `locked` greys the width, as in the reference. `key` prefixes each
/// gesture's history key. Returns the stroke the pass landed on.
pub(super) fn bar_cells(app: &mut PhotocraftApp, ui: &mut Ui, stroke: Option<&ShapeStroke>, locked: bool, key: &str) -> Option<BarEdit> {
    let style = stroke.cloned().unwrap_or_else(super::default_stroke_style);
    let mut edit = None;
    let bg = app.session.tools.background;
    let recent: Vec<Srgba> =
        crate::paint_picker::recent_colors(&app.session).into_iter().map(|c| crate::shape_paint_ui::srgba([c[0], c[1], c[2], 1.0])).collect();
    let shown = crate::shape_paint_ui::paint_of(stroke.map(|s| &s.paint));
    let picked = PaintChip::new(tl!("Stroke Color"), Bind::given(shown), crate::shape_paint_ui::srgba(bg))
        .tooltip(tl!("Set Frame stroke type"))
        .recent(&recent)
        .swatches(&app.session.presets().swatches, Bind::bound(&mut app.ui.paint_folders))
        .show(ui)
        .edit
        .events;
    if let Some((paint, change)) = land(&format!("{key}:paint"), &picked)
        && let Some(next) = super::stroke_after_swatch(&style, &paint)
    {
        edit = Some(BarEdit { stroke: next, change });
    }

    let mut width = style.width;
    let out = crate::option_cells::number(tl!("Set Frame stroke width"), Bind::bound(&mut width), super::STROKE_WIDTH)
        .unit("px")
        .enabled(stroke.is_some() && !locked)
        .show(ui);
    if let Some(alert) = out.out_of_range {
        crate::option_cells::range_alert(app, ui, &alert);
    }
    if let (Some(s), Some((w, change))) = (landed(&edit, stroke), land(&format!("{key}:width"), &out.events)) {
        edit = Some(BarEdit { stroke: Some(ShapeStroke { width: w, ..s }), change });
    }

    let aligns =
        [Entry::new(StrokeAlign::Inside, tl!("Inside")), Entry::new(StrokeAlign::Center, tl!("Center")), Entry::new(StrokeAlign::Outside, tl!("Outside"))];
    let align = Select::new(tl!("Set align type for stroke"), Bind::given(style.align), &aligns).enabled(stroke.is_some()).show(ui).events;
    if let (Some(s), Some((a, change))) = (landed(&edit, stroke), land(&format!("{key}:align"), &align)) {
        edit = Some(BarEdit { stroke: Some(ShapeStroke { align: a, ..s }), change });
    }
    edit
}

/// The stroke an earlier cell of the same pass landed on, else the frame's: a later cell builds on it, so a width and
/// an alignment landing in one pass both keep, and a swatch's No Color (`None`) stays removed.
fn landed(edit: &Option<BarEdit>, stroke: Option<&ShapeStroke>) -> Option<ShapeStroke> {
    edit.as_ref().map_or_else(|| stroke.cloned(), |e| e.stroke.clone())
}
