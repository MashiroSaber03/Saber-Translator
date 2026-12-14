//! The Set Measurement Scale, Select Data Points and Place Scale Marker dialogs: parameter forms hosted on the dialog
//! host, answered through the `ParamFamily` row of `dialogs.rs`.

use craft::behavior::IconId;
use craft::ui::choice::Checkbox;
use craft::ui::contract::{Bind, CanvasGesture, Props as _, Sampler as _, Scroll, Show as _, ShowContainer as _};
use craft::ui::dialog::{DialogId, dialog_id};
use craft::ui::display::{Divider, Elide, Icon, Text};
use craft::ui::layout_components::{Row, Stack};
use craft::ui::patterns::form_dialogs::{DialogFields, FieldValue, HostedParamDialog, Param, ParamDialog, ParamKind, ParamResult};
use craft::ui::primitives::IconSpec;
use craft::ui::runtime::env::{Env, Label, UnitKind};
use photocraft_doc::{DocId, Document};
use photocraft_engine::analysis_cmds;
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::canvas::document_display::CanvasHost;
use crate::dialogs::params;
use crate::state::Tool;

/// The three analysis dialogs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// Image › Analysis › Set Measurement Scale.
    Scale,
    /// Image › Analysis › Select Data Points.
    DataPoints,
    /// Image › Analysis › Place Scale Marker.
    ScaleMarker,
}

impl Kind {
    /// The engine command the dialog answers for; it is also the dialog's key.
    fn command(self) -> &'static str {
        match self {
            Kind::Scale => "image.analysis.setMeasurementScale",
            Kind::DataPoints => "image.analysis.selectDataPoints",
            Kind::ScaleMarker => "image.analysis.placeScaleMarker",
        }
    }

    fn of(key: &str) -> Option<Kind> {
        [Kind::Scale, Kind::DataPoints, Kind::ScaleMarker].into_iter().find(|k| k.command() == key)
    }
}

/// The four group headings paired with the engine's keys, in display order.
fn point_groups() -> impl Iterator<Item = (&'static str, &'static [&'static str])> {
    [tl!("Common"), tl!("Selections"), tl!("Ruler Tool"), tl!("Count Tool")].into_iter().zip(analysis_cmds::DATA_POINT_GROUPS)
}

/// A "nice" bar length near a fifth of the image width (same rule as the engine default).
fn suggested_length(d: &Document) -> f64 {
    let target = f64::from(d.size.width) / 5.0 * d.measurement.scale.factor();
    let e = 10f64.powf(target.log10().floor());
    [5.0, 2.0, 1.0].into_iter().map(|m| m * e).find(|v| *v <= target).unwrap_or(e)
}

/// Opens the dialog of `kind` with the values the document and the session hold now. `Err` when the dialog needs a
/// document and none is open.
pub(crate) fn open(app: &mut PhotocraftApp, kind: Kind) -> Result<DialogId, String> {
    let no_document = || tl!("No document is open.").to_owned();
    let mut fields = DialogFields::new();
    let mut captured = Value::Null;
    match kind {
        Kind::Scale => {
            let id = scale_id();
            if app.framework.dialogs.get_by_id::<HostedParamDialog>(id).is_some() {
                return Ok(id);
            }
            let doc = app.session.active().ok_or_else(no_document)?.doc.clone();
            let previous = crate::tool_memory::selected(app);
            captured = json!({"document": doc.id.0, "previousTool": previous});
            let ctx = app.ctx().clone();
            crate::canvas::tools::cancel_document_gesture(app, &ctx, doc.id);
            app.ui.spring = None;
            app.stylus.tool_before_eraser = None;
            app.ui.tool = Tool::Ruler;
            let sc = &doc.measurement.scale;
            fields.set("preset", "custom");
            fields.set("pixelLength", sc.pixel_length);
            fields.set("logicalLength", sc.logical_length);
            fields.set("units", sc.units.clone());
        }
        Kind::DataPoints => {
            let points = &app.session.analysis.data_points;
            for &(key, _) in analysis_cmds::COLUMNS {
                fields.set(key, points.contains(key));
            }
        }
        Kind::ScaleMarker => {
            let doc = app.session.active().ok_or_else(no_document)?.doc.clone();
            fields.set("length", suggested_length(&doc));
            fields.set("fontSize", 12.0);
            fields.set("displayText", true);
            fields.set("textPosition", "bottom");
            fields.set("color", "black");
        }
    }
    let scale_canvas = app.session.active_index().filter(|_| kind == Kind::Scale).map(|index| CanvasHost::primary(app, index).canvas_id());
    Ok(params::open_param(app, kind.command(), fields, captured, move |f: &mut DialogFields| form(kind, f, scale_canvas)))
}

fn scale_id() -> DialogId {
    dialog_id(Kind::Scale.command())
}

/// The document bound to the scale form, for the host's document-close and canvas-routing checks.
pub(crate) fn document(captured: &Value) -> Option<DocId> {
    captured.get("document").and_then(Value::as_u64).map(DocId)
}

/// The top scale dialog can measure only the active document it opened on.
pub(super) fn measuring(app: &PhotocraftApp) -> bool {
    app.framework.dialogs.stack().top() == Some(scale_id())
        && app.ui.tool == Tool::Ruler
        && app.framework.captured.get(Kind::Scale.command()).and_then(document).is_some_and(|id| app.session.active().is_some_and(|st| st.doc.id == id))
}

pub(super) fn pixel_length(app: &PhotocraftApp) -> Option<f64> {
    app.framework.dialogs.get_by_id::<HostedParamDialog>(scale_id())?.fields().number("pixelLength")
}

pub(super) fn set_pixel_length(app: &mut PhotocraftApp, length: f64) {
    if let Some(form) = app.framework.dialogs.get_mut_by_id::<HostedParamDialog>(scale_id())
        && form.fields().number("pixelLength") != Some(length)
    {
        form.set_field("pixelLength", FieldValue::Number(length));
    }
}

/// OK and every cancellation path give the canvas and previous tool back together.
fn finish_scale(app: &mut PhotocraftApp, ctx: &egui::Context, captured: &Value) {
    if let Some(doc) = document(captured) {
        crate::canvas::tools::cancel_document_gesture(app, ctx, doc);
    }
    super::canvas::clear_scale_ruler(app);
    if let Some(previous) = captured.get("previousTool").and_then(|tool| serde_json::from_value(tool.clone()).ok()) {
        app.ui.tool = previous;
    }
}

pub(crate) fn cancel(app: &mut PhotocraftApp, ctx: &egui::Context, id: DialogId) {
    if id == scale_id() {
        let captured = params::captured(app, Kind::Scale.command());
        finish_scale(app, ctx, &captured);
    }
}

/// Whether `key` is the key of one of these dialogs.
pub(crate) fn owns(key: &str) -> bool {
    Kind::of(key).is_some()
}

/// The engine command and params OK runs with for `fields`.
pub(crate) fn command(kind: Kind, f: &DialogFields) -> Option<(&'static str, Value)> {
    let id = kind.command();
    Some(match kind {
        Kind::Scale => {
            (id, json!({"preset": "custom", "pixelLength": f.number("pixelLength"), "logicalLength": f.number("logicalLength"), "units": f.text("units")}))
        }
        Kind::DataPoints => {
            let chosen = |source: &str| -> Vec<&'static str> { analysis_cmds::available(source).into_iter().filter(|c| f.bool(c) == Some(true)).collect() };
            (id, json!({"selection": chosen("selection"), "ruler": chosen("ruler"), "count": chosen("count")}))
        }
        Kind::ScaleMarker => (
            id,
            json!({"length": f.number("length"), "fontSize": f.number("fontSize"), "displayText": f.bool("displayText"), "textPosition": f.text("textPosition"), "color": f.text("color")}),
        ),
    })
}

/// OK: runs the dialog's command; an engine refusal goes to the status line.
pub(crate) fn run(app: &mut PhotocraftApp, ctx: &egui::Context, result: ParamResult) {
    let Some(kind) = Kind::of(&result.key) else { return };
    let Some((id, values)) = command(kind, &result.fields) else { return };
    let outcome = if kind == Kind::Scale {
        let captured = params::captured(app, id);
        finish_scale(app, ctx, &captured);
        match document(&captured) {
            Some(doc) => app.with_document(doc, |app| app.run(id, values)),
            None => Err(tl!("No document is open.").to_owned()),
        }
    } else {
        app.run(id, values)
    };
    if let Err(error) = outcome
        && error != "cancelled"
    {
        app.ui.status = error;
        app.ui.status_error = true;
    }
}

/// The most characters of the scale readout that set its width: about the width of the dialog's fields.
const READOUT_CHARS: usize = 46;

pub(super) const MAX_PIXEL_LENGTH: f64 = 1e7;

/// The Measurement Scale readout: `<px> pixel(s) = <length, 4 decimals> <units>`, with `decimal` as the decimal mark,
/// as the reference shows it while the values are typed (#17414). The Default preset reads 1 pixel(s) = 1 pixels.
/// Blank units read `last_units`, the last units typed (#17413).
pub(crate) fn scale_readout(f: &DialogFields, decimal: char, last_units: &str) -> String {
    let (pixels, length, units) = if f.text("preset") == Some("default") {
        (1.0, 1.0, "pixels")
    } else {
        let units = f.text("units").filter(|units| !units.trim().is_empty()).unwrap_or(last_units);
        (f.number("pixelLength").unwrap_or(1.0), f.number("logicalLength").unwrap_or(1.0), units)
    };
    let mark = |n: String| if decimal == '.' { n } else { n.replace('.', &decimal.to_string()) };
    format!("{} pixel(s) = {} {units}", mark(pixels.to_string()), mark(format!("{length:.4}")))
}

fn scale_ruler_note(ui: &mut egui::Ui, canvas: Option<egui::Id>) {
    Row::new().show(ui, |ui, cx| {
        // The dialog runs every pass, even when the canvas replays its cached draw.
        if let Some(canvas) = canvas {
            cx.pass_canvas_gesture(canvas, CanvasGesture::PRIMARY);
        }
        Icon::new(IconSpec::svg(IconId::new("info"))).show(ui);
        let note = tl!("The Ruler tool has been activated while this dialog is open. You may use it to measure the pixel length for use in your scale.");
        let sample: String = note.chars().take(READOUT_CHARS).collect();
        Text::new(note).sample(Label::from(sample)).show(ui);
    });
}

fn options(pairs: &[(&str, &str)]) -> Vec<(String, Label)> {
    pairs.iter().map(|(key, name)| ((*key).to_owned(), Label::from((*name).to_owned()))).collect()
}

/// The dialog of `kind` over `fields`.
fn form(kind: Kind, fields: &mut DialogFields, scale_canvas: Option<egui::Id>) -> ParamDialog<'_> {
    let key = kind.command();
    let dialog = match kind {
        Kind::Scale => {
            let rows = vec![
                Param::new("preset", tl!("Presets:"), ParamKind::choice(options(&[("custom", tl!("Custom"))]), Some("custom".into()))).not_remembered(),
                // The dialog opens on its first text-entry field and selects its value.
                Param::new("pixelLength", tl!("Pixel Length:"), ParamKind::number(Some(0.001), Some(MAX_PIXEL_LENGTH), 1.0, 1.0, 4)).not_remembered(),
                Param::new("logicalLength", tl!("Logical Length:"), ParamKind::number(Some(0.0001), Some(1e7), 1.0, 1.0, 4)).not_remembered(),
                Param::new("units", tl!("Logical Units:"), ParamKind::text("pixels")).not_remembered(),
            ];
            // Blank units leave OK off, so the dialog stays open with the values typed so far (#17413).
            let has_units = fields.text("units").is_some_and(|units| !units.trim().is_empty());
            let ok = fields.text("preset") == Some("default") || has_units;
            ParamDialog::command(key, tl!("Measurement Scale"), rows).ok_enabled(ok).below(move |ui, f| {
                // While the units are blank the readout keeps the last units typed; kept out of the form's undo history.
                let id = ui.make_persistent_id("last_measurement_units");
                let last_units = ui.data_mut(|data| {
                    let last = data.get_temp_mut_or_insert_with(id, || "pixels".to_owned());
                    if let Some(units) = f.text("units").filter(|units| !units.trim().is_empty())
                        && last.as_str() != units
                    {
                        units.clone_into(last);
                    }
                    last.clone()
                });
                // One line: units too long for it are cut with "…", so the dialog keeps its width (#17414). The decimal
                // mark is the one the fields above write: the system's (any mark, not only `.` or `,`) or the host's.
                let text = scale_readout(f, Env::of(ui).format().separators().0, &last_units);
                // The readout asks for the width of its text up to READOUT_CHARS characters, so a short one shows whole
                // and long units are cut with "…" instead of widening the dialog.
                let sample: String = text.chars().take(READOUT_CHARS).collect();
                Text::new(Label::from(text)).elide(Elide::End).sample(Label::from(sample)).show(ui);
                scale_ruler_note(ui, scale_canvas);
            })
        }
        Kind::DataPoints => {
            let row = Param::custom("points", tl!("Data Points"), |ui, fields, _| {
                Stack::new()
                    .fill_width()
                    .show(ui, |ui, _| {
                        Text::new(Label::from(tl!("Data Points:"))).show(ui);
                        let height = 13.0 * ui.spacing().interact_size.y;
                        Stack::new().fill_width().room_height(height).show(ui, |ui, _| {
                            Stack::new().fill_width().scroll(Scroll::vertical()).label(tl!("Data Points")).show(ui, |ui, _| {
                                for (index, (title, keys)) in point_groups().enumerate() {
                                    if index != 0 {
                                        Divider::horizontal().show(ui);
                                    }
                                    Text::new(Label::from(title)).show(ui);
                                    for &key in keys {
                                        let name = analysis_cmds::COLUMNS.iter().find(|c| c.0 == key).map_or(key, |c| c.1);
                                        let mut on = fields.bool(key).unwrap_or(false);
                                        Checkbox::new(Bind::bound(&mut on)).label(tl!(name).to_owned()).show(ui);
                                        if fields.bool(key) != Some(on) {
                                            fields.set(key, on);
                                        }
                                    }
                                }
                            })
                        });
                    })
                    .output
            })
            .full_width();
            let has_points = analysis_cmds::COLUMNS.iter().any(|(key, _)| fields.bool(key) == Some(true));
            ParamDialog::command(key, tl!("Select Data Points"), vec![row]).ok_enabled(has_points)
        }
        Kind::ScaleMarker => {
            let rows = vec![
                Param::new("length", tl!("Length:"), ParamKind::number(Some(0.0001), Some(1e7), 1.0, 1.0, 4)).not_remembered(),
                Param::new("fontSize", tl!("Font Size:"), ParamKind::number(Some(1.0), Some(1000.0), 12.0, 1.0, 1)).unit(UnitKind::Points).not_remembered(),
                Param::new("displayText", tl!("Display Text"), ParamKind::bool(true)).not_remembered(),
                Param::new(
                    "textPosition",
                    tl!("Text Position:"),
                    ParamKind::choice(options(&[("bottom", tl!("Bottom")), ("top", tl!("Top"))]), Some("bottom".into())),
                )
                .not_remembered(),
                Param::new("color", tl!("Color:"), ParamKind::choice(options(&[("black", tl!("Black")), ("white", tl!("White"))]), Some("black".into())))
                    .not_remembered(),
            ];
            ParamDialog::command(key, tl!("Measurement Scale Marker"), rows)
        }
    };
    dialog.values(Bind::bound(fields))
}

#[cfg(test)]
#[path = "data_points_labels_tests.rs"]
mod data_points_labels_tests;

#[cfg(test)]
#[path = "scale_readout_tests.rs"]
mod scale_readout_tests;

#[cfg(test)]
#[path = "scale_dialog_open_tests.rs"]
mod scale_dialog_open_tests;

#[cfg(test)]
#[path = "scale_empty_units_tests.rs"]
mod scale_empty_units_tests;
