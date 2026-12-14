//! Filter › Blur Gallery: Field Blur, Iris Blur, Spin Blur and Tilt-Shift are edited on the image.
//!
//! The pins are the framework's `BlurPins`: the dialog row shows `BlurPinsPanel` and the canvas body shows
//! `BlurPinsOverlay`. This module is the glue to the app: the filter's bounds, the dialog's fields in the
//! engine's command shape, and the row and the overlay that read and write them.
//!
//! The fields hold what the command takes: `pins` (a JSON array, `FieldValue::Json`) with x and y as fractions of the
//! filter's bounds and radii as fractions of their shorter side; Tilt-Shift keeps the command's own `centerX`,
//! `centerY`, `blur`, `angle`, `focus` and `transition`. `selected` is the selected pin's index (-1 for none), shared
//! by the panel and the overlay, which run in different passes. The bounds are the engine's: on a Smart Object the placed
//! content, or the canvas for a filter saved before the pins followed the object (its `pinSpace` field); on any other
//! layer the selection's when there is one, else the canvas.

use craft::imaging::ui::blur_pins::{DEFAULT_AMOUNT, MAX_PINS};
use craft::imaging::ui::{BlurKind, BlurPin, BlurPins, BlurPinsOverlay, BlurPinsPanel, IrisShape, TiltBand};
use craft::ui::contract::{Bind, Show as _};
use craft::ui::dialog::StackDialog as _;
use craft::ui::patterns::form_dialogs::{DialogFields, FieldValue, HostedParamDialog, Param};
use serde_json::{Value, json};

use photocraft_engine::smart_cmds::{PIN_SPACE, PIN_SPACE_OBJECT};

use crate::PhotocraftApp;

pub const COMMAND: &str = "filter.blurGallery.fieldBlur";
pub const IRIS: &str = "filter.blurGallery.irisBlur";
pub const SPIN: &str = "filter.blurGallery.spinBlur";
pub const TILT: &str = "filter.blurGallery.tiltShift";

/// The Blur Gallery filters that open as this workspace.
pub fn handles(command: &str) -> bool {
    kind_of(command).is_some()
}

/// The Blur Gallery kind of `command`; `None` for any other command.
pub(crate) fn kind_of(command: &str) -> Option<BlurKind> {
    match command {
        COMMAND => Some(BlurKind::Field),
        IRIS => Some(BlurKind::Iris),
        SPIN => Some(BlurKind::Spin),
        TILT => Some(BlurKind::TiltShift),
        _ => None,
    }
}

/// The dialog field the selected pin's amount is mirrored to (remembered for the next opening).
fn amount_key(kind: BlurKind) -> &'static str {
    if kind == BlurKind::Spin { "blurAngle" } else { "blur" }
}

/// Whether the pins of the filter whose dialog fields are `fields` are fractions of the Smart Object (the engine's
/// [`PIN_SPACE_OBJECT`]) rather than of the canvas. A new dialog has no `pinSpace` yet and is for the object; a smart
/// filter saved before the pins followed the object is opened with `canvas` (see [`seed_saved_space`]).
pub(crate) fn object_space(fields: &DialogFields) -> bool {
    !matches!(fields.get(PIN_SPACE), Some(FieldValue::Text(t)) if t != PIN_SPACE_OBJECT)
}

/// Opening a saved smart filter's dialog on `recorded` params: the space its pins were saved in. A filter recorded
/// without one keeps the canvas, as the engine renders it, and OK writes that choice down.
pub(crate) fn seed_saved_space(fields: &mut DialogFields, command: &str, recorded: &serde_json::Map<String, Value>) {
    if !photocraft_engine::smart_cmds::is_blur_gallery(command) {
        return;
    }
    let space = recorded.get(PIN_SPACE).and_then(Value::as_str).unwrap_or("canvas");
    fields.set(PIN_SPACE, FieldValue::Text(space.to_owned()));
}

/// The placed content of the active Smart Object, as the engine resolves its filters' pins against it, kept for the
/// document's revision: the overlay asks on every pass, and the engine reads the object's source to answer.
fn object_bounds_cached(app: &PhotocraftApp) -> Option<[f64; 4]> {
    /// (document, layer, revision) and the bounds found for it.
    type Cached = ((u64, u64, u64), Option<[f64; 4]>);
    thread_local! {
        static LAST: std::cell::RefCell<Option<Cached>> = const { std::cell::RefCell::new(None) };
    }
    let st = app.session.active()?;
    let layer = st.active_layer?;
    let key = (st.doc.id.0, layer.0, st.revision);
    if let Some(hit) = LAST.with_borrow(|last| last.as_ref().filter(|(k, _)| *k == key).map(|(_, b)| *b)) {
        return hit;
    }
    // Whether the source can be read decides first, once: a source that can't be read just now (a linked file that is not
    // there) can come back without the revision moving, so nothing is kept for it. Read, its answer is kept, "none"
    // included (transparent or undecodable content stays so until the document changes).
    let readable = matches!(
        st.doc.layer(layer).map(|l| &l.content),
        Some(photocraft_doc::LayerContent::Smart(sm)) if photocraft_engine::smart_cmds::source_bytes(&st.doc.metadata, &sm.source).is_some()
    );
    let b = readable
        .then(|| photocraft_engine::smart_cmds::object_bounds(&st.doc, layer))
        .flatten()
        .map(|b| [f64::from(b.x0), f64::from(b.y0), f64::from(b.x1), f64::from(b.y1)]);
    if readable {
        LAST.with_borrow_mut(|last| *last = Some((key, b)));
    }
    b
}

fn rect_array(b: photocraft_geom::Rect) -> [f64; 4] {
    [f64::from(b.x0), f64::from(b.y0), f64::from(b.x1), f64::from(b.y1)]
}

/// Whether the active layer is a Smart Object, whose filters the engine resolves without the selection.
pub(crate) fn smart_layer_active(app: &PhotocraftApp) -> bool {
    app.session
        .active()
        .is_some_and(|st| st.active_layer.and_then(|l| st.doc.layer(l)).is_some_and(|l| matches!(l.content, photocraft_doc::LayerContent::Smart(_))))
}

/// The bounds the pins are fractions of, in document pixels, as the engine resolves them. On a Smart Object: the
/// placed content when the filter's pins are for the object (`object`) and it has any, else the canvas (the engine
/// ignores the selection there, and an empty object falls back to the canvas). On any other layer: the selection's,
/// else the canvas. Takes `&mut` because the selection's bounds are cached in the app.
pub(crate) fn document_bounds(app: &mut PhotocraftApp, object: bool) -> Option<[f64; 4]> {
    let canvas = app.session.active()?.doc.bounds();
    if smart_layer_active(app) {
        return Some(if object { object_bounds_cached(app).unwrap_or_else(|| rect_array(canvas)) } else { rect_array(canvas) });
    }
    let (doc, selection) = app.session.active().map(|st| (st.doc.id, st.doc.selection.clone()))?;
    let b = selection.map(|s| app.cached_bounds(u64::MAX - doc.0, &s)).filter(|b| !b.is_empty()).unwrap_or(canvas);
    Some(rect_array(b))
}

/// The bounds of a saved filter whose pins are fractions of the canvas, for the row of a dialog that opened on one.
pub(crate) fn canvas_bounds(app: &mut PhotocraftApp) -> Option<[f64; 4]> {
    document_bounds(app, false)
}

/// The kind, bounds and start pin a Blur Gallery `command` opens with; `None` for another command or without a
/// document. The bounds are those of a new filter (the object's on a Smart Object).
pub(crate) fn initial(app: &mut PhotocraftApp, command: &str) -> Option<(BlurKind, [f64; 4], BlurPin)> {
    let kind = kind_of(command)?;
    let bounds = document_bounds(app, true)?;
    Some((kind, bounds, start_of(&DialogFields::new(), kind)))
}

/// The start pin from the remembered values in `fields` (`blur`/`blurAngle`, the shape keys, Tilt-Shift's centre and
/// band), defaults for what is missing. `BlurPins::new` places it. `initial` starts from the defaults (an empty
/// field set); a caller that holds the restored fields passes them here.
pub(crate) fn start_of(fields: &DialogFields, kind: BlurKind) -> BlurPin {
    let num = |key: &str, d: f64| fields.number(key).filter(|v| v.is_finite()).unwrap_or(d);
    let mut pin = BlurPin::new(0.5, 0.5, num(amount_key(kind), DEFAULT_AMOUNT).clamp(0.0, kind.max()));
    match kind {
        BlurKind::Iris | BlurKind::Spin => pin.iris = Some(shape_from(kind, &num)),
        BlurKind::TiltShift => {
            pin.x = num("centerX", 0.5);
            pin.y = num("centerY", 0.5);
            pin.tilt = Some(TiltBand::new(num("angle", 0.0), num("focus", 0.1), num("transition", 0.15)));
        }
        // Field Blur has no shape; the enum is non-exhaustive.
        _ => {}
    }
    pin
}

/// An Iris or Spin shape from the numbers `num` reads under the command's keys.
fn shape_from(kind: BlurKind, num: &dyn Fn(&str, f64) -> f64) -> IrisShape {
    let d = if kind == BlurKind::Spin { IrisShape::spin() } else { IrisShape::iris() };
    // Roundness and feather are Iris only.
    let (roundness, feather) = if kind == BlurKind::Iris { (num("roundness", d.roundness), num("feather", d.feather)) } else { (d.roundness, d.feather) };
    IrisShape::new(num("radiusX", d.radius_x), num("radiusY", d.radius_y), num("angle", d.angle), roundness, feather)
}

/// Whether `fields` hold the pins (or Tilt-Shift's band) yet.
fn seeded(fields: &DialogFields, kind: BlurKind) -> bool {
    fields.contains(if kind == BlurKind::TiltShift { "centerX" } else { "pins" })
}

/// The pin objects under `pins`, in either form an untagged read gives: `Json(Array)` or `List([Json, ..])`.
fn json_pins(fields: &DialogFields) -> Vec<Value> {
    match fields.get("pins") {
        Some(FieldValue::Json(Value::Array(list))) => list.clone(),
        Some(FieldValue::List(items)) => items
            .iter()
            .filter_map(|item| match item {
                FieldValue::Json(v) => Some(v.clone()),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// One pin from its command object.
fn pin_of(kind: BlurKind, v: &Value) -> BlurPin {
    let num = |key: &str, d: f64| v.get(key).and_then(Value::as_f64).filter(|x| x.is_finite()).unwrap_or(d);
    let mut pin = BlurPin::new(num("x", 0.5), num("y", 0.5), num(amount_key(kind), DEFAULT_AMOUNT));
    if matches!(kind, BlurKind::Iris | BlurKind::Spin) {
        pin.iris = Some(shape_from(kind, &num));
    }
    pin
}

/// One pin as the command takes it.
fn pin_json(kind: BlurKind, p: &BlurPin) -> Value {
    match kind {
        BlurKind::Iris => {
            let s = p.iris.unwrap_or_else(IrisShape::iris);
            json!({"x": p.x, "y": p.y, "blur": p.amount, "radiusX": s.radius_x, "radiusY": s.radius_y, "angle": s.angle, "roundness": s.roundness, "feather": s.feather})
        }
        BlurKind::Spin => {
            let s = p.iris.unwrap_or_else(IrisShape::spin);
            json!({"x": p.x, "y": p.y, "blurAngle": p.amount, "radiusX": s.radius_x, "radiusY": s.radius_y, "angle": s.angle})
        }
        _ => json!({"x": p.x, "y": p.y, "blur": p.amount}),
    }
}

/// The pins in `fields`, cleaned, over `bounds`. A missing or hostile value takes its default.
pub(crate) fn pins_of(fields: &DialogFields, kind: BlurKind, bounds: [f64; 4]) -> BlurPins {
    let mut pins = BlurPins::new(kind, bounds, BlurPin::new(0.5, 0.5, DEFAULT_AMOUNT));
    pins.pins =
        if kind == BlurKind::TiltShift { vec![start_of(fields, kind)] } else { json_pins(fields).iter().take(MAX_PINS).map(|v| pin_of(kind, v)).collect() };
    // Tilt-Shift has one band. Its position fields can already have defaults when the dialog opens.
    pins.selected = if kind == BlurKind::TiltShift { Some(0) } else { fields.int("selected").and_then(|i| usize::try_from(i).ok()) };
    pins.clean();
    pins
}

/// Gives `set` each field the pins map to: the command's keys, the selected pin's amount (remembered for the next
/// opening) and `selected`. The row writes with `DialogFields::set`, the overlay with `HostedParamDialog::set_field`.
pub(crate) fn write_pins(pins: &BlurPins, mut set: impl FnMut(&'static str, FieldValue)) {
    if pins.kind == BlurKind::TiltShift {
        if let Some(p) = pins.pins.first() {
            let t = p.tilt.unwrap_or_else(TiltBand::default_band);
            for (key, v) in [("centerX", p.x), ("centerY", p.y), ("blur", p.amount), ("angle", t.angle), ("focus", t.focus), ("transition", t.transition)] {
                set(key, FieldValue::Number(v));
            }
        }
    } else {
        set("pins", FieldValue::Json(Value::Array(pins.pins.iter().map(|p| pin_json(pins.kind, p)).collect())));
        if let Some(p) = pins.selected.and_then(|i| pins.pins.get(i)) {
            set(amount_key(pins.kind), FieldValue::Number(p.amount));
        }
    }
    set("selected", FieldValue::Int(pins.selected.map_or(-1, |i| i as i64)));
}

/// Gives `set` the selected pin's place and shape for the visible Geometry fields (Tilt-Shift's band writes its own in
/// [`write_pins`]). The engine takes the whole pin list; these fields describe only the selected pin, so the row and the
/// overlay both call this whenever the pins change, a new selection included.
pub(crate) fn write_selected_geometry(pins: &BlurPins, mut set: impl FnMut(&'static str, FieldValue)) {
    if pins.kind == BlurKind::TiltShift {
        return;
    }
    let Some(pin) = pins.selected.and_then(|index| pins.pins.get(index)) else { return };
    set("centerX", FieldValue::Number(pin.x));
    set("centerY", FieldValue::Number(pin.y));
    if let Some(shape) = pin.iris {
        for (key, value) in [("radiusX", shape.radius_x), ("radiusY", shape.radius_y), ("angle", shape.angle)] {
            set(key, FieldValue::Number(value));
        }
        if pins.kind == BlurKind::Iris {
            set("roundness", FieldValue::Number(shape.roundness));
            set("feather", FieldValue::Number(shape.feather));
        }
    }
}

/// The dialog row of the pins: the selected pin's amount and the hints, with the canvas's presses passed through.
/// A dialog that opens without the pins gets `start` as its one pin.
pub(crate) fn blur_row(kind: BlurKind, bounds: [f64; 4], canvas: [f64; 4], on_object: bool, start: BlurPin) -> Param {
    Param::custom("pins", tl!("Blur Pins"), move |ui, fields, cx| {
        // `bounds` are the object's (a new filter's) and `canvas` the canvas's, for a saved filter whose pins are
        // fractions of it; the field `pinSpace` says which this dialog is for.
        let bounds = if object_space(fields) { bounds } else { canvas };
        if !seeded(fields, kind) {
            write_pins(&BlurPins::new(kind, bounds, start), |k, v| fields.set(k, v));
        }
        // A new filter on a Smart Object states that its pins are fractions of the object.
        if on_object && !fields.contains(PIN_SPACE) {
            fields.set(PIN_SPACE, FieldValue::Text(PIN_SPACE_OBJECT.to_owned()));
        }
        let mut pins = pins_of(fields, kind, bounds);
        let before = pins.clone();
        let mut panel = BlurPinsPanel::new(&mut pins);
        if let Some(canvas) = cx.canvas() {
            panel = panel.canvas(canvas);
        }
        let response = panel.show(ui).response;
        if pins != before {
            let mut set = |k, v| fields.set(k, v);
            write_pins(&pins, &mut set);
            write_selected_geometry(&pins, &mut set);
        }
        response
    })
}

/// Whether the Blur Gallery pins are drawn and take input: View › Show › Edit Pins hides them, and hides only these (the
/// pin warp's pins stay). Show Extras is not part of this gate: the pins show with Extras off today and the issue
/// (#18535) did not measure otherwise.
pub(crate) fn pins_shown(app: &PhotocraftApp) -> bool {
    app.ui.view.show.edit_pins
}

/// The pins over the canvas while a Blur Gallery dialog is the top dialog. Called among the canvas body's controls
/// with the canvas's rect. Each pass reads the pins from the dialog's fields and writes back only its own edit, so a
/// second pass in one frame applies only the input it has.
pub(crate) fn overlay(app: &mut PhotocraftApp, ui: &mut egui::Ui, at: egui::Rect) {
    if !pins_shown(app) {
        return;
    }
    let top = app.framework.dialogs.stack().top();
    let kind = app.framework.dialogs.get::<HostedParamDialog>().filter(|d| Some(d.id()) == top).and_then(|d| d.key()).and_then(kind_of);
    let Some(kind) = kind else { return };
    let Some(object) = app.framework.dialogs.get::<HostedParamDialog>().map(|d| object_space(d.fields())) else { return };
    let Some(bounds) = document_bounds(app, object) else { return };
    let Some(dialog) = app.framework.dialogs.get_mut::<HostedParamDialog>() else { return };
    let mut pins = pins_of(dialog.fields(), kind, bounds);
    let before = pins.clone();
    BlurPinsOverlay::new(tl!("Blur Pins"), Bind::bound(&mut pins)).show_at(ui, at);
    if pins != before {
        let mut set = |key, value| dialog.set_field(key, value);
        write_pins(&pins, &mut set);
        write_selected_geometry(&pins, &mut set);
    }
}

/// Preview proxies run at 1/`k` of the document: the pins' pixel blur scales with them, as the
/// top-level pixel params (Tilt-Shift's `blur`) already do. Spin's blur angle doesn't.
pub fn scale_for_proxy(params: &mut Value, k: u32) {
    if k <= 1 {
        return;
    }
    let Some(list) = params.get_mut("pins").and_then(Value::as_array_mut) else { return };
    for pin in list {
        if let Some(b) = pin.get("blur").and_then(Value::as_f64) {
            pin["blur"] = json!(b / f64::from(k));
        }
    }
}
