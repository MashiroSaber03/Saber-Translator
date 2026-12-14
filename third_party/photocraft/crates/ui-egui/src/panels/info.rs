use craft::behavior::ColumnWidth;
use craft::color_ui::ui::{InfoColor, InfoDocumentSizes, InfoMeasure, InfoPanel, InfoReadings, InfoWords, SamplerReadout};
use craft::theme::variant::Tone;
use craft::ui::contract::{Gap, Props as _, Show as _, ShowContainer as _};
use craft::ui::display::{Divider, Elide, Shade, Text};
use craft::ui::form::{Field, FieldGroup};
use craft::ui::layout::{CellAlign, GridFit};
use craft::ui::layout_components::{Grid, Stack};
use craft::ui::notices::{Notice, NoticeLayout};
use craft::ui::runtime::env::{Env, Label};
use egui::Ui;
use photocraft_engine::color_cmds::ColorExt;
use photocraft_engine::prefs::{Unit, UnitsAndRulers};

use super::{PhotocraftApp, Value, json};
use crate::canvas::document_display::CanvasHost;

#[cfg(test)]
#[path = "info_cmyk_values_tests.rs"]
mod info_cmyk_values_tests;

#[cfg(test)]
#[path = "info_document_sizes_tests.rs"]
mod info_document_sizes_tests;

/// A missing Info readout value, as craft's Info panel draws it.
const DASH: &str = "–";

/// The Info panel's two equal halves.
const HALVES: [ColumnWidth; 2] = [ColumnWidth::fill(1.0), ColumnWidth::fill(1.0)];

/// The active document's pixel under the pointer, if the pointer is over the image.
pub(crate) fn hover_pixel(app: &PhotocraftApp) -> Option<(i32, i32)> {
    let size = app.session.active()?.doc.size;
    app.hover_doc.map(|p| (p[0].floor() as i32, p[1].floor() as i32)).filter(|(x, y)| *x >= 0 && *y >= 0 && *x < size.width as i32 && *y < size.height as i32)
}

/// The colour the Info panel reads at document pixel `(x, y)`, straight RGBA 0..1: averaged over
/// the Eyedropper's Sample Size over the box it reads at the view zoom, as in Photoshop (#1649,
/// #11751), and cached per pixel, revision, size and zoom.
pub(crate) fn pointer_sample(app: &mut PhotocraftApp, (x, y): (i32, i32)) -> Option<[f32; 4]> {
    let st = app.session.active()?;
    let (doc, rev) = (st.doc.id, st.revision);
    let sample_size = app.ui.tool_options.eyedropper.size.pixels();
    let zoom = app.current_zoom();
    let key = (doc, x, y, rev, sample_size, zoom.to_bits());
    if let Some((k, v)) = app.info_sample
        && k == key
    {
        return Some(v);
    }
    let params = json!({"x": f64::from(x) + 0.5, "y": f64::from(y) + 0.5, "size": sample_size, "zoom": f64::from(zoom)});
    let v: Vec<f32> = serde_json::from_value(app.session.execute("document.sampleColor", params).ok()?).ok()?;
    let v = [*v.first()?, *v.get(1)?, *v.get(2)?, *v.get(3)?];
    app.info_sample = Some((key, v));
    Some(v)
}

fn pointer_cmyk_sample(app: &mut PhotocraftApp, (x, y): (i32, i32)) -> Option<[f32; 4]> {
    let st = app.session.active()?;
    let size = app.ui.tool_options.eyedropper.size;
    let key = (st.doc.id, x, y, st.revision, size.pixels(), app.current_zoom().to_bits());
    if let Some((stored, value)) = app.info_cmyk_sample
        && stored == key
    {
        return value;
    }
    let value = crate::canvas::sampling::native_color(app, [f64::from(x) + 0.5, f64::from(y) + 0.5], size, craft::color_ui::ui::SampleSource::All)
        .map(|(_, inks)| inks);
    app.info_cmyk_sample = Some((key, value));
    value
}

/// The Info panel's W and H for a size of `wh` px (the selection's or the pending crop frame's):
/// both go through the ruler unit's formatter at `dpi`, percent of the document's `extent`.
pub(crate) fn wh_readout(ur: &UnitsAndRulers, dpi: f64, extent: [f64; 2], wh: [f64; 2]) -> [String; 2] {
    [ur.format(wh[0], dpi, extent[0]), ur.format(wh[1], dpi, extent[1])]
}

/// A position in the Info panel uses fixed decimals and marks percentages.
fn position_readout(units: &UnitsAndRulers, px: f64, dpi: f64, extent: f64) -> Label {
    let unit = units.rulers;
    let decimals = if unit == Unit::Millimeters { 1 } else { unit.decimals() };
    let value = unit.from_px(px, dpi, extent, units.point_size.per_inch());
    // Keep the existing half-away-from-zero rounding, including a half tenth of a percent.
    let scale = 10f64.powi(decimals as i32);
    let rounded = (value * scale).round() / scale;
    let rounded = if rounded == 0.0 { 0.0 } else { rounded };
    let suffix = if unit == Unit::Percent { "%" } else { "" };
    Label::from(format!("{rounded:.decimals$}{suffix}"))
}

/// The Info panel's ruler cells (#11991), shown while the Ruler tool is active and a ruler is
/// drawn: the angle and length(s), and the point and size the X/Y and W/H cells show instead of
/// the pointer's and the selection's.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RulerRows {
    /// The angle and length (a plain ruler) or the angle and both arms' lengths (a protractor), as value strings;
    /// the panel words their names.
    pub(crate) measure: InfoMeasure,
    /// The start point (a plain ruler) or the second arm's end (a protractor), in document pixels.
    pub(crate) point: [f64; 2],
    /// End minus start, signed and y down, for a plain ruler. A protractor's is not measured, so
    /// W/H keep showing what they show today.
    pub(crate) size: Option<[f64; 2]>,
}

/// [`RulerRows`] for the active document, or `None` with another tool or no ruler. Lengths are in
/// the ruler unit with 2 decimals and the angle has 1 decimal and "°"; the options bar's Use
/// Measurement Scale never changes them, as measured.
pub(crate) fn ruler_rows(app: &PhotocraftApp) -> Option<RulerRows> {
    if app.ui.tool != crate::state::Tool::Ruler {
        return None;
    }
    let doc = &app.session.active()?.doc;
    let r = doc.measurement.ruler?;
    // A unit scale: the Info panel reads pixels converted to the ruler unit, never the scale.
    let info = photocraft_engine::analysis_cmds::ruler_info(&r, &Default::default());
    let g = |k: &str| info[k].as_f64();
    let units = &app.session.prefs().units_and_rulers;
    let dpi = f64::from(doc.resolution_dpi);
    let length = |px: f64| {
        let v = units.rulers.from_px(px, dpi, f64::from(doc.size.width), units.point_size.per_inch());
        format!("{v:.2}")
    };
    let angle = format!("{:.1}°", g("angle")?);
    match r.protractor {
        None => Some(RulerRows { measure: InfoMeasure::line(angle, length(g("l1")?)), point: r.start, size: Some([g("w")?, g("h")?]) }),
        Some(q) => Some(RulerRows { measure: InfoMeasure::protractor(angle, length(g("l1")?), length(g("l2")?)), point: q, size: None }),
    }
}

/// The 8-bit value of a channel read 0..1.
fn byte(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Resolve a custom ICC file only when its working-space setting changes, not every pointer frame.
fn working_cmyk_converter(app: &PhotocraftApp) -> craft::cms::convert::CmykConverter {
    let spec = &app.session.color().settings.working_cmyk;
    let key = egui::Id::unique("Info working CMYK converter");
    if let Some((stored, converter)) = app.ctx().data(|data| data.get_temp::<(String, craft::cms::convert::CmykConverter)>(key))
        && stored == *spec
    {
        return converter;
    }
    let converter = photocraft_engine::sampler_cmds::working_cmyk(&app.session);
    app.ctx().data_mut(|data| data.insert_temp(key, (spec.clone(), converter.clone())));
    converter
}

/// The Quick Mask channel under the pointer as an 8-bit K value, or `None` out of Quick Mask or off the image.
pub(crate) fn quick_mask_k(app: &PhotocraftApp, (x, y): (i32, i32)) -> Option<u8> {
    let mask = app.session.active()?.doc.quick_mask.as_ref()?;
    Some(byte(mask.surface.sample_channel(x, y, 0)))
}

/// The Info panel's first colour readout under the pointer: RGB out of Quick Mask, one K row in Quick Mask (#17797).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FirstColorReadout {
    /// 8-bit sRGB.
    Rgb([u8; 3]),
    /// The Quick Mask channel (0 = black / masked, 255 = white / selected).
    K(u8),
}

/// The first colour readout [`readings`] carries for the active document.
pub(crate) fn first_color_readout(app: &PhotocraftApp, color: Option<InfoColor>) -> Option<FirstColorReadout> {
    let color = color?;
    if app.session.active().is_some_and(|st| st.doc.quick_mask.is_some()) {
        Some(FirstColorReadout::K(color.rgb[0]))
    } else {
        Some(FirstColorReadout::Rgb(color.rgb))
    }
}

/// CMYK percent for the pointer sample `c`, through the same path as out of Quick Mask. With `working_cmyk` (an RGB
/// document) the selected working CMYK converts it, as in the Color Picker.
fn pointer_cmyk(
    app: &mut PhotocraftApp,
    pointer: Option<(i32, i32)>,
    c: [f32; 4],
    cmyk_space: Option<&std::sync::Arc<photocraft_color::convert::CmykSpace>>,
    working_cmyk: bool,
) -> [u8; 4] {
    let native = pointer.and_then(|point| pointer_cmyk_sample(app, point));
    let cmyk = native.map(|inks| inks.map(|v| (v.clamp(0.0, 1.0) * 100.0).round() as i32)).unwrap_or_else(|| {
        if !working_cmyk {
            photocraft_color::convert::with_cmyk_space(cmyk_space, || photocraft_engine::sampler_cmds::device_cmyk(c[0], c[1], c[2]))
        } else {
            let working = working_cmyk_converter(app);
            photocraft_engine::sampler_cmds::device_cmyk_in(&working, [c[0], c[1], c[2]])
        }
    });
    cmyk.map(|v| v.clamp(0, 100) as u8)
}

enum GradientReadout {
    Classic { from: [f64; 2], to: [f64; 2] },
    Live { start: (i32, i32) },
}

fn gradient_readout(app: &PhotocraftApp, unit: Unit) -> Option<GradientReadout> {
    use photocraft_doc::ColorMode;

    let drag = &app.canvas_tools.gradient;
    let doc = &app.session.active()?.doc;
    if app.ui.tool != crate::state::Tool::Gradient
        || !drag.started
        || drag.redraw.is_some()
        || unit != Unit::Pixels
        || app.current_zoom() != 1.0
        || matches!(doc.mode, ColorMode::Bitmap | ColorMode::Duotone | ColorMode::Multichannel)
        || crate::canvas::paint_target(app).as_str() != Some("pixels")
    {
        return None;
    }

    let from = drag.from?.map(f64::from);
    if crate::gradient_ui::live_mode(app) {
        let start = (from[0].floor() as i32, from[1].floor() as i32);
        return doc.bounds().contains(start.0, start.1).then_some(GradientReadout::Live { start });
    }

    Some(GradientReadout::Classic { from, to: drag.to.map(f64::from) })
}

fn classic_gradient_measure(app: &PhotocraftApp, from: [f64; 2], to: [f64; 2]) -> InfoMeasure {
    let [dx, dy] = [to[0] - from[0], to[1] - from[1]];
    // Document Y points down. A horizontal drag to the left is shown as positive 180 degrees.
    let angle = (0.0 - dy).atan2(dx).to_degrees();
    let env = Env::of_root(app.ctx());
    let format = env.format();
    let number = |value, digits| format.number_ungrouped(value, digits);
    InfoMeasure::move_drag([number(dx, 0), number(dy, 0)], format!("{}°", number(angle, 1)), number(dx.hypot(dy), 2))
}

/// What the Info panel shows now: the colour under the pointer (RGB and CMYK, or one K row in Quick Mask), its
/// position, the selection's or pending crop frame's size (with the Ruler tool, a drawn ruler's point and size), the
/// document size and the Color Sampler `samplers`. A guide being dragged (#5728) shows its position on its own axis
/// only, even when the pointer is outside the canvas. Without a document the readings are empty, which the panel
/// shows as its no-document notice.
pub(crate) fn readings<'a>(app: &mut PhotocraftApp, samplers: &'a [(SamplerReadout, [Label; 2])]) -> InfoReadings<'a> {
    let Some(st) = app.session.active() else { return InfoReadings::new() };
    let in_quick_mask = st.doc.quick_mask.is_some();
    let (size, origin, dpi, idx) = (st.doc.size, st.doc.ruler_origin, f64::from(st.doc.resolution_dpi), app.session.active_index());
    let cmyk_space = photocraft_compose::cmyk_space(&st.doc);
    let working_cmyk = st.doc.mode == photocraft_doc::ColorMode::Rgb;
    let selection = st.doc.selection.as_ref().map(photocraft_compose::bounds::content_bounds).map(|r| [r.width() as f64, r.height() as f64]);
    // Positions and sizes in the ruler unit (Preferences › Units & Rulers).
    let units = app.session.prefs().units_and_rulers.clone();
    let extent = [f64::from(size.width), f64::from(size.height)];
    // With the Crop tool, W and H are the pending frame's, as in Photoshop (#3145).
    // With a drawn ruler and the Ruler tool, X/Y are its point and W/H its size (#11991).
    let ruler = ruler_rows(app);
    let wh = ruler.as_ref().and_then(|r| r.size).or(crate::crop_ui::info_size(app)).or(selection);
    let guide = idx.and_then(|idx| craft::ui::canvas_controls::reading::running(app.ctx(), CanvasHost::primary(app, idx).canvas_id()));
    let gradient = gradient_readout(app, units.rulers);
    let pointer = match &gradient {
        Some(GradientReadout::Classic { .. }) => None,
        Some(GradientReadout::Live { start }) => Some(*start),
        None => hover_pixel(app),
    };
    let rgba = pointer.and_then(|p| pointer_sample(app, p));
    let color = if in_quick_mask {
        // First readout: the Quick Mask channel as K. Second readout (CMYK) stays the composite under the
        // pointer, as today (*not measured* for Quick Mask).
        match pointer.and_then(|p| quick_mask_k(app, p)) {
            Some(k) => {
                let cmyk = match rgba {
                    Some(c) => pointer_cmyk(app, pointer, c, cmyk_space.as_ref(), working_cmyk),
                    None => [0, 0, 0, 0],
                };
                Some(InfoColor::from_parts([k, k, k], cmyk))
            }
            None => None,
        }
    } else {
        rgba.map(|c| {
            // Colour-managed CMYK in percent like Photoshop's readout, through the same conversion as the Color
            // Picker (#8101) and the Color Sampler readout (`sampler_cmds::device_cmyk`).
            InfoColor::from_parts([byte(c[0]), byte(c[1]), byte(c[2])], pointer_cmyk(app, pointer, c, cmyk_space.as_ref(), working_cmyk))
        })
    };
    // Measured from the rulers' zero point (#2955).
    let at = |axis: usize, px: f64| position_readout(&units, px - origin[axis], dpi, extent[axis]);
    let position = match (&ruler, guide) {
        (Some(r), _) => Some([at(0, r.point[0]), at(1, r.point[1])]),
        (None, Some(g)) if g.along == craft::behavior::Axis::Y => Some([at(0, g.position), Label::Empty]),
        (None, Some(g)) => Some([Label::Empty, at(1, g.position)]),
        (None, None) => match &gradient {
            Some(GradientReadout::Classic { to, .. }) => Some([at(0, to[0].floor()), at(1, to[1].floor())]),
            _ => pointer.map(|p| [at(0, f64::from(p.0)), at(1, f64::from(p.1))]),
        },
    };
    let measure = match gradient {
        Some(GradientReadout::Classic { from, to }) => Some(classic_gradient_measure(app, from, to)),
        _ => ruler.map(|r| r.measure),
    };
    let extent_labels = wh.map(|s| wh_readout(&units, dpi, extent, s).map(Label::from));
    InfoReadings::new().color(color).position(position).extent(extent_labels).measure(measure).document(Some([size.width, size.height])).samplers(samplers)
}

/// The first `N` entries of the JSON array `v` as bytes; `None` when one is missing or not a byte.
fn channels<const N: usize>(v: &Value) -> Option<[u8; N]> {
    let list = v.as_array()?;
    let mut out = [0u8; N];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = u8::try_from(list.get(i)?.as_i64()?).ok()?;
    }
    Some(out)
}

/// The Color Sampler points (#1046) as the panel shows them: each with its position in the current ruler
/// unit and the same RGB/CMYK readout as the pointer (one composite pixel each). A point with no colour
/// to read is left out.
pub(crate) fn sampler_rows(app: &mut PhotocraftApp) -> Vec<(SamplerReadout, [Label; 2])> {
    if app.ui.analysis.hide_color_samplers {
        return Vec::new();
    }
    let readouts = sampler_readouts(app);
    let Some(st) = app.session.active() else { return Vec::new() };
    let (size, dpi) = (st.doc.size, f64::from(st.doc.resolution_dpi));
    let units = &app.session.prefs().units_and_rulers;
    readouts
        .iter()
        .filter_map(|s| {
            let at = s["position"]
                .as_array()
                .map_or((0.0, 0.0), |a| (a.first().and_then(Value::as_f64).unwrap_or(0.0), a.get(1).and_then(Value::as_f64).unwrap_or(0.0)));
            let (rgb, cmyk) = (channels::<3>(&s["rgb"])?, channels::<4>(&s["cmyk"])?);
            let number = usize::try_from(s["number"].as_i64().unwrap_or(0)).unwrap_or(0);
            // The point sits on its pixel's centre (#11725); the row names the pixel, as the pointer row does.
            let (x, y) = (at.0.floor(), at.1.floor());
            let labels = [position_readout(units, x, dpi, f64::from(size.width)), position_readout(units, y, dpi, f64::from(size.height))];
            Some((SamplerReadout::from_values(number, [x as i64, y as i64], rgb, cmyk), labels))
        })
        .collect()
}

/// Whether the foreground or background Color Picker is open and samples the image (#19717). The system colour dialog
/// that stands in for it (an external picker, #19868) never samples, so it does not count; the app's own picker shown
/// when the system dialog cannot open does.
pub(crate) fn tool_color_picker_open(app: &PhotocraftApp) -> bool {
    use crate::color_picker_ui::PickTarget;
    crate::color_picker_ui::find(app, |target| matches!(target, PickTarget::Foreground | PickTarget::Background))
        .is_some_and(|(id, _)| app.framework.dialogs.get_by_id::<craft::color_ui::ui::ColorPickerDialog>(id).is_some_and(|picker| !picker.is_external()))
}

/// The Info panel's hint line: while the foreground or background Color Picker is open, a click on the image picks
/// its new colour (#19717). The longer text the 32-bit picker first shows is not measured, so it is left out.
pub(crate) fn hint(app: &PhotocraftApp) -> Option<Label> {
    tool_color_picker_open(app).then(|| Label::from(tl!("Click image to choose new color")))
}

/// Photoshop's Info panel: colour under the pointer (RGB and CMYK, or one K row in Quick Mask), position, selection size,
/// and the hint line.
pub(super) fn info_panel(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    let in_quick_mask = app.session.active().is_some_and(|st| st.doc.quick_mask.is_some());
    let samplers = sampler_rows(app);
    let readings = readings(app, &samplers);
    let has_document = readings.document.is_some();
    let sizes = super::chrome_ui::status_values(app).document_sizes.map(|(flat, layered)| [flat, layered].map(super::chrome_ui::fmt_bytes));
    if in_quick_mask {
        show_quick_mask_info(ui, &readings, first_color_readout(app, readings.color), sizes.as_ref());
    } else {
        let sizes = sizes.map(|[flat, layered]| InfoDocumentSizes::new(flat, layered));
        let readings = readings.document_sizes(sizes);
        InfoPanel::new(tl!("Info"), &readings).show(ui);
    }
    if let Some(hint) = hint(app) {
        Text::new(hint).shade(Shade::Faint).elide(Elide::End).show(ui);
    }
    tool_hint(app, ui, has_document);
}

/// The temporary Move tool's hint while Ctrl is held over the Eyedropper (#17729).
fn temporary_move_hint(mods: craft::keymap::Mods) -> [Option<&'static str>; 2] {
    let mac = cfg!(target_os = "macos");
    match (mods.alt, mods.shift) {
        (true, false) => [Some(tl!("Drag to move the layer or a copy of the selection.")), Some(tl!("Shift constrains it to 45 degree steps."))],
        (false, true) => [Some(tl!("Drag to move the layer or selection in 45 degree steps.")), None],
        _ if mac => [Some(tl!("Drag to move the layer or selection.")), Some(tl!("Shift and Option change the move options."))],
        _ => [Some(tl!("Drag to move the layer or selection.")), Some(tl!("Shift and Alt change the move options."))],
    }
}

/// The hint of the Brush tool's Alt eyedropper (#17730): shorter than the Eyedropper's own.
fn temporary_eyedropper_hint() -> &'static str {
    tl!("Click to choose a new foreground color")
}

#[cfg(test)]
#[path = "../info_eyedropper_tool_hint_tests.rs"]
mod info_eyedropper_tool_hint_tests;

#[cfg(test)]
#[path = "../info_temporary_move_hint_tests.rs"]
mod info_temporary_move_hint_tests;

#[cfg(test)]
#[path = "../info_temporary_eyedropper_hint_tests.rs"]
mod info_temporary_eyedropper_hint_tests;

/// A name and its value, or `None` for a dash — same cell shape as craft's Info panel.
type InfoCell = (Label, Option<Label>);

fn info_number(value: Option<impl ToString>) -> Option<Label> {
    value.map(|value| Label::from(value.to_string()))
}

fn info_percent(value: Option<u8>) -> Option<Label> {
    value.map(|value| Label::from(format!("{value}%")))
}

fn info_half(ui: &mut Ui, cells: &[InfoCell]) {
    let _ = FieldGroup::new(Label::from("")).gap(Gap::Tight).show(ui, |ui, _| {
        for (name, value) in cells {
            let value = value.clone().unwrap_or_else(|| Label::from(DASH));
            let _ = Field::new(name.clone()).value(value.as_str()).show(ui, |ui, _| {
                Text::new(value.clone()).show(ui);
            });
        }
    });
}

fn info_block(ui: &mut Ui, [left, right]: &[Vec<InfoCell>; 2]) {
    let _ = Grid::new(&HALVES).fit(GridFit::Fixed).cells(CellAlign::Top).show(ui, |ui, _| {
        info_half(ui, left);
        info_half(ui, right);
    });
}

/// Info panel while Quick Mask is on: the first colour half is one K row (the mask under the pointer); the second
/// half and the rest of the panel match today's layout.
fn show_quick_mask_info(ui: &mut Ui, readings: &InfoReadings<'_>, first_readout: Option<FirstColorReadout>, sizes: Option<&[String; 2]>) {
    let words = Env::of(ui).words::<InfoWords>();
    if readings.document.is_none() {
        let _ = Notice::new(Tone::Neutral, words.no_document.clone()).layout(NoticeLayout::Centred).show(ui);
        return;
    }
    let name = |label: &Label| label.clone();
    let cmyk_names = [name(&words.c), name(&words.m), name(&words.y), name(&words.k)];
    let _ = Stack::new().label(Label::from(tl!("Info").to_owned())).show(ui, |ui, _| {
        let color = readings.color;
        // One K row from [`first_color_readout`] (Quick Mask channel under the pointer).
        let k = match first_readout {
            Some(FirstColorReadout::K(k)) => Some(k),
            _ => None,
        };
        let first = vec![(name(&words.k), info_number(k))];
        let cmyk = cmyk_names.iter().enumerate().map(|(at, name)| (name.clone(), info_percent(color.map(|color| color.cmyk[at])))).collect();
        let mut blocks = vec![[first, cmyk]];
        match &readings.measure {
            Some(InfoMeasure::Line { angle, length, .. }) => {
                blocks.push([vec![(name(&words.angle), Some(angle.clone()))], vec![(name(&words.length), Some(length.clone()))]]);
            }
            Some(InfoMeasure::Protractor { angle, first, second, .. }) => {
                blocks.push([
                    vec![(name(&words.angle), Some(angle.clone()))],
                    vec![(name(&words.length1), Some(first.clone())), (name(&words.length2), Some(second.clone()))],
                ]);
            }
            // InfoMeasure is non-exhaustive; keep today's behaviour for unknown variants.
            _ => {}
        }
        let (position, extent) = (readings.position.as_ref(), readings.extent.as_ref());
        let axes = [(name(&words.x), name(&words.w)), (name(&words.pos_y), name(&words.h))];
        let (mut at, mut size) = (Vec::new(), Vec::new());
        for (axis, (position_name, extent_name)) in axes.into_iter().enumerate() {
            at.push((position_name, position.map(|at| at[axis].clone())));
            size.push((extent_name, extent.map(|size| size[axis].clone())));
        }
        blocks.push([at, size]);
        for (at, block) in blocks.iter().enumerate() {
            if at > 0 {
                Divider::horizontal().show(ui);
            }
            info_block(ui, block);
        }
        if let Some([flat, layered]) = sizes {
            let line = words.document_sizes.fill(&[("flattened", flat.as_str()), ("layered", layered.as_str())]);
            Divider::horizontal().show(ui);
            Text::new(Label::from(line)).show(ui);
        }
        let rgb_names = [name(&words.r), name(&words.g), name(&words.b)];
        for (readout, position) in readings.samplers {
            Divider::horizontal().show(ui);
            Text::new(Label::from(format!("#{}", readout.number))).show(ui);
            let place = [vec![(name(&words.x), Some(position[0].clone()))], vec![(name(&words.pos_y), Some(position[1].clone()))]];
            let rgb = rgb_names.iter().zip(readout.rgb).map(|(name, value)| (name.clone(), info_number(Some(value)))).collect();
            let cmyk = cmyk_names.iter().zip(readout.cmyk).map(|(name, value)| (name.clone(), info_percent(Some(value)))).collect();
            info_block(ui, &place);
            info_block(ui, &[rgb, cmyk]);
        }
    });
}

/// What the Zoom tool's Info hint reads from the app rather than the pointer and keys: the options bar's direction,
/// which it changes without a command, and whether a canvas drag is on, whose end shows the hint for the keys held
/// then. The Info panel's version holds it, so the panel does not replay a stale hint.
pub(crate) fn zoom_hint_inputs(app: &PhotocraftApp) -> Option<(bool, bool)> {
    (app.ui.tool == crate::state::Tool::Zoom).then(|| (app.ui.tool_options.zoom_in, crate::canvas::tools::in_gesture(app)))
}

/// Whether a Zoom tool click in direction `inward` changes the active view's zoom: not at the greatest zoom inward
/// or at the document's least zoom outward (#17964).
fn zoom_can_step(app: &PhotocraftApp, inward: bool) -> bool {
    use craft::behavior::{canvas::ZoomScheme, kurbo::Size};

    let Some(document) = app.session.active() else { return true };
    let size = Size::new(f64::from(document.doc.size.width), f64::from(document.doc.size.height));
    let zoom = app.current_zoom();
    let next = ZoomScheme::PHOTOSHOP.step(f64::from(zoom), if inward { 1 } else { -1 }, size);
    // The view keeps its zoom as f32, so compare there: a zoom at a limit reads a hair off the scheme's f64 limit,
    // and any other step lands on another f32.
    next as f32 != zoom
}

/// The Zoom tool's Info hint (#17963): the zoom in or out a click makes over the image, flipped by Alt, or the
/// general line off the image and when the click cannot zoom further (#17964). Space alone is the temporary Hand tool
/// and shows its hint (#17965); Ctrl is the temporary Move tool, whose hint is its own item. While the mouse button is
/// down the hint stays what it was at the press.
fn zoom_hint(app: &PhotocraftApp, ui: &egui::Ui, key: egui::Id) -> Option<&'static str> {
    use craft::ui::runtime::{keys, pointer};

    let ctx = ui.ctx();
    // The press frame reads the keys it brings; the frames after it keep that hint.
    if ui.input(|input| input.pointer.any_down() && !input.pointer.any_pressed())
        && let Some(hint) = ctx.data(|data| data.get_temp::<Option<&'static str>>(key))
    {
        return hint;
    }

    let mods = pointer::mods(ctx);
    let command = mods.cmd || mods.ctrl;
    let space = keys::held(ctx).contains(&craft::keymap::Key::Space);
    let mode_in = app.ui.tool_options.zoom_in || crate::spring_tools::holds(app, crate::state::Tool::Zoom);
    let general = tl!("Click or drag over the image to enlarge it. The options bar sets the zoom direction.");
    let hint = if command && (!space || mods.alt) {
        None
    } else if app.hover_doc.is_none() {
        Some(general)
    } else if space && !command && !mods.alt {
        Some(if cfg!(target_os = "macos") {
            tl!("Drag to scroll the image in any direction.  Option and Command give more options")
        } else {
            tl!("Drag to scroll the image in any direction.  Alt and Ctrl give more options")
        })
    } else {
        // Alt flips the mode; Ctrl+Space zooms in and Alt+Space out, whatever the mode.
        let inward = if mods.alt { !(mode_in || space) } else { mode_in || space };
        Some(match (zoom_can_step(app, inward), inward, mods.alt) {
            (false, _, _) => general,
            (true, true, true) => tl!("Zoom in"),
            (true, false, true) => tl!("Zoom out"),
            (true, true, false) if cfg!(target_os = "macos") => {
                tl!("Click to zoom in, or drag a marquee to zoom to that area.  Option and Command give more options.")
            }
            (true, true, false) => tl!("Click to zoom in, or drag a marquee to zoom to that area.  Alt and Ctrl give more options."),
            (true, false, false) if cfg!(target_os = "macos") => tl!("Click to zoom out. Option and Command give more options."),
            (true, false, false) => tl!("Click to zoom out. Alt and Ctrl give more options."),
        })
    };
    if !ui.is_sizing_pass() {
        ctx.data_mut(|data| data.insert_temp(key, hint));
    }
    hint
}

/// The Info panel hint for the Type tool (#17908): the spacebar while it is idle, and how an open
/// text edit ends while a type layer is being edited. The other type tools (vertical, mask) are not
/// measured and keep today's behaviour of no hint line.
fn type_hint(app: &PhotocraftApp) -> [Option<&'static str>; 2] {
    let spacebar = tl!("The spacebar switches to the navigation tools.");
    if let Some(edit) = app.ui.text_edit.as_ref() {
        // Escape ends the open edit as a commit only when Preferences > Type > "Use Escape to
        // Commit" is on (a Type Mask commits on Escape whatever it says, #12070). The editor reads
        // that preference in type_tool::controls, so the hint promises no more than the editor does.
        let esc_accepts = edit.mask || app.session.prefs().type_.use_esc_to_commit;
        let commit = if esc_accepts {
            if cfg!(target_os = "macos") {
                tl!("Click outside the text, or press Escape, to accept it; Command and period discard the edit.")
            } else {
                tl!("Click outside the text, or press Escape, to accept it; Ctrl and period discard the edit.")
            }
        } else if cfg!(target_os = "macos") {
            tl!("Click outside the text to accept it; Escape, or Command and period, discard the edit.")
        } else {
            tl!("Click outside the text to accept it; Escape, or Ctrl and period, discard the edit.")
        };
        [Some(commit), Some(spacebar)]
    } else {
        [Some(spacebar), None]
    }
}

fn tool_hint(app: &PhotocraftApp, ui: &mut egui::Ui, has_document: bool) {
    use craft::ui::contract::{Politeness, Show as _, announce};
    use craft::ui::display::{Divider, Text};
    use craft::ui::runtime::pointer;

    let zoom_hint_key = ui.scope_id().with("info-zoom-hint");
    let mods = pointer::mods(ui.ctx());
    let [first, second] = match app.ui.tool {
        _ if !has_document => [None, None],
        crate::state::Tool::Brush if pointer::mods(ui.ctx()).is_none() => {
            let hint = if cfg!(target_os = "macos") {
                tl!("Drag to paint with the foreground color. Shift, Option and Command change the brush options.")
            } else {
                tl!("Drag to paint with the foreground color. Shift, Alt and Ctrl change the brush options.")
            };
            [Some(hint), None]
        }
        crate::state::Tool::Gradient => crate::gradient_ui::tool::info_hint(pointer::mods(ui.ctx())),
        crate::state::Tool::Brush if !mods.shift && crate::canvas::cursor_policy::alt_samples(crate::state::Tool::Brush, mods) && !mods.cmd => {
            [Some(temporary_eyedropper_hint()), None]
        }
        crate::state::Tool::Eyedropper => {
            let on_sampler = app.hover_doc.and_then(|at| crate::analysis::sampler_at(app, at)).is_some();
            let state = &app.canvas_tools.eyedropper;
            // A plain Ctrl press on a colour sampler carries it (#11749); any other Ctrl press is the Move stand-in's.
            let carries = state.carrying_sampler() || (mods == craft::keymap::Mods::CMD && on_sampler);
            if carries {
                [Some(crate::eyedropper_ui::sampler_carry_hint()), None]
            } else if mods.cmd && crate::canvas::tools::takes_command_stand_in(crate::state::Tool::Eyedropper) {
                temporary_move_hint(mods)
            } else {
                [Some(crate::eyedropper_ui::info_hint(mods, on_sampler, state.dragging_sampler())), None]
            }
        }
        crate::state::Tool::PolygonLasso => [Some(polygon_lasso_hint()), None],
        crate::state::Tool::MagneticLasso => {
            let outline_open = app.canvas_tools.selection.magnetic.outline().is_some();
            crate::magnetic_lasso_ui::info_hint(pointer::mods(ui.ctx()), outline_open)
        }
        crate::state::Tool::Zoom => [zoom_hint(app, ui, zoom_hint_key), None],
        crate::state::Tool::Type => type_hint(app),
        _ => [None, None],
    };

    if !ui.is_sizing_pass() {
        let key = ui.scope_id().with("info-tool-hint");
        let previous = ui.ctx().data_mut(|data| {
            if !has_document || app.ui.tool != crate::state::Tool::Zoom {
                data.remove::<Option<&'static str>>(zoom_hint_key);
            }
            let previous = data.get_temp::<Option<&'static str>>(key).flatten();
            data.insert_temp(key, first);
            previous
        });
        if let Some(first) = first.filter(|hint| Some(*hint) != previous) {
            let message = second.map_or_else(|| first.to_owned(), |line| format!("{first} {line}"));
            announce(ui.ctx(), message, Politeness::Polite);
        }
    }

    if let Some(first) = first {
        Divider::horizontal().show(ui);
        Text::new(first).show(ui);
        if let Some(second) = second {
            Text::new(second).show(ui);
        }
    }
}

/// The Polygonal Lasso's one-line hint: a click places a point, and the modifier keys add options.
fn polygon_lasso_hint() -> &'static str {
    if cfg!(target_os = "macos") {
        tl!("Click to place the selection's points; Shift, Option and Command add options.")
    } else {
        tl!("Click to place the selection's points; Shift, Alt and Ctrl add options.")
    }
}

#[cfg(test)]
#[path = "../info_tool_hint_tests.rs"]
mod info_tool_hint_tests;

#[cfg(test)]
#[path = "../info_brush_tool_hint_tests.rs"]
mod info_brush_tool_hint_tests;

#[cfg(test)]
#[path = "../info_panel_polygonal_lasso_hint_tests.rs"]
mod info_panel_polygonal_lasso_hint_tests;

#[cfg(test)]
#[path = "../info_panel_magnetic_lasso_hint_tests.rs"]
mod info_panel_magnetic_lasso_hint_tests;

#[cfg(test)]
#[path = "../info_zoom_tool_hint_tests.rs"]
mod info_zoom_tool_hint_tests;

#[cfg(test)]
#[path = "../info_zoom_hint_limits_tests.rs"]
mod info_zoom_hint_limits_tests;

#[cfg(test)]
#[path = "../info_temporary_hand_hint_tests.rs"]
mod info_temporary_hand_hint_tests;

#[cfg(test)]
#[path = "info_type_hint_tests.rs"]
mod info_type_hint_tests;

/// The Info panel's Color Sampler readouts and the (document, revision, Sample Size, working CMYK) they were
/// composited for.
pub(crate) type SamplerReadouts = ((photocraft_doc::DocId, u64, u32, String), std::sync::Arc<Vec<Value>>);

/// The Color Sampler readouts of the active document, composited once per revision (#4528):
/// adding, moving or deleting a sampler and every pixel edit bump the revision, so between them
/// the Info panel reuses them instead of compositing each point through the stack every frame.
/// They average over the Sample Size shared with the Eyedropper (#11732), which is part of the
/// key, so changing it re-reads every sampler at once.
pub(crate) fn sampler_readouts(app: &mut PhotocraftApp) -> std::sync::Arc<Vec<Value>> {
    let size = app.ui.tool_options.eyedropper.size.pixels();
    let Some(st) = app.session.active() else { return std::sync::Arc::default() };
    // Working-space edits leave document revision unchanged, but must refresh the CMYK cells.
    let working = if st.doc.mode == photocraft_doc::ColorMode::Rgb { app.session.color().settings.working_cmyk.clone() } else { String::new() };
    let key = (st.doc.id, st.revision, size, working);
    if let Some((k, v)) = &app.info_samplers
        && *k == key
    {
        return v.clone();
    }
    let list = app.session.execute("view.colorSamplers.list", json!({"size": size})).ok();
    let v = std::sync::Arc::new(list.as_ref().and_then(|v| v["samplers"].as_array()).cloned().unwrap_or_default());
    app.info_samplers = Some((key, v.clone()));
    v
}

#[cfg(test)]
#[path = "../gradient_info_drag_readout_tests.rs"]
mod gradient_info_drag_readout_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// Composited once per revision: repeated frames share the readouts; adding a sampler or an
    /// edit recomputes them (#4528).
    #[test]
    fn sampler_readouts_are_reused_until_the_document_changes() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 32, "height": 32, "background": "white"})).unwrap();
        app.run("view.colorSamplers.add", json!({"x": 4, "y": 4})).unwrap();
        let a = sampler_readouts(&mut app);
        assert_eq!(a.len(), 1);
        assert_eq!(a[0]["rgb"], json!([255, 255, 255]));
        assert!(std::sync::Arc::ptr_eq(&a, &sampler_readouts(&mut app)), "the next frame reuses them");
        app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
        let b = sampler_readouts(&mut app);
        assert!(!std::sync::Arc::ptr_eq(&a, &b));
        assert_eq!(b[0]["rgb"], json!([255, 0, 0]), "an edit shows");
        app.run("view.colorSamplers.add", json!({"x": 8, "y": 8})).unwrap();
        assert_eq!(sampler_readouts(&mut app).len(), 2, "so does a new sampler");
    }

    /// Hovering the canvas or dragging the Eyedropper updates `hover_doc` and the Info panel's
    /// colour and position readouts; leaving the canvas clears them (#16654).
    #[test]
    fn canvas_hover_and_eyedropper_drag_update_info_readings() {
        use egui::{Event, Modifiers, PointerButton, Pos2, RawInput, Rect, pos2, vec2};

        use crate::canvas::document_display::CanvasHost;
        use crate::state::{Tool, View};

        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        let ctx = app.ctx().clone();
        app.run("file.new", json!({"width": 100, "height": 100, "background": "white"})).unwrap();
        app.run("prefs.set", json!({"path": "unitsAndRulers.rulers", "value": "pixels"})).unwrap();
        app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
        app.session
            .edit("blue half", |doc, active| {
                let id = active.unwrap();
                let surf = doc.layer_mut(id).unwrap().surface_mut().unwrap();
                surf.fill_rect(photocraft_geom::Rect::new(50, 0, 100, 100), &[0.0, 0.0, 1.0, 1.0]);
                Ok(())
            })
            .unwrap();
        // The image layer's task bar (#16482) would cover part of this small canvas.
        app.ui.panels.context_task_bar = false;
        let mut view = View { zoom: 1.0, center: [50.0, 50.0], doc_size: [100, 100], ..Default::default() };
        view.clear_pending();
        let rect = Rect::from_min_size(Pos2::ZERO, vec2(100.0, 100.0));
        let step = |app: &mut PhotocraftApp, events: Vec<Event>| {
            let input = RawInput { screen_rect: Some(rect), events, ..Default::default() };
            let mut out = ctx.run_ui(input, |ui| {
                crate::canvas::canvas_view(app, ui, CanvasHost::main(0), rect, view.clone(), true);
            });
            out.textures_delta.clear();
        };

        // Hover over the red half: Info reports red and (20, 30).
        step(&mut app, vec![Event::PointerMoved(pos2(20.5, 30.5))]);
        let r = readings(&mut app, &[]);
        assert_eq!(r.color.map(|c| c.rgb), Some([255, 0, 0]), "hovered red pixel");
        let pos = r.position.expect("hovered position");
        assert!(pos[0].as_str().starts_with("20") && pos[1].as_str().starts_with("30"), "got {pos:?}");

        // Dragging the Eyedropper into the blue half keeps updating the Info readout.
        app.ui.tool = Tool::Eyedropper;
        step(&mut app, vec![Event::PointerButton { pos: pos2(20.5, 30.5), button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE }]);
        step(&mut app, vec![Event::PointerMoved(pos2(75.5, 40.5))]);
        let r = readings(&mut app, &[]);
        assert_eq!(r.color.map(|c| c.rgb), Some([0, 0, 255]), "dragged blue pixel");
        let pos = r.position.expect("dragged position");
        assert!(pos[0].as_str().starts_with("75") && pos[1].as_str().starts_with("40"), "got {pos:?}");

        // Releasing and leaving the canvas clears the readings.
        step(&mut app, vec![Event::PointerButton { pos: pos2(75.5, 40.5), button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE }]);
        step(&mut app, vec![Event::PointerGone]);
        let r = readings(&mut app, &[]);
        assert_eq!(r.color, None, "cleared after leaving canvas");
        assert_eq!(r.position, None, "position cleared after leaving canvas");
    }
}

#[cfg(test)]
#[path = "info_ruler_tests.rs"]
mod info_ruler_tests;

#[cfg(test)]
#[path = "info_unit_format_tests.rs"]
mod info_unit_format_tests;

#[cfg(test)]
#[path = "info_color_samplers_toggle_tests.rs"]
mod info_color_samplers_toggle_tests;

#[cfg(test)]
#[path = "info_color_picker_hint_tests.rs"]
mod info_color_picker_hint_tests;

#[cfg(test)]
#[path = "info_quick_mask_tests.rs"]
mod info_quick_mask_tests;
