//! Colour sampling at a document point: the Eyedropper's pick, and the composite colour the dialog
//! eyedroppers read.

use craft::color_ui::ui::{SampleSize, SampleSource};
use photocraft_engine::DocState;
use photocraft_engine::channel_cmds::ChannelTarget;
use photocraft_engine::sample_cmds::{SampleLayers, sample_cmyk_at, sample_color_at};
use serde_json::json;

use super::PhotocraftApp;
use crate::state::Tool;

/// The source of an ordinary Eyedropper gesture in an inactive canvas. This is a
/// scoped read target, not document activation (which also changes mask and tool state).
#[derive(Clone, Copy)]
struct InactiveSample {
    document: photocraft_doc::DocId,
    zoom: f64,
}

fn inactive_key() -> egui::Id {
    egui::Id::unique("photocraft.inactive-eyedropper-source")
}

fn inactive_source(app: &PhotocraftApp) -> Option<InactiveSample> {
    app.ctx().data(|data| data.get_temp::<InactiveSample>(inactive_key()))
}

pub(super) fn has_inactive_source(app: &PhotocraftApp) -> bool {
    inactive_source(app).is_some()
}

pub(super) fn plain_eyedropper(app: &PhotocraftApp, ctx: &egui::Context) -> bool {
    let mods = craft::ui::runtime::pointer::mods(ctx);
    app.ui.tool == Tool::Eyedropper
        && !app.dialog_open()
        && !mods.shift
        && !mods.cmd
        && !mods.ctrl
        && !craft::ui::runtime::keys::held(ctx).contains(&craft::keymap::Key::Space)
}

/// An accepted primary press on the image, excluding the pane's title, controls and pasteboard.
pub(super) fn inactive_image_press(app: &PhotocraftApp, idx: usize, canvas: &craft::ui::canvas::CanvasOutput) -> bool {
    use craft::behavior::{PointerButton, PressPhase};
    let start = match canvas.press.phase {
        PressPhase::Down { start, .. } | PressPhase::Release { start, click: true, .. } if start.button == PointerButton::Primary => start,
        _ => return false,
    };
    let Some(view) = canvas.space.as_ref().map(|space| space.view) else { return false };
    let Some(document) = app.session.documents().get(idx) else { return false };
    let point = view.to_doc(start.origin);
    point.x.is_finite() && point.y.is_finite() && document.doc.bounds().contains(point.x.floor() as i32, point.y.floor() as i32)
}

struct InactiveScope {
    context: egui::Context,
    previous: Option<InactiveSample>,
}

impl Drop for InactiveScope {
    fn drop(&mut self) {
        self.context.data_mut(|data| {
            if let Some(previous) = self.previous {
                data.insert_temp(inactive_key(), previous);
            } else {
                data.remove::<InactiveSample>(inactive_key());
            }
        });
    }
}

pub(super) fn in_inactive_document<R>(app: &mut PhotocraftApp, document: photocraft_doc::DocId, zoom: f64, sample: impl FnOnce(&mut PhotocraftApp) -> R) -> R {
    let context = app.ctx().clone();
    let previous = inactive_source(app);
    context.data_mut(|data| data.insert_temp(inactive_key(), InactiveSample { document, zoom }));
    let _scope = InactiveScope { context, previous };
    sample(app)
}

/// Read the inactive canvas through its actual document, layer, and displayed zoom.
fn scoped_pick(app: &PhotocraftApp, target: InactiveSample, at: [f64; 2], size: SampleSize, source: SampleSource) -> Option<([f32; 3], Option<[f32; 4]>)> {
    let state = app.session.documents().iter().find(|state| state.doc.id == target.document)?;
    inactive_pick_from(app, state, at, size.pixels(), source, target.zoom, true)
}

/// Native ink sample and its document-profile RGB stand-in, sharing the RGB sampler's box and source.
pub(crate) fn native_color(app: &PhotocraftApp, at: [f64; 2], size: SampleSize, source: SampleSource) -> Option<([f32; 3], [f32; 4])> {
    native_color_in(app.session.active()?, at, size.pixels(), f64::from(app.current_zoom()), SampleLayers::parse(source.id())?)
}

fn native_color_in(st: &DocState, at: [f64; 2], size: u32, zoom: f64, source: SampleLayers) -> Option<([f32; 3], [f32; 4])> {
    let inks = sample_cmyk_at(&st.doc, st.active_layer, at[0], at[1], size, Some(zoom), source)?;
    let space = photocraft_compose::cmyk_space(&st.doc);
    let rgb = photocraft_color::convert::with_cmyk_space(space.as_ref(), || photocraft_color::convert::cmyk_to_rgb(inks));
    Some((rgb.map(|v| v.clamp(0.0, 1.0)), inks))
}

/// The stored L, a and b of a Lab document under the sample, sharing the RGB sampler's box and source; `None` for
/// other documents, a channel or mask view, and stacks the Lab compositor leaves to the RGB one.
pub(crate) fn native_lab(app: &PhotocraftApp, at: [f64; 2], size: SampleSize, source: SampleSource) -> Option<[f32; 3]> {
    let st = app.session.active()?;
    if st.channel_view.target != ChannelTarget::Composite || st.doc.quick_mask.is_some() || photocraft_engine::mask_view_cmds::current(st).is_some() {
        return None;
    }
    let zoom = f64::from(app.current_zoom());
    photocraft_engine::sample_cmds::sample_lab_at(&st.doc, st.active_layer, at[0], at[1], size.pixels(), Some(zoom), SampleLayers::parse(source.id())?)
}

/// Pixel picks retain inks; mask, alpha and Quick Mask picks remain grayscale.
pub(crate) fn native_pick(app: &PhotocraftApp, at: [f64; 2], size: SampleSize, source: SampleSource) -> Option<([f32; 3], [f32; 4])> {
    if inactive_source(app).is_some() {
        return None;
    }
    if eyedropper_mask_source(app, source).is_some() || super::paint_target(app) != json!("pixels") {
        return None;
    }
    native_color(app, at, size, source)
}

/// Native inks are reusable only in a CMYK target with the same effective conversion profile.
fn same_cmyk_space(source: &photocraft_doc::Document, target: Option<&photocraft_doc::Document>) -> bool {
    let Some(target) = target else { return false };
    if source.mode != photocraft_color::ColorMode::Cmyk || target.mode != photocraft_color::ColorMode::Cmyk {
        return false;
    }
    let profile = |doc: &photocraft_doc::Document| photocraft_compose::cmyk_space(doc).map(|space| space.id);
    profile(source) == profile(target)
}

/// Picks from the inactive document's own layer or channel state without activating its canvas.
pub(crate) fn inactive_pick(app: &PhotocraftApp, idx: usize, at: [f64; 2]) -> Option<([f32; 3], Option<[f32; 4]>)> {
    let st = app.session.documents().get(idx)?;
    let options = app.ui.tool_options.eyedropper;
    let size = options.size.pixels();
    let zoom = app.ui.views.get(idx).map_or(1.0, |view| f64::from(view.zoom));
    inactive_pick_from(app, st, at, size, options.source, zoom, false)
}

fn inactive_pick_from(
    app: &PhotocraftApp,
    st: &DocState,
    at: [f64; 2],
    size: u32,
    source: SampleSource,
    zoom: f64,
    keep_inks_for_rgb: bool,
) -> Option<([f32; 3], Option<[f32; 4]>)> {
    let mask_source = matches!(source, SampleSource::Current | SampleSource::CurrentAndBelow);
    let source = SampleLayers::parse(source.id())?;
    let view = &st.channel_view;
    let shown_mask = view.shown_layer_mask(&st.doc);
    let plane = if view.target == ChannelTarget::Composite
        && let Some(channel) = &st.doc.quick_mask
    {
        Some(&channel.surface)
    } else if mask_source && let Some((mask, _)) = shown_mask {
        Some(&mask.surface)
    } else {
        match view.target {
            ChannelTarget::Alpha(i) => st.doc.channels.get(i).map(|channel| &channel.surface),
            ChannelTarget::LayerMask if mask_source => st.doc.layer(st.active_layer?).and_then(|layer| layer.mask.as_ref()).map(|mask| &mask.surface),
            _ => None,
        }
    };
    if let Some(plane) = plane {
        return sample_gray_plane(plane, st.doc.bounds(), at, size).map(|gray| (gray, None));
    }
    if matches!(view.target, ChannelTarget::Alpha(_) | ChannelTarget::VectorMask) {
        return None;
    }
    let composite = view.target == ChannelTarget::Composite && shown_mask.is_none();
    if composite && let Some((rgb, inks)) = native_color_in(st, at, size, zoom, source) {
        let target = app.session.active().map(|state| state.doc.as_ref());
        let retain_inks = same_cmyk_space(&st.doc, target) || (keep_inks_for_rgb && target.is_some_and(|doc| doc.mode == photocraft_color::ColorMode::Rgb));
        return Some((rgb, retain_inks.then_some(inks)));
    }
    let [r, g, b, a] = sample_color_at(&st.doc, st.active_layer, at[0], at[1], size, Some(zoom), source);
    let rgb = if composite { [r, g, b] } else { [photocraft_color::convert::rgb_to_gray([r, g, b]); 3] };
    (a > 0.0).then_some((rgb, None))
}

/// The colour at document point `at` averaged over `size`, from the layers `source` names
/// (`document.sampleColor`). `None` off the image or over transparency.
pub fn sample_color(app: &mut PhotocraftApp, at: [f64; 2], size: SampleSize, source: SampleSource) -> Option<[f32; 3]> {
    let [x, y] = at;
    if !(x.is_finite() && y.is_finite()) {
        return None;
    }
    // The box depends on the view zoom at 100 % and below, as in Photoshop (#11751).
    let zoom = f64::from(app.current_zoom());
    let v = app.run("document.sampleColor", json!({"x": x, "y": y, "size": size.pixels(), "sampleLayer": source.id(), "zoom": zoom})).ok()?;
    match serde_json::from_value::<Vec<f32>>(v).ok()?[..] {
        [r, g, b, a] if a > 0.0 => Some([r, g, b]),
        _ => None,
    }
}

/// What the Eyedropper picks at document point `at`: the targeted raster mask's value when the mask
/// source applies, else the colour (grey unless the paint target is pixels).
pub fn pick(app: &mut PhotocraftApp, at: [f64; 2], size: SampleSize, source: SampleSource) -> Option<[f32; 3]> {
    if let Some(target) = inactive_source(app) {
        return scoped_pick(app, target, at, size, source).map(|(rgb, _)| rgb);
    }
    if let Some((surface, canvas)) = eyedropper_mask_source(app, source) {
        return sample_gray_plane(surface, canvas, at, size.pixels());
    }
    sample_color(app, at, size, source)
        .map(|rgb| if super::paint_target(app) == json!("pixels") { rgb } else { [photocraft_color::convert::rgb_to_gray(rgb); 3] })
}

/// Whether document point `at` lies off the active document's image, on the pasteboard around it.
pub fn off_image(app: &PhotocraftApp, at: [f64; 2]) -> bool {
    let Some(st) = app.session.active() else { return false };
    let (w, h) = (f64::from(st.doc.size.width), f64::from(st.doc.size.height));
    at.iter().all(|v| v.is_finite()) && !((0.0..w).contains(&at[0]) && (0.0..h).contains(&at[1]))
}

/// Whether the Eyedropper's pick reads the targeted raster mask rather than the image (`pick`).
pub fn samples_mask(app: &PhotocraftApp, source: SampleSource) -> bool {
    eyedropper_mask_source(app, source).is_some()
}

/// The pasteboard's colour as the canvas draws it (#11755): Preferences › Interface's canvas colour, else black in
/// Full Screen Mode and the theme's canvas surface otherwise (`document_display::pasteboard_color`).
pub fn pasteboard_rgb(app: &PhotocraftApp) -> [f32; 3] {
    let color = match crate::prefs_ui::pasteboard_color(app) {
        Some(color) => color,
        None if app.ui.view.hides_chrome() => egui::Color32::BLACK,
        None => app.ui.theme.tokens().canvas,
    };
    [color.r(), color.g(), color.b()].map(|v| f32::from(v) / 255.0)
}

/// Fetch color and optional inks together so an inactive composite is sampled only once.
pub(super) fn eyedropper_pick(app: &mut PhotocraftApp, at: [f64; 2], size: SampleSize, source: SampleSource) -> Option<([f32; 3], Option<[f32; 4]>)> {
    if let Some(target) = inactive_source(app) {
        return scoped_pick(app, target, at, size, source);
    }
    if let Some((rgb, inks)) = native_pick(app, at, size, source) {
        return Some((rgb, Some(inks)));
    }
    pick(app, at, size, source).map(|rgb| (rgb, None))
}

/// What the Eyedropper tool (and a painting tool's ⌥-click) picks at document point `at`: its options
/// bar's Sample Size and Sample (#1649).
pub fn eyedropper_color(app: &mut PhotocraftApp, at: [f64; 2]) -> Option<[f32; 3]> {
    let options = app.ui.tool_options.eyedropper;
    sample_color(app, at, options.size, options.source)
}

/// The active document's composite colour at document point (x, y), averaged over the Eyedropper's
/// Sample Size as Photoshop's dialog eyedroppers (Curves, Color Picker) do. `None` off the image or
/// over transparency.
pub fn composite_color(app: &mut PhotocraftApp, x: f64, y: f64) -> Option<[f32; 3]> {
    let size = app.ui.tool_options.eyedropper.size;
    sample_color(app, [x, y], size, SampleSource::All)
}

/// The Color Picker's Multichannel spot sample: an encoded working Gray tone and its sRGB preview.
pub(crate) fn multichannel_ink_gray(app: &PhotocraftApp, at: [f64; 2], size: SampleSize) -> Option<(f32, [f32; 3])> {
    use craft::cms::{Builtin, TransformOptions, cached};
    use photocraft_doc::ColorMode;
    use photocraft_engine::channel_cmds::ChannelTarget;
    use photocraft_engine::color_cmds::ColorExt;
    use photocraft_engine::sample_cmds::sample_rect_at;

    let state = app.session.active()?;
    let doc = &state.doc;
    if !doc.is_multichannel_inks_only() || doc.quick_mask.is_some() {
        return None;
    }
    let ink = match state.channel_view.target {
        ChannelTarget::Composite => doc.channels.iter().find(|ch| ch.spot.is_some()),
        ChannelTarget::Alpha(index) => doc.channels.get(index).filter(|ch| ch.spot.is_some()),
        _ => None,
    }?;
    let rect = sample_rect_at(at[0], at[1], size.pixels(), Some(f64::from(app.current_zoom())), doc.bounds())?;
    // Spot channels store ink density, with white document tone at zero ink.
    let gray = (1.0 - mean_plane(&ink.surface, rect)?).clamp(0.0, 1.0);
    let profile = app.session.color().working(ColorMode::Grayscale);
    let transform = cached(&profile, Builtin::Srgb.profile(), TransformOptions::default()).ok()?;
    let mut rgb = [0.0; 3];
    transform.eval(&[gray], &mut rgb).ok()?;
    rgb.iter().all(|channel| channel.is_finite()).then_some((gray, rgb.map(|channel| channel.clamp(0.0, 1.0))))
}

/// Only the Eyedropper's Current Layer and Current & Below modes pick the targeted raster mask.
fn eyedropper_mask_source(app: &PhotocraftApp, source: SampleSource) -> Option<(&photocraft_raster::Surface, photocraft_geom::Rect)> {
    use photocraft_engine::{channel_cmds::ChannelTarget, mask_view_cmds};

    if app.ui.tool != Tool::Eyedropper || app.ui.vector_mask_target || !matches!(source, SampleSource::Current | SampleSource::CurrentAndBelow) {
        return None;
    }
    let st = app.session.active()?;
    // Painting can implicitly edit an adjustment's mask even with its content thumbnail selected.
    let targeted = app.ui.mask_target || st.channel_view.target == ChannelTarget::LayerMask || mask_view_cmds::current(st).is_some_and(|v| !v.filter);
    if !targeted || st.doc.quick_mask.is_some() || !app.layer_mask_targeted() {
        return None;
    }
    let mask = st.doc.layer(st.active_layer?)?.mask.as_ref()?;
    Some((&mask.surface, st.doc.bounds()))
}

/// Read the stored grayscale plane, including its sparse default value.
fn sample_gray_plane(surface: &photocraft_raster::Surface, canvas: photocraft_geom::Rect, at: [f64; 2], size: u32) -> Option<[f32; 3]> {
    let rect = photocraft_engine::cmd::sample_cmds::sample_rect(at[0], at[1], size, canvas)?;
    mean_plane(surface, rect).map(|gray| [gray; 3])
}

fn mean_plane(surface: &photocraft_raster::Surface, rect: photocraft_geom::Rect) -> Option<f32> {
    let mut sum = 0.0;
    for y in rect.y0..rect.y1 {
        for x in rect.x0..rect.x1 {
            sum += f64::from(surface.sample_channel(x, y, 0));
        }
    }
    let gray = (sum / (f64::from(rect.width()) * f64::from(rect.height()))) as f32;
    gray.is_finite().then_some(gray)
}

#[cfg(test)]
mod inactive_profile_tests {
    use super::*;
    use photocraft_color::{ColorMode, SampleType};
    use photocraft_doc::Document;
    use photocraft_geom::Size;

    #[test]
    fn native_inks_require_the_active_cmyk_space() {
        let source = Document::new("source", Size::new(1, 1), ColorMode::Cmyk, SampleType::U8);
        let same = Document::new("same", Size::new(1, 1), ColorMode::Cmyk, SampleType::U8);
        let rgb = Document::new("rgb", Size::new(1, 1), ColorMode::Rgb, SampleType::U8);
        let mut tagged = same.clone();
        let params =
            craft::cms::synth::CmykParams { description: "Test Uncoated".into(), tvi: [0.26, 0.26, 0.26, 0.3], grid_a2b: 5, grid_b2a: 9, ..Default::default() };
        tagged.icc_profile = Some(craft::cms::synth::cmyk_profile(&params).unwrap().to_bytes());
        assert!(same_cmyk_space(&source, Some(&same)));
        assert!(!same_cmyk_space(&source, Some(&tagged)));
        assert!(!same_cmyk_space(&source, Some(&rgb)));
        assert!(!same_cmyk_space(&source, None));
        assert!(same_cmyk_space(&tagged, Some(&tagged.clone())));
    }
}

#[cfg(test)]
#[path = "../eyedropper_mask_sample_tests.rs"]
mod eyedropper_mask_sample_tests;
