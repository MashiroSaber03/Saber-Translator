//! Color Sampler points (#1046): numbered colour readings pinned to canvas pixels and listed in
//! the Info panel, so a fixed position can be compared instead of chasing the live pointer.
//!
//! Points are per-document view state ([`crate::DocState::color_samplers`]): they belong to their
//! document, are discarded when it closes, and are not saved to `.pcraft` or PSD. Placing, moving
//! and removing them changes no pixels and adds no History step, so they are not journaled. Each
//! point reads one composite pixel (no averaging); its values match the Info panel's pointer
//! readout (RGB 0–255 and colour-managed CMYK percentages, as in the Color Picker).

use craft_cms::convert::CmykConverter;
use photocraft_doc::Document;
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::{DocState, EngineError, Result, Session};

/// Photoshop's Color Sampler limit: at most 10 points per document.
pub const MAX_SAMPLERS: usize = 10;

/// The refusal `view.colorSamplers.add` gives at [`MAX_SAMPLERS`], so a caller can tell it from
/// other failures.
pub fn limit_message() -> String {
    format!("Color Sampler limit reached: at most {MAX_SAMPLERS} points per document")
}

fn bad(cmd: &str, msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: cmd.into(), msg: msg.into() }
}

fn has_doc(s: &Session) -> std::result::Result<(), String> {
    s.active().map(|_| ()).ok_or_else(|| "no document open".into())
}

/// Colour-managed CMYK, in percent, as the Info panel shows it: the same conversion the Color
/// Picker uses (`photocraft_color::convert::rgb_to_cmyk`: the CMYK profile active on this thread,
/// else the built-in coated CMYK), so both panels agree (#8101). 32-bit samples can lie outside
/// 0..1, so each channel is clamped first (NaN reads as 0), like the RGB readout.
pub fn device_cmyk(r: f32, g: f32, b: f32) -> [i32; 4] {
    let unit = |v: f32| if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
    photocraft_color::convert::rgb_to_cmyk([unit(r), unit(g), unit(b)]).map(|v| (unit(v) * 100.0).round() as i32)
}

/// The same working-CMYK conversion as the Color Picker. Native CMYK samples bypass it.
pub fn working_cmyk(s: &Session) -> CmykConverter {
    use crate::color_cmds::ColorExt;
    CmykConverter::new(s.color().working(photocraft_doc::ColorMode::Cmyk)).ok().unwrap_or_else(|| CmykConverter::coated().clone())
}

/// Only RGB readouts use this converter. Resolving a custom working ICC reads and parses its
/// file even when its transforms are cached, so native CMYK and the other unchanged modes must
/// skip the factory entirely. Keep the factory deferred until the document mode is known.
fn working_for_rgb(s: &Session, converter: impl FnOnce(&Session) -> CmykConverter) -> Option<CmykConverter> {
    (s.active()?.doc.mode == photocraft_doc::ColorMode::Rgb).then(|| converter(s))
}

/// CMYK percentages in an explicitly selected working space, with the readout's channel clamps.
pub fn device_cmyk_in(converter: &CmykConverter, rgb: [f32; 3]) -> [i32; 4] {
    let unit = |v: f32| if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
    converter.from_srgb(rgb.map(unit)).map(|v| (unit(v) * 100.0).round() as i32)
}

/// The Info-panel values for a sample point at document pixel `pos`: composite RGB 0–255 and
/// colour-managed CMYK percentages (the document's CMYK profile when it has one), averaged over
/// the `size` × `size` box of document pixels centred on it (#11732: the Sample Size the Color
/// Sampler shares with the Eyedropper; 1 is Point Sample). The box is in document pixels, so the
/// zoom never changes it. Bitmap and Multichannel documents were not measured, so they keep the
/// Point Sample reading at every size.
pub fn readout(doc: &Document, pos: [f64; 2], size: u32) -> ([i32; 3], [i32; 4]) {
    readout_in(doc, pos, size, None)
}

fn readout_in(doc: &Document, pos: [f64; 2], size: u32, working: Option<&CmykConverter>) -> ([i32; 3], [i32; 4]) {
    use crate::sample_cmds::{SampleLayers, sample_cmyk_at, sample_color};
    use photocraft_color::ColorMode;

    let size = if matches!(doc.mode, ColorMode::Bitmap | ColorMode::Multichannel) { 1 } else { size };

    let rgba = sample_color(doc, None, pos[0], pos[1], size, SampleLayers::All);

    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as i32;

    let cmyk = if doc.mode == ColorMode::Cmyk {
        sample_cmyk_at(doc, None, pos[0], pos[1], size, None, SampleLayers::All)
            .map(|inks| inks.map(|v| (v.clamp(0.0, 1.0) * 100.0).round() as i32))
            .unwrap_or_else(|| {
                photocraft_color::convert::with_cmyk_space(photocraft_compose::cmyk_space(doc).as_ref(), || device_cmyk(rgba[0], rgba[1], rgba[2]))
            })
    } else if let Some(working) = working.filter(|_| doc.mode == ColorMode::Rgb) {
        device_cmyk_in(working, [rgba[0], rgba[1], rgba[2]])
    } else {
        photocraft_color::convert::with_cmyk_space(photocraft_compose::cmyk_space(doc).as_ref(), || device_cmyk(rgba[0], rgba[1], rgba[2]))
    };

    ([q(rgba[0]), q(rgba[1]), q(rgba[2])], cmyk)
}

/// One point as the list command reports it, read with Sample Size `size`.
pub fn point_json(doc: &Document, index: usize, pos: [f64; 2], size: u32) -> Value {
    point_json_in(doc, index, pos, size, None)
}

fn point_json_in(doc: &Document, index: usize, pos: [f64; 2], size: u32, working: Option<&CmykConverter>) -> Value {
    let (rgb, cmyk) = readout_in(doc, pos, size, working);
    json!({"index": index, "number": index + 1, "position": [pos[0], pos[1]], "rgb": rgb, "cmyk": cmyk})
}

fn list_json(doc: &Document, points: &[[f64; 2]], size: u32, working: Option<&CmykConverter>) -> Value {
    json!({
        "max": MAX_SAMPLERS,
        "size": size,
        "samplers": points.iter().enumerate().map(|(i, p)| point_json_in(doc, i, *p, size, working)).collect::<Vec<_>>(),
    })
}

fn coord(cmd: &str, p: &Value, key: &str) -> Result<f64> {
    p.get(key).and_then(Value::as_f64).filter(|v| v.is_finite()).ok_or_else(|| bad(cmd, format!("`{key}` must be a finite number (document pixels)")))
}

/// The centre of the pixel a point at document coordinate `(x, y)` sits on, if it is inside the
/// canvas: the click's fractional position snaps to the middle of the pixel it lands on, so a
/// click anywhere in pixel 199,149 stores 199.5,149.5, as in Photoshop (#11725). The readout
/// floors it back to that pixel.
fn pixel(doc: &Document, x: f64, y: f64) -> Option<[f64; 2]> {
    let (px, py) = (x.floor(), y.floor());
    if px < f64::from(i32::MIN) || px > f64::from(i32::MAX) || py < f64::from(i32::MIN) || py > f64::from(i32::MAX) {
        return None;
    }
    doc.bounds().contains(px as i32, py as i32).then_some([px + 0.5, py + 0.5])
}

fn index_param(cmd: &str, p: &Value) -> Result<usize> {
    p.get("index").and_then(Value::as_u64).and_then(|n| usize::try_from(n).ok()).ok_or_else(|| bad(cmd, "pass `index` (0-based)"))
}

/// Apply a Color Sampler change to the active document: view state, so no history step and no
/// pixels. Bumps the revision (keeping a clean document clean) so UIs refresh.
fn change<R>(s: &mut Session, f: impl FnOnce(&mut DocState) -> Result<R>) -> Result<R> {
    let st = s.active_mut().ok_or(EngineError::NoDocument)?;
    let r = f(st)?;
    let clean = st.saved_revision == st.revision;
    st.revision += 1;
    st.record_unknown_damage();
    if clean {
        st.saved_revision = st.revision;
    }
    st.last_damage = Some(photocraft_geom::Rect::EMPTY);
    st.record_damage();
    Ok(r)
}

fn add(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "view.colorSamplers.add";
    let x = coord(CMD, p, "x")?;
    let y = coord(CMD, p, "y")?;
    let size = crate::sample_cmds::size_param(CMD, p)?;
    let working = working_for_rgb(s, working_cmyk);
    change(s, |st| {
        let pos = pixel(&st.doc, x, y).ok_or_else(|| EngineError::Other("the sample point is outside the canvas".into()))?;
        if st.color_samplers.len() >= MAX_SAMPLERS {
            return Err(EngineError::Other(limit_message()));
        }
        st.color_samplers.push(pos);
        let i = st.color_samplers.len() - 1;
        Ok(json!({"index": i, "count": st.color_samplers.len(), "point": point_json_in(&st.doc, i, pos, size, working.as_ref())}))
    })
}

fn move_point(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "view.colorSamplers.move";
    let i = index_param(CMD, p)?;
    let x = coord(CMD, p, "x")?;
    let y = coord(CMD, p, "y")?;
    let size = crate::sample_cmds::size_param(CMD, p)?;
    let working = working_for_rgb(s, working_cmyk);
    change(s, |st| {
        let n = st.color_samplers.len();
        if i >= n {
            return Err(bad(CMD, format!("no sample point {i} (the document has {n})")));
        }
        let pos = pixel(&st.doc, x, y).ok_or_else(|| EngineError::Other("the sample point is outside the canvas".into()))?;
        st.color_samplers[i] = pos;
        Ok(json!({"index": i, "point": point_json_in(&st.doc, i, pos, size, working.as_ref())}))
    })
}

fn delete(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "view.colorSamplers.delete";
    let i = index_param(CMD, p)?;
    change(s, |st| {
        let n = st.color_samplers.len();
        if i >= n {
            return Err(bad(CMD, format!("no sample point {i} (the document has {n})")));
        }
        st.color_samplers.remove(i);
        Ok(json!({"deleted": 1, "remaining": st.color_samplers.len()}))
    })
}

fn clear(s: &mut Session, _p: &Value) -> Result<Value> {
    change(s, |st| {
        let n = st.color_samplers.len();
        st.color_samplers.clear();
        Ok(json!({"deleted": n, "remaining": 0}))
    })
}

fn list(s: &mut Session, p: &Value) -> Result<Value> {
    let size = crate::sample_cmds::size_param("view.colorSamplers.list", p)?;
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let working = working_for_rgb(s, working_cmyk);
    Ok(list_json(&st.doc, &st.color_samplers, size, working.as_ref()))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            id: "view.colorSamplers.add",
            label: "Add Color Sampler",
            menu: &[],
            shortcut: None,
            params: r##"{"x":f64,"y":f64,"size":1|3|5|11|31|51|101|"point"=1 (the Sample Size the readout averages over, in document pixels)} → the new point {index, number, position, rgb, cmyk}; errors at the 10-point limit or off the canvas"##,
            enabled: has_doc,
            run: add,
            journal: false,
        },
        CommandSpec {
            id: "view.colorSamplers.move",
            label: "Move Color Sampler",
            menu: &[],
            shortcut: None,
            params: r##"{"index":n,"x":f64,"y":f64,"size":1|3|5|11|31|51|101|"point"=1}"##,
            enabled: has_doc,
            run: move_point,
            journal: false,
        },
        CommandSpec {
            id: "view.colorSamplers.delete",
            label: "Delete Color Sampler",
            menu: &[],
            shortcut: None,
            params: r##"{"index":n}"##,
            enabled: has_doc,
            run: delete,
            journal: false,
        },
        CommandSpec {
            id: "view.colorSamplers.clear",
            label: "Clear Color Samplers",
            menu: &[],
            shortcut: None,
            params: "{}",
            enabled: has_doc,
            run: clear,
            journal: false,
        },
        CommandSpec {
            id: "view.colorSamplers.list",
            label: "Color Samplers",
            menu: &[],
            shortcut: None,
            params: r##"{"size":1|3|5|11|31|51|101|"point"=1 (Sample Size: each readout is the size × size average of document pixels around the point)} → {max, size, samplers:[{index, number, position, rgb, cmyk}]}"##,
            enabled: has_doc,
            run: list,
            journal: false,
        },
    ]
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod pixel_centre_tests;

#[cfg(test)]
mod sample_size_tests;

#[cfg(test)]
mod non_rgb_converter_tests;
