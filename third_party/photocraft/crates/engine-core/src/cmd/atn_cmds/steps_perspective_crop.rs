//! Photoshop's string-only Perspective Crop event (#18088).

use super::descriptors::{PCT, PT, PX, desc, get_obj, px};
use super::fields::{Mapped, step};
use super::{D, Descriptor, Value, json};
use crate::perspective_crop_cmds::{CMD, MAX_RESOLUTION, MAX_SIDE};

pub(crate) const CROP_SOURCE: &str = "__atnPerspectiveCrop";
pub(crate) const CROP_EXPORT_CENTER: &str = "__atnPerspectiveCropCenter";
pub(crate) const CROP_MAX_RESOLUTION: f64 = 32_768.0;
const RESOLUTION: [u8; 4] = *b"#Rsl";
const CORNERS: [&str; 4] = ["quadCorner0", "quadCorner1", "quadCorner2", "quadCorner3"];
const MAX_DESCRIPTOR_BYTES: usize = 4096;

fn keys(d: &Descriptor, required: &[&str], optional: &[&str]) -> bool {
    d.name.0.len() <= 128
        && d.items.len() <= required.len() + optional.len()
        && required.iter().all(|k| d.get(k).is_some())
        && d.items.iter().all(|(id, _)| {
            required.iter().chain(optional).any(|k| id.is(k)) && d.items.iter().filter(|(other, _)| other.as_bytes() == id.as_bytes()).count() == 1
        })
}

/// Pixel-valued coordinates, or physical points awaiting a DPI. Percent units on points are
/// recorded as raw pixels. They have no supported meaning on dimensions.
fn length(value: &D, allow_percent: bool) -> Option<(f64, bool)> {
    let (n, relative) = match *value {
        D::Double(n) => (n, false),
        D::UnitFloat { unit: PX, value } => (value, false),
        D::UnitFloat { unit: PCT, value } if allow_percent => (value, false),
        D::UnitFloat { unit: PT, value } => (value, true),
        _ => return None,
    };
    n.is_finite().then_some((n, relative))
}

fn in_pixels(n: f64, relative: bool, dpi: f64) -> Option<f64> {
    let px = if relative {
        if !dpi.is_finite() || dpi <= 0.0 {
            return None;
        }
        n * (dpi / 72.0)
    } else {
        n
    };
    px.is_finite().then_some(px)
}

fn point(d: &Descriptor, key: &str, class: &str, dpi: f64) -> Option<[f64; 2]> {
    let p = get_obj(d, key)?;
    if !p.class_id.is(class) || !keys(p, &["Hrzn", "Vrtc"], &[]) {
        return None;
    }
    let axis = |key| {
        let (n, relative) = length(p.get(key)?, true)?;
        in_pixels(n, relative, dpi)
    };
    Some([axis("Hrzn")?, axis("Vrtc")?])
}

fn parameters(d: &Descriptor, source_dpi: f64) -> Option<Value> {
    if !(d.class_id.is("null") || d.class_id.is("perspectiveCrop")) || !keys(d, &["T   "], &["Wdth", "Hght", "Rslt"]) {
        return None;
    }
    let quad = get_obj(d, "T   ")?;
    if !quad.class_id.is("quadrilateral") || !keys(quad, &["Cntr", CORNERS[0], CORNERS[1], CORNERS[2], CORNERS[3]], &[]) {
        return None;
    }
    let center = point(quad, "Cntr", "Pnt ", source_dpi)?;
    let mut corners = [[0.0; 2]; 4];
    for (xy, key) in corners.iter_mut().zip(CORNERS) {
        *xy = point(quad, key, "Ofst", source_dpi)?;
    }
    let mut p = json!({"corners": corners, "center": center});
    let resolution = match d.get("Rslt") {
        Some(D::UnitFloat { unit: RESOLUTION, value }) | Some(D::Double(value)) if *value == 0.0 => None,
        Some(D::UnitFloat { unit: RESOLUTION, value }) | Some(D::Double(value)) if value.is_finite() && *value >= 1.0 => Some(value.min(CROP_MAX_RESOLUTION)),
        None => None,
        _ => return None,
    };
    if let Some(dpi) = resolution {
        p["resolution"] = json!(dpi);
    }
    for (param, key) in [("width", "Wdth"), ("height", "Hght")] {
        if let Some(value) = d.get(key) {
            let (n, relative) = length(value, false)?;
            if relative && resolution.is_none() {
                return None;
            }
            if n != 0.0 {
                let size = if n < 0.0 { 1.0 } else { in_pixels(n, relative, resolution.unwrap_or_default())?.round().max(1.0) };
                p[param] = json!(size);
            }
        }
    }
    Some(p)
}

pub(super) fn from(d: &Descriptor) -> Mapped {
    // Validate the recorded shape before keeping it. 72 dpi is a neutral factor for the validity
    // check; the actual document's DPI is read only at playback.
    let mapped = || {
        parameters(d, 72.0)?;
        let bytes = d.to_bytes();
        (bytes.len() <= MAX_DESCRIPTOR_BYTES).then(|| json!({(CROP_SOURCE): crate::paint::tile::b64_encode(&bytes)}))
    };
    mapped().map_or(Mapped::Unsupported { harmless: false }, |p| step(CMD, p))
}

fn source(p: &Value) -> Option<Descriptor> {
    if p.as_object()?.len() != 1 {
        return None;
    }
    let b64 = p.get(CROP_SOURCE)?.as_str().filter(|v| v.len() <= MAX_DESCRIPTOR_BYTES * 2)?;
    let bytes = crate::paint::tile::b64_decode(b64)?;
    if bytes.len() > MAX_DESCRIPTOR_BYTES {
        return None;
    }
    Descriptor::from_bytes(&bytes).ok()
}

pub(crate) fn crop_playback_params(p: &Value, source_dpi: f64) -> Option<Value> {
    parameters(&source(p)?, source_dpi)
}

pub(super) fn to(_: &str, p: &Value) -> Option<Descriptor> {
    if p.get(CROP_SOURCE).is_some() {
        let d = source(p)?;
        parameters(&d, 72.0)?;
        return Some(d);
    }
    if !p.as_object()?.keys().all(|k| ["corners", "center", "width", "height", "resolution", "interpolation", CROP_EXPORT_CENTER].contains(&k.as_str()))
        || p.get("interpolation").is_some_and(|v| !v.is_null() && v.as_str() != Some("bicubic"))
    {
        return None;
    }
    let point = |class, [x, y]: [f64; 2]| D::Descriptor(desc(class).with("Hrzn", px(x)).with("Vrtc", px(y)));
    let center = serde_json::from_value(p.get("center").filter(|v| !v.is_null()).or_else(|| p.get(CROP_EXPORT_CENTER))?.clone()).ok()?;
    let corners: [[f64; 2]; 4] = serde_json::from_value(p.get("corners")?.clone()).ok()?;
    let mut quad = desc("quadrilateral").with("Cntr", point("Pnt ", center));
    for (key, xy) in CORNERS.into_iter().zip(corners) {
        quad = quad.with(key, point("Ofst", xy));
    }
    let mut d = desc("null").with("T   ", D::Descriptor(quad));
    for (param, key) in [("width", "Wdth"), ("height", "Hght")] {
        if let Some(v) = p.get(param).filter(|v| !v.is_null()) {
            let n = v.as_f64().filter(|n| (1.0..=f64::from(MAX_SIDE)).contains(&n.round()))?;
            d = d.with(key, px(n));
        }
    }
    if let Some(v) = p.get("resolution").filter(|v| !v.is_null()) {
        let n = v.as_f64().filter(|n| (1.0..=MAX_RESOLUTION).contains(n))?;
        d = d.with("Rslt", D::UnitFloat { unit: RESOLUTION, value: n });
    }
    Some(d)
}
