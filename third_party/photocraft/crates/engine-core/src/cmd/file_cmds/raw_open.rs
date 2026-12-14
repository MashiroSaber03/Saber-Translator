//! Noninteractive RAW opening for Batch, using the same developer and workflow as Camera Raw.

use photocraft_algo::camera_raw::CameraRaw;
use photocraft_io::{ImportResult, raw::RawTuning};

use super::{EngineError, Result, Session, Value, json};
use crate::prefs::RawColorSpace;

/// The prior settings of a sidecar, and its crop (in the raw's stored orientation).
type Prior = (CameraRaw, Option<photocraft_io::camera_raw_xmp::Crop>);

/// Read only a bounded regular XMP file. No ambient sidecar reads are granted to gated sessions.
#[cfg(not(target_arch = "wasm32"))]
fn prior_settings(path: Option<&str>) -> Result<Option<Prior>> {
    use std::io::Read;
    let Some(path) = path else { return Ok(None) };
    let sidecar = match path.rsplit_once('.') {
        Some((stem, ext)) if !ext.contains(['/', '\\']) => format!("{stem}.xmp"),
        _ => format!("{path}.xmp"),
    };
    let meta = match std::fs::metadata(&sidecar) {
        Ok(meta) => meta,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(EngineError::Other(format!("{sidecar}: {error}"))),
    };
    let cap = photocraft_io::camera_raw_xmp::MAX_XMP_BYTES;
    if !meta.is_file() || meta.len() > cap as u64 {
        return Err(EngineError::Other(format!("{sidecar}: RAW settings must be a regular file of at most {cap} bytes")));
    }
    let file = std::fs::File::open(&sidecar).map_err(|error| EngineError::Other(format!("{sidecar}: {error}")))?;
    let mut bytes = Vec::new();
    file.take(cap as u64 + 1).read_to_end(&mut bytes).map_err(|error| EngineError::Other(format!("{sidecar}: {error}")))?;
    let mut settings = CameraRaw::default();
    let report = photocraft_io::camera_raw_xmp::load(&mut settings, &bytes).map_err(|error| EngineError::Other(format!("{sidecar}: {error}")))?;
    if !report.ignored.is_empty() {
        return Err(EngineError::Other(format!("{sidecar}: unsupported prior RAW settings: {}", report.ignored.join(", "))));
    }
    Ok(Some((settings, report.crop)))
}

#[cfg(target_arch = "wasm32")]
fn prior_settings(path: Option<&str>) -> Result<Option<Prior>> {
    if path.is_some() { Err(EngineError::Other("cannot read RAW sidecars on the web".into())) } else { Ok(None) }
}

/// Sample the existing content at the Camera Raw histogram spacing, without a full proxy image.
fn auto_sample(surface: &photocraft_raster::Surface) -> Vec<[f32; 4]> {
    let area = surface.content_bounds();
    let (w, h) = (area.x1.saturating_sub(area.x0).max(0) as usize, area.y1.saturating_sub(area.y0).max(0) as usize);
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let k = w.max(h).div_ceil(512).max(1);
    let mut out = Vec::with_capacity(w.div_ceil(k) * h.div_ceil(k));
    let mut row = vec![[0.0; 4]; w];
    for y in (0..h).step_by(k) {
        let yy = area.y0.saturating_add(y as i32);
        surface.read_rgba_into(photocraft_geom::Rect::new(area.x0, yy, area.x1, yy.saturating_add(1)), &mut row);
        out.extend(row.iter().step_by(k).copied());
    }
    out
}

/// Develop representable prior settings at the sensor stage, retaining only the remaining RGB work.
pub(super) fn prepare(
    s: &Session,
    name: &str,
    shown: &str,
    as_ext: Option<&str>,
    path: Option<&str>,
    bytes: &[u8],
) -> Result<Option<(ImportResult, CameraRaw)>> {
    // An error names the file as chosen and, for Open As, the format asked for, like the other Open As path.
    let fail = |error: photocraft_io::IoError| match as_ext {
        Some(ext) => crate::error::io_open_as_error(shown, ext, error),
        None => crate::error::io_open_error(shown, error),
    };
    let Some(defaults) = &s.batch_raw_open else { return Ok(None) };
    if !photocraft_io::raw::is_raw(bytes) {
        return Ok(None);
    }
    if s.authorize.is_some() || crate::jobs::authorization_installed() {
        return Err(EngineError::Other("RAW sidecar opening requires a trusted session; no implicit read capability is available".into()));
    }
    let prior = if defaults.ignore_xmp_sidecars { None } else { prior_settings(path)? };
    let crop = prior.as_ref().and_then(|(_, crop)| *crop);
    let prior = prior.map(|(settings, _)| settings);
    let mut settings = prior.clone().unwrap_or_default();
    let opts = crate::jobs::import_options(s.prefs());
    let mut imported = photocraft_io::import_with_options(name, bytes, &opts).map_err(fail)?;
    if imported.preview_only || !imported.warnings.iter().any(|warning| warning.contains(photocraft_io::raw::DEVELOPED_NOTE)) {
        return Err(match as_ext {
            Some(ext) => crate::error::open_as_failure(shown, ext, "complete RAW development is required"),
            None => EngineError::Other(format!("{shown}: complete RAW development is required")),
        });
    }
    if prior.is_none() && defaults.apply_auto_tone {
        let surface = imported.document.layers.iter().find_map(|layer| layer.surface()).ok_or(EngineError::NoDocument)?;
        photocraft_algo::camera_raw::auto_tone(&auto_sample(surface), &mut settings);
    }
    let tuning = RawTuning {
        temperature: settings.temperature,
        tint: settings.tint,
        exposure: settings.exposure,
        demosaic: defaults.demosaic.method(),
        shadows: settings.shadows,
        highlights: settings.highlights,
        clarity: settings.clarity,
        texture: settings.texture,
        dehaze: settings.dehaze,
        // The sidecar's crop, as the interactive open applies it: before the Camera Raw step.
        crop,
    };
    if tuning != (RawTuning { demosaic: opts.demosaic, ..Default::default() }) {
        super::open::raw_defaults(s, &imported.warnings, &mut imported.document);
        let (mut developed, wb) = photocraft_io::raw::import_raw_tuned(name, bytes, &tuning).map_err(fail)?;
        developed.document.resolution_dpi = imported.document.resolution_dpi;
        imported = developed;
        settings.exposure = 0.0;
        settings.shadows = 0.0;
        settings.highlights = 0.0;
        settings.clarity = 0.0;
        settings.texture = 0.0;
        settings.dehaze = 0.0;
        if wb {
            settings.temperature = 0.0;
            settings.tint = 0.0;
        }
    }
    defaults.apply_output_sharpening(&mut settings);
    Ok(Some((imported, settings)))
}

/// A saved installed RAW profile could not be used. Both open paths use the factory space.
pub const RAW_PROFILE_FALLBACK: &str = "The saved RAW color profile is unavailable. The image opened in Display P3.";

fn convert_profile(s: &mut Session, profile: &str) -> Result<()> {
    s.execute("edit.convertToProfile", json!({"profile": profile, "intent": "relative"})).map(|_| ())
}

/// Apply the RAW default through the ordinary conversion command. A disappeared, unreadable or
/// unsupported installed profile falls back to the factory space, with a notice for the caller.
pub fn apply_raw_color_space(s: &mut Session, space: &RawColorSpace) -> Result<Option<&'static str>> {
    if *space == RawColorSpace::ProPhoto {
        return Ok(None);
    }
    if let RawColorSpace::Installed(path) = space {
        // Use the installed RGB destination list, never a free-form preference path. A gated
        // session does not acquire native profile reads through a saved preference.
        let available =
            s.authorize.is_none() && !crate::jobs::authorization_installed() && RawColorSpace::installed_rgb().iter().any(|profile| &profile.path == path);
        if available && convert_profile(s, path).is_ok() {
            return Ok(None);
        }
        convert_profile(s, RawColorSpace::default().profile_id())?;
        return Ok(Some(RAW_PROFILE_FALLBACK));
    }
    convert_profile(s, space.profile_id())?;
    Ok(None)
}

/// Finish the same RGB filter and workflow conversions used by interactive Camera Raw opening.
pub(super) fn finish(s: &mut Session, settings: CameraRaw) -> Result<Option<&'static str>> {
    let defaults = s.batch_raw_open.clone().ok_or_else(|| EngineError::Other("RAW opening settings are missing".into()))?;
    let full = serde_json::to_value(&settings).map_err(|error| EngineError::Other(error.to_string()))?;
    let empty = serde_json::to_value(CameraRaw::default()).map_err(|error| EngineError::Other(error.to_string()))?;
    let mut params = serde_json::Map::new();
    if let (Some(full), Some(empty)) = (full.as_object(), empty.as_object()) {
        for (key, value) in full {
            if key != "pixelScale" && empty.get(key) != Some(value) {
                params.insert(key.clone(), value.clone());
            }
        }
    }
    if !params.is_empty() {
        s.execute("filter.cameraRaw", Value::Object(params))?;
    }
    let notice = apply_raw_color_space(s, &defaults.color_space)?;
    if defaults.bit_depth == crate::prefs::RawDepth::Eight {
        s.execute("image.mode.bits8", json!({}))?;
    }
    if defaults.open_as_smart_object {
        s.execute("layer.smartObjects.convertToSmartObject", json!({}))?;
    }
    Ok(notice)
}

#[cfg(test)]
#[path = "raw_defaults_sharpen_tests.rs"]
mod raw_defaults_sharpen_tests;

#[cfg(test)]
#[path = "raw_defaults_spaces_tests.rs"]
mod raw_defaults_spaces_tests;
