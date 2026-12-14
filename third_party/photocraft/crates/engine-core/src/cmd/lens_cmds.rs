//! Filter › Lens Correction, Filter › Adaptive Wide Angle, Filter › Camera Raw Filter and
//! File › Automate › Lens Correction (the batch twin).
//!
//! The three filters act on the active pixel layer (inside the selection) or, on a smart
//! object, record a smart filter whose params are fully resolved (EXIF-derived values are
//! written into them), so re-rendering is deterministic. Algorithms: [`photocraft_algo::lens`],
//! [`photocraft_algo::wideangle`], [`photocraft_algo::camera_raw`].

use photocraft_algo::camera_raw::{self, CameraRaw};
use photocraft_algo::exif;
use photocraft_algo::lens::{self, EdgeMode, LensCorrection};
use photocraft_algo::transform::Interp;
use photocraft_algo::wideangle::{self, WideAngle};
use photocraft_color::{ColorMode, SampleType};
use photocraft_doc::{Document, Layer, LayerContent, LayerId, SmartFilter};
use photocraft_geom::Rect;
use photocraft_raster::{Surface, from_rgba_into};
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::photo_cmds::Stopwatch;
use crate::{EngineError, Result, Session};

pub const LENS: &str = "filter.lensCorrection";
pub const WIDE: &str = "filter.adaptiveWideAngle";
pub const RAW: &str = "filter.cameraRaw";
pub const LENS_BATCH: &str = "file.automate.lensCorrection";

fn bad(cmd: &str, msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: cmd.into(), msg: msg.into() }
}

fn num(p: &Value, k: &str, d: f64) -> f64 {
    p.get(k).and_then(Value::as_f64).filter(|v| v.is_finite()).unwrap_or(d)
}

fn flag(p: &Value, k: &str, d: bool) -> bool {
    p.get(k).and_then(Value::as_bool).unwrap_or(d)
}

// ---------- params ----------

/// Lens Correction settings from params; `exif` resolves `"profile":"auto"`.
pub fn lens_params(cmd: &str, p: &Value, frame: Rect, info: Option<&exif::CameraInfo>) -> Result<LensCorrection> {
    lens_params_with_profile(cmd, p, frame, info, None)
}

fn lens_params_with_profile(
    cmd: &str,
    p: &Value,
    frame: Rect,
    info: Option<&exif::CameraInfo>,
    resolved: Option<&lens::LensProfile>,
) -> Result<LensCorrection> {
    let mut lc = LensCorrection {
        correct_distortion: flag(p, "correctDistortion", true),
        correct_vignette: flag(p, "correctVignette", true),
        correct_ca: flag(p, "correctCA", true),
        distortion: num(p, "distortion", 0.0).clamp(-100.0, 100.0),
        red_cyan: num(p, "redCyan", 0.0).clamp(-100.0, 100.0),
        blue_yellow: num(p, "blueYellow", 0.0).clamp(-100.0, 100.0),
        vignette_amount: num(p, "vignetteAmount", 0.0).clamp(-100.0, 100.0),
        vignette_midpoint: num(p, "vignetteMidpoint", 50.0).clamp(0.0, 100.0),
        vertical: num(p, "vertical", 0.0).clamp(-100.0, 100.0),
        horizontal: num(p, "horizontal", 0.0).clamp(-100.0, 100.0),
        angle: num(p, "angle", 0.0),
        scale: num(p, "scale", 100.0).clamp(50.0, 150.0),
        ..Default::default()
    };
    lc.edge = match p.get("edge").and_then(Value::as_str).unwrap_or("transparency") {
        "transparency" => EdgeMode::Transparency,
        "edgeExtension" | "extension" => EdgeMode::Extension,
        "black" => EdgeMode::Color([0.0, 0.0, 0.0, 1.0]),
        "white" => EdgeMode::Color([1.0, 1.0, 1.0, 1.0]),
        "background" | "color" => EdgeMode::Color(crate::commands::color_param(cmd, p, "edgeColor", [0.0, 0.0, 0.0, 1.0])?),
        other => return Err(bad(cmd, format!("unknown edge `{other}` (transparency|edgeExtension|black|white|color)"))),
    };
    lc.profile = match resolved {
        Some(profile) => Some(profile.clone()),
        None => lens_profile(cmd, p, info)?,
    };
    if let Some(Value::Array(line)) = p.get("straighten") {
        let pt = |v: &Value| -> Option<[f64; 2]> { Some([v.get(0)?.as_f64()?, v.get(1)?.as_f64()?]) };
        let (Some(a), Some(b)) = (line.first().and_then(pt), line.get(1).and_then(pt)) else {
            return Err(bad(cmd, "`straighten` is [[x0,y0],[x1,y1]]"));
        };
        lc.angle += lens::straighten_angle(a, b);
    }
    if flag(p, "autoScale", false) {
        lc.scale = lens::auto_scale(&lc, frame);
    }
    Ok(lc)
}

/// Resolve a user profile once. Smart filters store the parsed calibration, so replay never
/// depends on a profile file still existing or having the same contents.
fn lens_profile(cmd: &str, p: &Value, info: Option<&exif::CameraInfo>) -> Result<Option<lens::LensProfile>> {
    // Underscore keys are private saved-filter data, admitted by the engine bookkeeping contract.
    if let Some(value) = p.get("_lcpProfile") {
        if value.get("name").and_then(Value::as_str).is_some_and(|name| name.len() > photocraft_algo::lcp::MAX_BYTES) {
            return Err(bad(cmd, "lens profile name is too large"));
        }
        let profile: photocraft_algo::lcp::Profile =
            serde::Deserialize::deserialize(value).map_err(|e| bad(cmd, format!("invalid resolved lens profile: {e}")))?;
        profile.validate().map_err(|e| bad(cmd, e))?;
        return Ok(Some(lens::LensProfile { name: profile.name.clone(), lcp: Some(profile), ..Default::default() }));
    }
    if p.get("matchBestProfile").and_then(Value::as_bool) == Some(true) {
        return Ok(profile_focal(cmd, &json!({"profile": "auto"}), info)?.map(lens::generic_profile));
    }
    if let Some(value) = p.get("matchBestProfile")
        && !value.is_boolean()
    {
        return Err(bad(cmd, "matchBestProfile must be a boolean"));
    }
    let path = p.get("profilePath").map(|v| v.as_str().ok_or_else(|| bad(cmd, "profilePath must be a string"))).transpose()?;
    let xml = p.get("profileXml").filter(|v| !v.is_null()).map(|v| v.as_str().ok_or_else(|| bad(cmd, "profileXml must be a string"))).transpose()?;
    let bytes = if let Some(xml) = xml {
        if xml.len() > photocraft_algo::lcp::MAX_BYTES {
            return Err(bad(cmd, "lens profile is too large"));
        }
        Some(xml.as_bytes().to_vec())
    } else if let Some(path) = path.filter(|path| !path.is_empty()) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            Some(
                crate::allocation::read_file_within(path, photocraft_algo::lcp::MAX_BYTES as u64)
                    .map_err(|e| bad(cmd, format!("cannot read lens profile: {e}")))?,
            )
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = path;
            return Err(bad(cmd, "profile paths are unavailable on the web; supply profileXml"));
        }
    } else {
        None
    };
    if let Some(bytes) = bytes {
        let profile = photocraft_algo::lcp::parse(&bytes).map_err(|e| bad(cmd, e))?;
        return Ok(Some(lens::LensProfile { name: profile.name.clone(), lcp: Some(profile), ..Default::default() }));
    }
    if p.get("matchBestProfile").and_then(Value::as_bool) == Some(false) {
        return Err(bad(cmd, "choose an LCP profile file"));
    }
    Ok(profile_focal(cmd, p, info)?.map(lens::generic_profile))
}

/// Merge a Smart Filter edit before rendering, resolving only a changed profile source. Authorize
/// the merged request before any path read, then retain the new calibration for deterministic replay.
pub(crate) fn edited_lens_params(s: &Session, previous: &Value, patch: &Value, replace: bool) -> Result<Value> {
    // Replacement starts empty, but mode comparisons still need the real previous selectors.
    let mut params = if replace { json!({}) } else { previous.clone() };
    match (&mut params, patch) {
        (Value::Object(old), Value::Object(new)) => old.extend(new.clone()),
        (slot, value) => *slot = value.clone(),
    }
    let new_source = ["profilePath", "profileXml"].iter().any(|key| patch.get(*key).is_some());
    let new_mode = [("matchBestProfile", json!(false)), ("profile", json!("none"))]
        .iter()
        .any(|(key, default)| patch.get(*key).is_some_and(|value| patch.get("_lcpProfile").is_none() || previous.get(*key).unwrap_or(default) != value));
    if new_source || new_mode {
        if let Value::Object(map) = &mut params {
            map.remove("_lcpProfile");
            if patch.get("profilePath").is_some() && patch.get("profileXml").is_none() {
                map.remove("profileXml");
            }
        }
        if let Some(gate) = s.authorize {
            gate(LENS, &params)?;
        }
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        let info = camera_info(doc);
        let lc = lens_params(LENS, &params, doc.bounds(), info.as_ref())?;
        let focal = if lc.profile.as_ref().is_some_and(|profile| profile.lcp.is_some()) { None } else { profile_focal(LENS, &params, info.as_ref())? };
        params = resolved_lens_params(&params, &lc, focal);
    }
    Ok(params)
}

/// Only actual LCP calibrations are shared across a batch; generic auto selection needs each
/// scratch document's own EXIF, even when empty/null manual-source fields are present.
fn batch_lcp_profile(params: &Value) -> Result<Option<lens::LensProfile>> {
    if params.get("matchBestProfile").and_then(Value::as_bool) == Some(true) {
        return Ok(None);
    }
    Ok(lens_profile(LENS_BATCH, params, None)?.filter(|profile| profile.lcp.is_some()))
}

/// The 35 mm-equivalent focal length of the generic profile the params ask for (`None`: no profile).
fn profile_focal(cmd: &str, p: &Value, info: Option<&exif::CameraInfo>) -> Result<Option<f64>> {
    let focal = num(p, "focalLength", 0.0);
    let kind =
        if p.get("matchBestProfile").and_then(Value::as_bool) == Some(true) { "auto" } else { p.get("profile").and_then(Value::as_str).unwrap_or("none") };
    Ok(match kind {
        "none" | "" => None,
        "generic" => Some(if focal > 0.0 { focal } else { 50.0 }),
        "auto" => info.and_then(|i| i.focal_length_35mm.or(i.focal_length)).or((focal > 0.0).then_some(focal)),
        other => return Err(bad(cmd, format!("unknown profile `{other}` (none|auto|generic)"))),
    })
}

/// Writes the resolved profile (its exact focal length, not the rounded one in its name) /
/// angle / scale back into the params (for smart filters).
fn resolved_lens_params(p: &Value, lc: &LensCorrection, focal: Option<f64>) -> Value {
    let mut q = p.clone();
    if let Value::Object(m) = &mut q {
        m.remove("profilePath");
        m.remove("profileXml");
        m.remove("matchBestProfile");
        if let Some(profile) = lc.profile.as_ref().and_then(|profile| profile.lcp.as_ref()) {
            m.insert("_lcpProfile".into(), json!(profile));
        }
        m.remove("straighten");
        m.remove("autoScale");
        m.remove("layer");
        m.insert("angle".into(), json!(lc.angle));
        m.insert("scale".into(), json!(lc.scale));
        match lc.profile.as_ref().and(focal) {
            Some(f) => {
                m.insert("profile".into(), json!("generic"));
                m.insert("focalLength".into(), json!(f));
            }
            None => {
                m.insert("profile".into(), json!("none"));
            }
        }
    }
    q
}

/// Adaptive Wide Angle settings; a zero focal length is taken from EXIF when present.
pub fn wide_params(cmd: &str, p: &Value, info: Option<&exif::CameraInfo>) -> Result<WideAngle> {
    let mut wa: WideAngle = serde_json::from_value(p.clone())
        .map_err(|e| bad(cmd, format!("bad params: {e} (constraints: [{{\"a\":[x,y],\"b\":[x,y],\"orientation\":\"free|horizontal|vertical\"}}])")))?;
    if wa.constraints.iter().any(|c| c.a.iter().chain(&c.b).any(|v| !v.is_finite())) {
        return Err(bad(cmd, "constraint points must be finite"));
    }
    wa.scale = wa.scale.clamp(50.0, 150.0);
    wa.crop_factor = wa.crop_factor.clamp(0.1, 10.0);
    if wa.focal_length <= 0.0
        && let Some(i) = info
    {
        if let Some(f) = i.focal_length {
            wa.focal_length = f;
            if let Some(f35) = i.focal_length_35mm {
                wa.crop_factor = (f35 / f).clamp(0.1, 10.0);
            }
        } else if let Some(f35) = i.focal_length_35mm {
            wa.focal_length = f35;
            wa.crop_factor = 1.0;
        }
    }
    Ok(wa)
}

/// Camera Raw settings (ACR names in camelCase).
pub fn raw_params(cmd: &str, p: &Value) -> Result<CameraRaw> {
    let mut q = p.clone();
    if let Value::Object(m) = &mut q {
        m.remove("layer");
    }
    let mut cr: CameraRaw = serde_json::from_value(q).map_err(|e| bad(cmd, format!("bad params: {e}")))?;
    // The noise stages turn these straight into a guided-filter radius and a
    // blur sigma, so an out-of-range value means unbounded work. Clamp to the
    // documented 0..100 (part of #707).
    cr.noise_luminance = cr.noise_luminance.clamp(0.0, 100.0);
    cr.noise_luminance_detail = cr.noise_luminance_detail.clamp(0.0, 100.0);
    cr.noise_color = cr.noise_color.clamp(0.0, 100.0);
    cr.noise_color_detail = cr.noise_color_detail.clamp(0.0, 100.0);
    // The legacy detail stage uses this value to set the bounds of a clamp.
    cr.sharpen_detail = cr.sharpen_detail.clamp(0.0, 100.0);
    // `exposure` becomes `2^exposure`, which overflows f32 to infinity from 128 up (and then
    // writes inf/NaN into 32-bit layers). Clamp to the documented -5..5.
    cr.exposure = cr.exposure.clamp(-5.0, 5.0);
    Ok(cr)
}

// ---------- pixels ----------

/// Largest area Camera Raw develops in one pass. The pipeline holds the whole region as RGBA
/// f32 plus the source and result planes (≥ 48 bytes per pixel), so beyond this a document
/// is refused with an error rather than attempted (#962).
pub const MAX_RAW_PIXELS: u64 = 400_000_000;

/// The number of pixels in `area` if Camera Raw can develop it in one pass.
fn raw_pixels(area: Rect) -> Option<usize> {
    let n = u64::from(area.width()) * u64::from(area.height());
    (n <= MAX_RAW_PIXELS).then(|| usize::try_from(n).ok()).flatten()
}

fn rgba_region(surf: &Surface, area: Rect, len: usize) -> Vec<[f32; 4]> {
    let mut v = vec![[0.0f32; 4]; len];
    surf.read_rgba_into(area, &mut v);
    v
}

/// Camera Raw on a surface over `area` (RGB / Gray via RGBA, at the surface's depth).
///
/// An area above [`MAX_RAW_PIXELS`] is returned unchanged: the command rejects it with an
/// error first, and this keeps the preview and Smart Filter paths from overflowing.
pub fn camera_raw_surface(surf: &Surface, area: Rect, p: &CameraRaw, inputs: &camera_raw::DevelopInputs) -> Surface {
    camera_raw_surface_until(surf, area, p, inputs, &|| false).unwrap_or_else(|| surf.clone())
}

/// [`camera_raw_surface`], asking `stop` between the develop's stages: `None` when it ended early (a preview whose
/// settings are no longer wanted).
pub fn camera_raw_surface_until(surf: &Surface, area: Rect, p: &CameraRaw, inputs: &camera_raw::DevelopInputs, stop: &dyn Fn() -> bool) -> Option<Surface> {
    let area = area.intersect(&surf.content_bounds().union(&area));
    if area.is_empty() || p.is_identity() {
        return Some(surf.clone());
    }
    let Some(len) = raw_pixels(area) else { return Some(surf.clone()) };
    let fmt = surf.format();
    let (w, h) = (area.width() as usize, area.height() as usize);
    let mut px = rgba_region(surf, area, len);
    if !camera_raw::develop_until(&mut px, w, h, p, inputs, fmt.sample == SampleType::F32, stop) {
        return None;
    }
    let n = fmt.channels();
    let orig = surf.read_region(area);
    let mut data = vec![0.0f32; w * h * n];
    for (i, (q, o)) in px.iter().zip(data.chunks_exact_mut(n)).enumerate() {
        from_rgba_into(&fmt, *q, o);
        if fmt.alpha {
            // Alpha is untouched.
            o[n - 1] = orig[i * n + n - 1];
        }
    }
    let mut out = surf.clone();
    out.write_region(area, &data);
    out.prune();
    Some(out)
}

/// What [`camera_raw_region_until`] made.
pub enum RegionDevelop {
    /// The surface with the part developed.
    Done(Surface),
    /// `stop` ended it.
    Stopped,
    /// The part can't be developed on its own (the settings need the frame's measurements and none were given, or
    /// the part lies outside the frame); the caller develops the whole frame.
    Unsupported,
}

/// `part` of `frame` as the develop's region of that frame; `None` when it is empty or leaves the frame.
fn develop_region(frame: Rect, part: Rect) -> Option<camera_raw::DevelopRegion> {
    if part.is_empty() || !frame.contains_rect(&part) {
        return None;
    }
    let at = |v: i32, from: i32| usize::try_from(i64::from(v) - i64::from(from)).ok();
    Some(camera_raw::DevelopRegion {
        frame_size: [frame.width() as usize, frame.height() as usize],
        origin: [at(part.x0, frame.x0)?, at(part.y0, frame.y0)?],
        size: [part.width() as usize, part.height() as usize],
    })
}

/// The develop's output and input regions for `part` of `frame`, and the input as document pixels: `None` when the part
/// can't be developed on its own (see [`camera_raw_region_until`]).
fn region_read(
    frame: Rect,
    part: Rect,
    p: &CameraRaw,
    inputs: &camera_raw::DevelopInputs,
    prepared: Option<&camera_raw::PreparedRegion>,
) -> Option<(camera_raw::DevelopRegion, camera_raw::DevelopRegion, Rect)> {
    let output = develop_region(frame, part)?;
    let input = match prepared {
        Some(prepared) => prepared.required_input(output),
        None if camera_raw::region_needs_frame(p) => None,
        None => camera_raw::region_input(output, p, inputs),
    }?;
    // The region's offsets are within the frame, so they fit its i32 corners.
    let read = Rect::new(
        frame.x0 + input.origin[0] as i32,
        frame.y0 + input.origin[1] as i32,
        frame.x0 + (input.origin[0] + input.size[0]) as i32,
        frame.y0 + (input.origin[1] + input.size[1]) as i32,
    );
    read.contains_rect(&part).then_some((output, input, read))
}

/// The pixels [`camera_raw_region_until`] reads to develop `part` of `frame`: the part and the reach of the filters
/// around it. `None` when the part can't be developed on its own and the caller develops the whole frame.
pub fn camera_raw_region_read(
    frame: Rect,
    part: Rect,
    p: &CameraRaw,
    inputs: &camera_raw::DevelopInputs,
    prepared: Option<&camera_raw::PreparedRegion>,
) -> Option<Rect> {
    region_read(frame, part, p, inputs, prepared).map(|(_, _, read)| read)
}

/// The measurements of `frame` of `surf` that parts of it developed with `p` need ([`camera_raw_region_until`]), as
/// the whole develop of `frame` takes them: `None` when the settings need none, the frame is too large, or `stop`
/// ended it.
pub fn camera_raw_prepare_until(
    surf: &Surface,
    frame: Rect,
    p: &CameraRaw,
    inputs: &camera_raw::DevelopInputs,
    stop: &dyn Fn() -> bool,
) -> Option<camera_raw::PreparedRegion> {
    if !camera_raw::region_needs_frame(p) || frame.is_empty() {
        return None;
    }
    let len = raw_pixels(frame)?;
    let px = rgba_region(surf, frame, len);
    camera_raw::prepare_region_until(&px, [frame.width() as usize, frame.height() as usize], p, inputs, stop)
}

/// [`camera_raw_surface_until`] of `frame`, but only `part` of it is developed and written, with the whole develop's
/// pixels there. It reads `part` and the reach of the filters around it; `prepared` holds the frame's measurements
/// the settings need ([`camera_raw_prepare_until`], made with the same `surf`, `frame`, `p` and `inputs`).
pub fn camera_raw_region_until(
    surf: &Surface,
    frame: Rect,
    part: Rect,
    p: &CameraRaw,
    inputs: &camera_raw::DevelopInputs,
    prepared: Option<&camera_raw::PreparedRegion>,
    stop: &dyn Fn() -> bool,
) -> RegionDevelop {
    if p.is_identity() {
        return RegionDevelop::Done(surf.clone());
    }
    let Some((output, input, read)) = region_read(frame, part, p, inputs, prepared) else { return RegionDevelop::Unsupported };
    let Some(len) = raw_pixels(read) else { return RegionDevelop::Unsupported };
    let fmt = surf.format();
    let float = fmt.sample == SampleType::F32;
    let mut px = rgba_region(surf, read, len);
    let developed = match prepared {
        Some(prepared) => prepared.develop_until(&mut px, input, output, float, stop),
        None => camera_raw::develop_region_until(&mut px, input, output, p, inputs, float, stop),
    };
    if !developed {
        return if stop() { RegionDevelop::Stopped } else { RegionDevelop::Unsupported };
    }
    let n = fmt.channels();
    let (w, read_w) = (part.width() as usize, read.width() as usize);
    let (dx, dy) = ((part.x0 - read.x0) as usize, (part.y0 - read.y0) as usize);
    let orig = surf.read_region(part);
    let mut data = vec![0.0f32; w * part.height() as usize * n];
    for (i, o) in data.chunks_exact_mut(n).enumerate() {
        let (x, y) = (i % w, i / w);
        let Some(q) = px.get((dy + y) * read_w + dx + x) else { return RegionDevelop::Unsupported };
        from_rgba_into(&fmt, *q, o);
        if fmt.alpha {
            // Alpha is untouched.
            o[n - 1] = orig[i * n + n - 1];
        }
    }
    let mut out = surf.clone();
    out.write_region(part, &data);
    out.prune();
    RegionDevelop::Done(out)
}

/// Mixes `new` over `old` by the selection's coverage.
fn mix_by_selection(old: &Surface, new: &Surface, sel: &Surface) -> Surface {
    let area = old.content_bounds().union(&new.content_bounds());
    let fmt = new.format();
    let old = if old.format() == fmt { old.clone() } else { old.convert(fmt) };
    let mut out = new.clone();
    if area.is_empty() {
        return out;
    }
    let n = fmt.channels();
    let (o, w) = (old.read_region(area), new.read_region(area));
    let aw = area.width() as usize;
    let mut r = vec![0.0f32; o.len()];
    for (i, ((op, np), rp)) in o.chunks_exact(n).zip(w.chunks_exact(n)).zip(r.chunks_exact_mut(n)).enumerate() {
        let k = sel.sample_channel(area.x0 + (i % aw) as i32, area.y0 + (i / aw) as i32, 0).clamp(0.0, 1.0);
        if !fmt.alpha {
            for c in 0..n {
                rp[c] = op[c] + (np[c] - op[c]) * k;
            }
            continue;
        }
        let a = n - 1;
        let oa = op[a] + (np[a] - op[a]) * k;
        rp[a] = oa;
        for c in 0..a {
            let pm = op[c] * op[a] + (np[c] * np[a] - op[c] * op[a]) * k;
            rp[c] = if oa > 0.0 { pm / oa } else { 0.0 };
        }
    }
    out.write_region(area, &r);
    out.prune();
    out
}

/// Smart-filter hook: re-applies a stored filter of this module (`None` for other ids).
pub fn apply_to_surface(id: &str, params: &Value, surf: &Surface, canvas: Rect) -> Option<Surface> {
    match id {
        LENS => Some(lens::correct(surf, canvas, &lens_params(id, params, canvas, None).ok()?)),
        WIDE => Some(wideangle::apply(surf, canvas, &wide_params(id, params, None).ok()?, Interp::Bicubic)),
        RAW => Some(camera_raw_surface(surf, canvas, &raw_params(id, params).ok()?, &camera_raw::DevelopInputs::default())),
        _ => None,
    }
}

// ---------- commands ----------

fn target(s: &Session, p: &Value) -> Result<LayerId> {
    crate::commands::layer_param(s, p)
}

fn camera_info(doc: &Document) -> Option<exif::CameraInfo> {
    doc.metadata.exif.as_ref().map(|e| exif::read(e))
}

fn filterable(s: &Session) -> std::result::Result<(), String> {
    let d = s.active().ok_or("no document open")?;
    let id = d.active_layer.ok_or("no active layer")?;
    match &d.doc.layer(id).ok_or("no active layer")?.content {
        LayerContent::Raster(_) => Ok(()),
        LayerContent::Smart(sm) if sm.cache.is_some() => Ok(()),
        other => Err(format!("filters need a pixel layer (active layer is {} {} layer)", other.article(), other.kind_name())),
    }
}

fn raw_enabled(s: &Session) -> std::result::Result<(), String> {
    filterable(s)?;
    let d = s.active().ok_or("no document open")?;
    match d.doc.mode {
        ColorMode::Rgb | ColorMode::Grayscale => Ok(()),
        m => Err(format!("RAW Develop Filter needs an RGB or Grayscale document (this one is {m:?})")),
    }
}

/// Runs `f` on the target layer (pixel layer edited in place inside the selection; smart object
/// gets a smart filter with `stored` params).
fn run_filter(s: &mut Session, cmd: &str, label: &str, p: &Value, stored: Value, float_bg: bool, f: &dyn Fn(&Surface, Rect) -> Surface) -> Result<LayerId> {
    let state = s.active().ok_or(EngineError::NoDocument)?;
    let _working = photocraft_raster::memory::try_reserve_operation(state.doc.size.area().saturating_mul(64)).map_err(EngineError::Other)?;
    let id = target(s, p)?;
    let colors = crate::color_channels::target(s, p)?.is_some();
    let mut stored = stored;
    if let Value::Object(m) = &mut stored {
        m.remove("layer");
    }
    s.edit(label, |doc: &mut Document, _| {
        let canvas = doc.bounds();
        let selection = doc.selection.clone();
        let locks = doc.effective_locks(id);
        let background = doc.is_background(id);
        let l = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        // A pixel or full lock refuses the smart filter too, as it does for other filters.
        if locks.all || locks.pixels {
            return Err(EngineError::Other(format!("layer \"{}\" is locked", l.name)));
        }
        if let LayerContent::Smart(_) = l.content {
            let sf = SmartFilter { command: cmd.to_string(), params: stored.clone(), blend: photocraft_color::BlendMode::Normal, opacity: 1.0, visible: true };
            return crate::smart_cmds::add_smart_filter(doc, id, sf, selection.as_ref());
        }
        // A Background layer gains transparency when the edge mode exposes it (as in Photoshop).
        if float_bg && background && !colors {
            l.locks.position = false;
            l.locks.transparency = false;
            l.name = "Layer 0".into();
        }
        let LayerContent::Raster(surf) = &mut l.content else {
            return Err(EngineError::Other(format!("{label} needs a pixel layer")));
        };
        let out = f(surf, canvas);
        *surf = match &selection {
            Some(sel) => mix_by_selection(surf, &out, sel),
            None => out,
        };
        Ok(())
    })?;
    Ok(id)
}

fn lens_correction(s: &mut Session, p: &Value) -> Result<Value> {
    lens_correction_with_profile(s, p, None)
}

fn lens_correction_with_profile(s: &mut Session, p: &Value, resolved: Option<&lens::LensProfile>) -> Result<Value> {
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let frame = st.doc.bounds();
    let info = camera_info(&st.doc);
    let lc = lens_params_with_profile(LENS, p, frame, info.as_ref(), resolved)?;
    let focal = if lc.profile.as_ref().is_some_and(|profile| profile.lcp.is_some()) { None } else { profile_focal(LENS, p, info.as_ref())? };
    let stored = resolved_lens_params(p, &lc, focal);
    let t0 = Stopwatch::start();
    let id =
        run_filter(s, LENS, "Lens Correction", p, stored.clone(), matches!(lc.edge, EdgeMode::Transparency), &|surf, canvas| lens::correct(surf, canvas, &lc))?;
    Ok(json!({"layer": id.0, "profile": lc.profile.as_ref().map(|p| p.name.clone()), "angle": lc.angle, "scale": lc.scale, "params": stored, "ms": t0.ms()}))
}

fn adaptive_wide_angle(s: &mut Session, p: &Value) -> Result<Value> {
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let frame = st.doc.bounds();
    let info = camera_info(&st.doc);
    let wa = wide_params(WIDE, p, info.as_ref())?;
    let t0 = Stopwatch::start();
    let mesh = wideangle::solve(&wa, frame);
    let cam = wideangle::Camera::new(&wa, frame);
    let mut stored = serde_json::to_value(&wa).unwrap_or(Value::Null);
    if let Some(l) = p.get("layer") {
        stored["layer"] = l.clone();
    }
    let interp = Interp::parse(p.get("interpolation").and_then(Value::as_str).unwrap_or("bicubic"));
    let id = run_filter(s, WIDE, "Adaptive Wide Angle", p, stored.clone(), true, &|surf, canvas| {
        let tris = mesh.triangles();
        if canvas == frame {
            photocraft_algo::warp::warp_triangles(surf, canvas, &mesh.verts, &tris, interp)
        } else {
            wideangle::apply(surf, canvas, &wa, interp)
        }
    })?;
    let model = match cam.model {
        wideangle::WideModel::Fisheye => "fisheye",
        wideangle::WideModel::Perspective => "perspective",
        wideangle::WideModel::FullSpherical => "fullSpherical",
        // The framework's lens model is `non_exhaustive`: a model it adds later reads as `auto`.
        _ => "auto",
    };
    if let Some(m) = stored.as_object_mut() {
        m.remove("layer");
    }
    Ok(json!({
        "layer": id.0,
        "model": model,
        "focalPx": cam.f,
        "constraints": wa.constraints.len(),
        "curves": mesh.curves,
        "residual": mesh.residual,
        "params": stored,
        "ms": t0.ms(),
    }))
}

/// The transfer curve Camera Raw decodes `doc`'s values with ([`CameraRaw::encoding_gamma`]):
/// ProPhoto's gamma 1.8 (raws open in it), Adobe RGB's 563/256, 1 for linear sRGB, else 0 for
/// the sRGB curve.
pub fn encoding_gamma(doc: &Document) -> f32 {
    use craft_cms::Builtin;
    let profile = crate::color_cmds::document_profile(doc);
    [(Builtin::ProPhotoCompat, 1.8), (Builtin::AdobeRgbCompat, 563.0 / 256.0), (Builtin::LinearSrgb, 1.0)]
        .into_iter()
        .find(|(b, _)| profile.same_colors(b.profile()))
        .map_or(0.0, |(_, g)| g)
}

fn camera_raw_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    // The document's transfer curve goes with the settings, so a Smart Filter keeps it.
    let mut p = p.clone();
    if p.get("encodingGamma").is_none()
        && let Some(g) = s.active().map(|d| encoding_gamma(&d.doc)).filter(|g| *g > 0.0)
        && let Value::Object(m) = &mut p
    {
        m.insert("encodingGamma".into(), json!((f64::from(g) * 1e4).round() / 1e4));
    }
    let p = &p;
    let cr = raw_params(RAW, p)?;
    // New settings are strict; stored Smart Filters re-apply through the lenient `raw_params`.
    cr.validate().map_err(|e| bad(RAW, e))?;
    // The pixel path works on the canvas plus the layer's content in one buffer; a legal
    // 65536×65536 canvas is 2^32 pixels, which overflowed the u32 size arithmetic (#962).
    if !cr.is_identity() {
        let d = s.active().ok_or(EngineError::NoDocument)?;
        let id = target(s, p)?;
        let area = d.doc.layer(id).and_then(Layer::surface).map_or(d.doc.bounds(), |sf| d.doc.bounds().union(&sf.content_bounds()));
        if raw_pixels(area).is_none() {
            return Err(bad(
                RAW,
                format!("the image is too large for RAW Develop ({}×{} px; max {} megapixels)", area.width(), area.height(), MAX_RAW_PIXELS / 1_000_000),
            ));
        }
    }
    let t0 = Stopwatch::start();
    let id = run_filter(s, RAW, "RAW Develop Filter", p, p.clone(), false, &|surf, canvas| {
        camera_raw_surface(surf, canvas.union(&surf.content_bounds()), &cr, &camera_raw::DevelopInputs::default())
    })?;
    Ok(json!({"layer": id.0, "identity": cr.is_identity(), "ms": t0.ms()}))
}

fn lens_batch(s: &mut Session, p: &Value) -> Result<Value> {
    let inputs = crate::file_cmds::batch_inputs(p, LENS_BATCH)?;
    let output = crate::file_cmds::str_param(p, "output", LENS_BATCH)?.to_string();
    let format = p.get("format").and_then(Value::as_str).unwrap_or("same").to_string();
    let mut params = p.clone();
    if let Value::Object(m) = &mut params {
        for k in ["input", "files", "output", "format", "quality"] {
            m.remove(k);
        }
        // Batch default: the EXIF-driven profile, as Photoshop's dialog suggests.
        m.entry("profile").or_insert(json!("auto"));
    }
    // Resolve a manual file once for the whole batch, retaining typed calibration data rather
    // than admitting an internal cache representation as public command input.
    let resolved = batch_lcp_profile(&params)?;
    let r = crate::file_cmds::process_files(s, &inputs, &output, &format, crate::file_cmds::SaveOpts::from_params(s, p, LENS_BATCH)?, "", &|scratch| {
        if scratch.active().is_some_and(|d| d.doc.layers.len() > 1) {
            scratch.execute("layer.flattenImage", json!({}))?;
        }
        // Photoshop's batch hands back a Grayscale 8-bit source as RGB 8-bit, whatever the File Type.
        if scratch.active().is_some_and(|d| d.doc.mode == ColorMode::Grayscale && d.doc.depth == SampleType::U8) {
            scratch.execute("image.mode.rgb", json!({}))?;
        }
        if let Some(profile) = resolved.as_ref() {
            // Preserve normal command admission before the typed internal helper. The scratch
            // document is private to this batch, and run_filter supplies its ordinary edit/locks.
            scratch.precheck(LENS, &params)?;
            lens_correction_with_profile(scratch, &params, Some(profile))?;
        } else {
            scratch.execute(LENS, params.clone())?;
        }
        Ok(())
    });
    // Photoshop closes a listed source that is open in the app, as file.close does (#13991).
    // Unsaved changes, failed sources and Folder mode were not measured, so those documents stay
    // open; so does one a background job is editing, which closing would cancel.
    if p.get("input").or_else(|| p.get("files")).is_some_and(Value::is_array) {
        let failed: Vec<&str> = r["errors"].as_array().into_iter().flatten().filter_map(|e| e["file"].as_str()).collect();
        let corrected: Vec<&String> = inputs.iter().filter(|input| !failed.contains(&input.as_str())).collect();
        let sources: Vec<usize> = s
            .documents()
            .iter()
            .enumerate()
            .filter(|(_, d)| !d.is_dirty() && s.job_on(d.doc.id).is_none())
            .filter(|(_, d)| d.path.as_deref().is_some_and(|path| corrected.iter().any(|input| crate::file_cmds::same_file(input, path))))
            .map(|(i, _)| i)
            .collect();
        for i in sources.into_iter().rev() {
            s.close(i);
        }
    }
    Ok(r)
}

const LENS_DOC: &str = r##"{"profile":"none|auto|generic","profilePath":path?,"profileXml":string?,"matchBestProfile":bool?,"focalLength":mm=0,"correctDistortion":bool=true,"correctVignette":bool=true,"correctCA":bool=true,"autoScale":bool=false,"distortion":-100..100=0,"redCyan":-100..100=0,"blueYellow":-100..100=0,"vignetteAmount":-100..100=0,"vignetteMidpoint":0..100=50,"vertical":-100..100=0,"horizontal":-100..100=0,"angle":-180..180=0,"scale":50..150=100,"edge":"transparency|edgeExtension|black|white","straighten":[[x,y],[x,y]]?}"##;

pub fn specs() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            id: LENS,
            label: "Lens Correction…",
            menu: &["Filter"],
            shortcut: Some("Cmd+Shift+R"),
            params: LENS_DOC,
            enabled: filterable,
            run: lens_correction,
            journal: true,
        },
        CommandSpec {
            id: WIDE,
            label: "Adaptive Wide Angle…",
            menu: &["Filter"],
            shortcut: Some("Cmd+Alt+Shift+A"),
            params: r##"{"model":"auto|fisheye|perspective|fullSpherical","focalLength":0..200=0,"cropFactor":0.1..10=1,"scale":50..150=100,"constraints":[{"a":[x,y],"b":[x,y],"orientation":"free|horizontal|vertical"}]}"##,
            enabled: filterable,
            run: adaptive_wide_angle,
            journal: true,
        },
        CommandSpec {
            id: RAW,
            label: "RAW Develop Filter…",
            menu: &["Filter"],
            shortcut: Some("Cmd+Shift+A"),
            params: r##"{"temperature":-100..100=0,"tint":-100..100=0,"exposure":-5..5=0,"contrast":-100..100=0,"highlights":-100..100=0,"shadows":-100..100=0,"whites":-100..100=0,"blacks":-100..100=0,"texture":-100..100=0,"clarity":-100..100=0,"dehaze":-100..100=0,"vibrance":-100..100=0,"saturation":-100..100=0,"curveHighlights":-100..100=0,"curveLights":-100..100=0,"curveDarks":-100..100=0,"curveShadows":-100..100=0,"curveSplits":[25,50,75],"pointCurve":[[in,out]],"pointCurveRed":[[in,out]],"pointCurveGreen":[[in,out]],"pointCurveBlue":[[in,out]],"hslHue":[8],"hslSat":[8],"hslLum":[8],"gradeShadows":{"hue":deg,"sat":0..100,"lum":-100..100},"gradeMidtones":{},"gradeHighlights":{},"gradeGlobal":{},"gradeBlending":0..100=50,"gradeBalance":-100..100=0,"shadowTint":-100..100=0,"calibrationHue":[red,green,blue] -100..100,"calibrationSat":[red,green,blue] -100..100 (the Calibration panel: Shadows tint and the primaries' hue and saturation),"sharpenAmount":0..150=0,"sharpenRadius":0.5..3=1,"sharpenDetail":0..100=25,"sharpenMasking":0..100=0,"noiseLuminance":0..100=0,"noiseLuminanceDetail":0..100=50,"noiseColor":0..100=0,"noiseColorDetail":0..100=50,"grainAmount":0..100=0,"grainSize":0..100=25,"grainRoughness":0..100=50,"vignetteAmount":-100..100=0,"vignetteMidpoint":0..100=50,"vignetteRoundness":-100..100=0,"vignetteFeather":0..100=50,"vignetteHighlights":0..100=0,"vignetteStyle":"highlightPriority|colorPriority|paintOverlay","seed":u32=0,"encodingGamma":number? (the transfer curve of the document it was set on; filled in from the active document)}"##,
            enabled: raw_enabled,
            run: camera_raw_cmd,
            journal: true,
        },
        CommandSpec {
            id: LENS_BATCH,
            label: "Lens Correction…",
            menu: &["File", "Automate"],
            shortcut: None,
            params: r##"{"input":folder|[files],"output":folder,"format":"same|jpg|png|tif|psd","quality":0..12?, …Filter › Lens Correction params ("profile" defaults to "auto")}"##,
            enabled: crate::file_cmds::native,
            run: lens_batch,
            journal: true,
        },
    ]
}

#[cfg(test)]
#[path = "lens_batch_gray_tests.rs"]
mod lens_batch_gray_tests;
#[cfg(test)]
mod tests {

    #[test]
    fn raw_develop_filter_keeps_its_automation_id() {
        let command = super::specs().into_iter().find(|command| command.id == "filter.cameraRaw").expect("existing RAW command");
        assert_eq!(command.label, "RAW Develop Filter…");
    }

    use super::*;

    fn session(depth: u32) -> Session {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 120, "height": 80, "depth": depth})).unwrap();
        s.execute("layer.new.layer", json!({"name": "grid"})).unwrap();
        s.edit("grid", |doc, active| {
            let surf = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
            let fmt = surf.format();
            for y in 0..80 {
                for x in 0..120 {
                    let v = if x % 12 < 2 || y % 12 < 2 { 0.9 } else { 0.35 };
                    surf.write_pixel(x, y, &photocraft_raster::from_rgba(&fmt, [v, v * 0.9, v * 0.7, 1.0]));
                }
            }
            Ok(())
        })
        .unwrap();
        s
    }

    fn active_px(s: &Session, x: i32, y: i32) -> [f32; 4] {
        let d = s.active().unwrap();
        d.doc.layer(d.active_layer.unwrap()).unwrap().surface().unwrap().rgba(x, y)
    }

    #[test]
    fn lcp_profiles_apply_and_smart_filters_keep_the_calibration() {
        let xml = r#"<CameraProfiles><PerspectiveModel FocalLengthX="1" FocalLengthY="1" ImageXCenter="0.5" ImageYCenter="0.3333333333333333" RadialDistortParam1="0.5"/></CameraProfiles>"#;
        for depth in [8, 16, 32] {
            let mut s = session(depth);
            let before = active_px(&s, 1, 1);
            s.execute(LENS, json!({"profileXml": xml})).unwrap();
            assert_eq!(active_px(&s, 1, 1)[3], 0.0);
            s.undo();
            assert_eq!(active_px(&s, 1, 1), before);
            s.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
            let result = s.execute(LENS, json!({"profileXml": xml})).unwrap();
            assert!(result["params"]["_lcpProfile"].is_object());
            s.precheck(LENS, &result["params"]).unwrap();
            let mut malformed = result["params"].clone();
            malformed["_lcpProfile"]["distortion"]["focal"] = json!([0, 1]);
            assert!(lens_params(LENS, &malformed, Rect::new(0, 0, 120, 80), None).is_err());
            assert!(result["params"].get("profileXml").is_none());
            let st = s.active().unwrap();
            let src = st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap();
            assert!(apply_to_surface(LENS, &result["params"], src, st.doc.bounds()).is_some());
        }
        let frame = Rect::new(0, 0, 120, 80);
        for p in [
            json!({"profileXml": "<broken>"}),
            json!({"profileXml": 5}),
            json!({"profilePath": false}),
            json!({"matchBestProfile": false}),
            json!({"matchBestProfile": "yes"}),
        ] {
            assert!(lens_params(LENS, &p, frame, None).is_err(), "{p}");
        }
        let auto = lens_params(LENS, &json!({"matchBestProfile": true, "profileXml": xml}), frame, None).unwrap();
        assert!(auto.profile.is_none(), "no lens metadata leaves the image unchanged");
    }

    #[test]
    fn lcp_smart_filter_source_edits_replace_cached_calibration_but_slider_edits_keep_it() {
        fn stored(s: &Session) -> Value {
            let st = s.active().unwrap();
            let LayerContent::Smart(sm) = &st.doc.layer(st.active_layer.unwrap()).unwrap().content else { panic!("smart") };
            sm.smart_filters[0].params.clone()
        }
        let profile = |k| format!(r#"<CameraProfiles><PerspectiveModel FocalLengthX="1" FocalLengthY="1" RadialDistortParam1="{k}"/></CameraProfiles>"#);
        let mut s = session(8);
        s.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
        s.execute(LENS, json!({"profileXml": profile(0.2)})).unwrap();
        let first = stored(&s);
        s.execute("layer.smartFilter.setParams", json!({"params": {"angle": 5}})).unwrap();
        assert_eq!(stored(&s)["_lcpProfile"], first["_lcpProfile"]);
        let mut complete = stored(&s);
        complete["angle"] = json!(7);
        s.execute("layer.smartFilter.setParams", json!({"params": complete, "replace": true})).unwrap();
        assert_eq!(stored(&s)["_lcpProfile"], first["_lcpProfile"], "full editor snapshots retain their calibration");
        s.execute("layer.smartFilter.setParams", json!({"params": {"profileXml": profile(-0.3)}})).unwrap();
        let replaced = stored(&s);
        assert_eq!(replaced["_lcpProfile"]["distortion"]["radial"][0], json!(-0.3));
        assert!(replaced.get("profileXml").is_none(), "only the resolved calibration survives replay");
        let st = s.active().unwrap();
        let src = st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap();
        assert!(apply_to_surface(LENS, &first, src, st.doc.bounds()) != apply_to_surface(LENS, &replaced, src, st.doc.bounds()));
        assert!(s.execute("layer.smartFilter.setParams", json!({"params": {"profileXml": "<broken>"}})).is_err());
        assert_eq!(stored(&s), replaced, "a bad replacement is atomic");
        s.execute("layer.smartFilter.setParams", json!({"params": {"profile": "none"}})).unwrap();
        assert!(stored(&s).get("_lcpProfile").is_none());
    }

    #[test]
    fn lcp_smart_filter_replacement_snapshots_change_mode_without_merging_removed_fields() {
        fn stored(s: &Session) -> Value {
            let st = s.active().unwrap();
            let LayerContent::Smart(sm) = &st.doc.layer(st.active_layer.unwrap()).unwrap().content else { panic!("smart") };
            sm.smart_filters[0].params.clone()
        }
        for automatic in [false, true] {
            let mut s = session(8);
            if automatic {
                s.edit("test camera metadata", |doc, _| {
                    doc.metadata.exif = Some(std::sync::Arc::new(exif::build(&exif::CameraInfo { focal_length_35mm: Some(24.0), ..Default::default() })));
                    Ok(())
                })
                .unwrap();
            }
            s.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
            s.execute(
                LENS,
                json!({"profileXml": r#"<CameraProfiles><PerspectiveModel FocalLengthX="1" FocalLengthY="1" RadialDistortParam1="0.2"/></CameraProfiles>"#, "correctCA": false}),
            )
            .unwrap();
            let previous = stored(&s);
            let mut snapshot = previous.clone();
            snapshot["angle"] = json!(7);
            if !automatic {
                snapshot["matchBestProfile"] = json!(false);
            }
            s.execute("layer.smartFilter.setParams", json!({"replace": true, "params": snapshot})).unwrap();
            assert_eq!(stored(&s)["_lcpProfile"], previous["_lcpProfile"], "unchanged selectors, including an echoed default false, retain calibration");

            let mut snapshot = stored(&s);
            if automatic {
                snapshot["matchBestProfile"] = json!(true);
            } else {
                snapshot["profile"] = json!("generic");
                snapshot.as_object_mut().unwrap().remove("matchBestProfile");
            }
            snapshot["focalLength"] = json!(24);
            snapshot.as_object_mut().unwrap().remove("correctCA");
            s.execute("layer.smartFilter.setParams", json!({"replace": true, "params": snapshot})).unwrap();
            let changed = stored(&s);
            assert!(changed.get("_lcpProfile").is_none(), "a changed mode discards the echoed calibration");
            assert_eq!(changed["profile"], "generic");
            assert_eq!(changed["focalLength"], 24.0);
            assert!(changed.get("correctCA").is_none(), "replacement must not merge removed settings back in");
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn lcp_smart_filter_replace_path_is_authorized_and_replays_without_the_file() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static AUTHORIZED_PATHS: AtomicUsize = AtomicUsize::new(0);
        const DENIED: &str = "test profile path denied before read";
        fn deny_profile_paths(cmd: &str, params: &Value) -> Result<()> {
            if cmd == LENS && params.get("profilePath").is_some() {
                return Err(EngineError::Other(DENIED.into()));
            }
            Ok(())
        }
        fn authorize_profile_paths(cmd: &str, params: &Value) -> Result<()> {
            if cmd == LENS && params.get("profilePath").is_some() {
                AUTHORIZED_PATHS.fetch_add(1, Ordering::Relaxed);
            }
            Ok(())
        }
        fn stored(s: &Session) -> Value {
            let st = s.active().unwrap();
            let LayerContent::Smart(sm) = &st.doc.layer(st.active_layer.unwrap()).unwrap().content else { panic!("smart") };
            assert_eq!(sm.smart_filters.len(), 1);
            sm.smart_filters[0].params.clone()
        }
        fn pixels(s: &Session) -> Vec<f32> {
            let st = s.active().unwrap();
            st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().read_region(st.doc.bounds())
        }

        let profile = |k| format!(r#"<CameraProfiles><PerspectiveModel FocalLengthX="1" FocalLengthY="1" RadialDistortParam1="{k}"/></CameraProfiles>"#);
        let mut s = session(8);
        s.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
        s.execute(LENS, json!({"profileXml": profile(0.2)})).unwrap();
        let previous = stored(&s);
        let previous_pixels = pixels(&s);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("replacement.lcp");
        let request = json!({"replace": true, "params": {"profilePath": path}});

        // The file does not exist yet: denial must win over a filesystem error, with no edit.
        s.authorize = Some(deny_profile_paths);
        assert!(s.execute("layer.smartFilter.setParams", request.clone()).unwrap_err().to_string().contains(DENIED));
        assert_eq!(stored(&s), previous);
        assert_eq!(pixels(&s), previous_pixels);

        std::fs::write(&path, profile(-0.3)).unwrap();
        AUTHORIZED_PATHS.store(0, Ordering::Relaxed);
        s.authorize = Some(authorize_profile_paths);
        s.execute("layer.smartFilter.setParams", request).unwrap();
        assert!(AUTHORIZED_PATHS.load(Ordering::Relaxed) > 0, "the replacement authorizes its profile path");
        let resolved = stored(&s);
        assert!(resolved["_lcpProfile"].is_object());
        assert_eq!(resolved["_lcpProfile"]["distortion"]["radial"][0], json!(-0.3));
        assert!(resolved.get("profilePath").is_none());
        assert!(resolved.get("profileXml").is_none());
        let expected = pixels(&s);
        assert_ne!(expected, previous_pixels, "the replacement calibration takes effect");

        // Remove only this test's own profile; all later operations refuse ambient path reads.
        std::fs::remove_file(&path).unwrap();
        assert!(!path.exists());
        s.authorize = Some(deny_profile_paths);
        s.execute("layer.smartFilter.setVisible", json!({"visible": false})).unwrap();
        s.execute("layer.smartFilter.setVisible", json!({"visible": true})).unwrap();
        assert_eq!(stored(&s), resolved);
        assert_eq!(pixels(&s), expected, "re-render uses the retained calibration after file deletion");

        let mut replay = session(8);
        replay.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
        replay.authorize = Some(deny_profile_paths);
        replay.execute(LENS, resolved.clone()).unwrap();
        assert_eq!(stored(&replay), resolved);
        assert_eq!(pixels(&replay), expected, "a fresh Smart Filter replays the same portable calibration");
        assert!(!path.exists());
    }

    #[test]
    fn lcp_batch_reuses_only_actual_calibrations_and_keeps_generic_auto_metadata_local() {
        let frame = Rect::new(0, 0, 120, 80);
        for fields in [json!({}), json!({"profilePath": ""}), json!({"profileXml": null}), json!({"profilePath": "", "profileXml": null})] {
            let mut params = json!({"profile": "auto", "focalLength": 50});
            params.as_object_mut().unwrap().extend(fields.as_object().unwrap().clone());
            assert!(batch_lcp_profile(&params).unwrap().is_none(), "generic auto is per input: {params}");
            let mut names = Vec::new();
            for focal in [24.0, 85.0] {
                let info = exif::CameraInfo { focal_length_35mm: Some(focal), ..Default::default() };
                let lc = lens_params(LENS, &params, frame, Some(&info)).unwrap();
                assert_eq!(profile_focal(LENS, &params, Some(&info)).unwrap(), Some(focal));
                names.push(lc.profile.unwrap().name);
            }
            assert_ne!(names[0], names[1]);
        }
        let xml = r#"<CameraProfiles><PerspectiveModel FocalLengthX="1" FocalLengthY="1" RadialDistortParam1="0.2"/></CameraProfiles>"#;
        assert!(batch_lcp_profile(&json!({"profileXml": xml})).unwrap().unwrap().lcp.is_some());
        assert!(batch_lcp_profile(&json!({"profilePath": false})).is_err());
        assert!(batch_lcp_profile(&json!({"profileXml": "<broken>"})).is_err());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn lcp_empty_manual_fields_do_not_freeze_auto_profile_across_batch_inputs() {
        let dir = tempfile::tempdir().unwrap();
        let params = json!({"profile": "auto", "focalLength": 50, "profilePath": "", "profileXml": null, "edge": "edgeExtension"});
        let mut inputs = Vec::new();
        let mut expected = Vec::new();
        for focal in [24.0, 85.0] {
            let mut source = session(8);
            source.execute("layer.flattenImage", json!({})).unwrap();
            source
                .edit("test metadata", |doc, _| {
                    doc.metadata.exif = Some(std::sync::Arc::new(exif::build(&exif::CameraInfo { focal_length_35mm: Some(focal), ..Default::default() })));
                    Ok(())
                })
                .unwrap();
            let path = dir.path().join(format!("focal-{focal}.psd"));
            crate::file_cmds::save_doc(&source.active().unwrap().doc, path.to_str().unwrap(), None).unwrap();
            let imported = photocraft_io::import(path.to_str().unwrap(), &std::fs::read(&path).unwrap()).unwrap().document;
            assert_eq!(camera_info(&imported).unwrap().focal_length_35mm, Some(focal));
            source.execute(LENS, params.clone()).unwrap();
            let st = source.active().unwrap();
            expected.push(st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().read_region(st.doc.bounds()));
            inputs.push(path);
        }
        assert_ne!(expected[0], expected[1], "the metadata produces observably distinct corrections");
        let output = dir.path().join("out");
        let mut batch = params;
        batch["files"] = json!(inputs);
        batch["output"] = json!(output);
        let result = session(8).execute(LENS_BATCH, batch).unwrap();
        assert!(result["errors"].as_array().unwrap().is_empty(), "{result}");
        for (input, expected) in inputs.iter().zip(expected) {
            let path = output.join(input.file_name().unwrap());
            let doc = photocraft_io::import(path.to_str().unwrap(), &std::fs::read(&path).unwrap()).unwrap().document;
            let actual = doc.layers.iter().find_map(Layer::surface).unwrap().read_region(doc.bounds());
            assert_eq!(actual, expected);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn lcp_profile_paths_work_for_single_and_batch_commands() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("synthetic.lcp");
        std::fs::write(&path, r#"<CameraProfiles><PerspectiveModel FocalLengthX="1" FocalLengthY="1" RadialDistortParam1="0.5"/></CameraProfiles>"#).unwrap();
        let mut s = session(8);
        s.execute(LENS, json!({"profilePath": path})).unwrap();
        let input = dir.path().join("source.png");
        crate::file_cmds::save_doc(&s.active().unwrap().doc, input.to_str().unwrap(), None).unwrap();
        let output = dir.path().join("out");
        let result = s.execute(LENS_BATCH, json!({"files": [input], "output": output, "profilePath": path})).unwrap();
        assert!(result["errors"].as_array().unwrap().is_empty(), "{result}");
        assert!(output.join("source.png").is_file());
        // A batch's typed calibration no longer depends on a file after its first read.
        let params = json!({"profilePath": path});
        let resolved = lens_profile(LENS_BATCH, &params, None).unwrap().unwrap();
        std::fs::write(&path, "<broken>").unwrap();
        let mut scratch = session(8);
        scratch.precheck(LENS, &params).unwrap();
        lens_correction_with_profile(&mut scratch, &params, Some(&resolved)).unwrap();
        assert!(s.execute(LENS_BATCH, json!({"files": [input], "output": output, "profilePath": path})).is_err());
    }

    #[test]
    fn lens_correction_runs_undoes_and_resolves_profiles() {
        for depth in [8, 16, 32] {
            let mut s = session(depth);
            assert!(s.is_enabled(LENS));
            let before = active_px(&s, 1, 1);
            let r = s.execute(LENS, json!({"distortion": -40, "vignetteAmount": -50})).unwrap();
            assert!(r["ms"].as_f64().is_some());
            let after = active_px(&s, 1, 1);
            assert!(after[3] < 0.5, "depth {depth}: corner cleared by transparency edge: {after:?}");
            s.undo();
            assert_eq!(active_px(&s, 1, 1), before);
        }
        // EXIF-driven auto profile.
        let mut s = session(8);
        s.edit("exif", |doc, _| {
            doc.metadata.exif =
                Some(std::sync::Arc::new(exif::build(&exif::CameraInfo { focal_length: Some(16.0), focal_length_35mm: Some(24.0), ..Default::default() })));
            Ok(())
        })
        .unwrap();
        let r = s.execute(LENS, json!({"profile": "auto", "autoScale": true, "edge": "edgeExtension"})).unwrap();
        assert_eq!(r["params"]["profile"], "generic");
        assert_eq!(r["params"]["focalLength"], 24.0);
        assert!(r["scale"].as_f64().unwrap() >= 100.0);
        let r = s.execute(LENS, json!({"straighten": [[0, 0], [100, 5]]})).unwrap();
        assert!((r["angle"].as_f64().unwrap() + 2.862).abs() < 0.01, "{r}");
        assert!(s.execute(LENS, json!({"edge": "rainbow"})).is_err());
        assert!(s.execute(LENS, json!({"profile": "zeiss"})).is_err());
    }

    #[test]
    fn lens_correction_as_smart_filter() {
        let mut s = session(8);
        s.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
        let r = s.execute(LENS, json!({"vignetteAmount": 80, "edge": "edgeExtension"})).unwrap();
        let d = s.active().unwrap();
        let l = d.doc.layer(LayerId(r["layer"].as_u64().unwrap())).unwrap();
        let LayerContent::Smart(sm) = &l.content else { panic!("smart") };
        assert_eq!(sm.smart_filters.len(), 1);
        assert_eq!(sm.smart_filters[0].command, LENS);
        let corner = active_px(&s, 3, 3);
        assert!(corner[0] > 0.4, "{corner:?}");
    }

    #[test]
    fn lens_smart_filter_keeps_the_exact_focal_length() {
        // A generic profile at a fractional focal length, and the auto profile from EXIF.
        let generic = json!({"profile": "generic", "focalLength": 27.4, "edge": "edgeExtension"});
        let auto = json!({"profile": "auto", "edge": "edgeExtension"});
        for (p, focal) in [(generic, 27.4), (auto, 18.5)] {
            let mut s = session(8);
            s.edit("exif", |doc, _| {
                doc.metadata.exif = Some(std::sync::Arc::new(exif::build(&exif::CameraInfo { focal_length: Some(18.5), ..Default::default() })));
                Ok(())
            })
            .unwrap();
            let d = s.active().unwrap();
            let src = d.doc.layer(d.active_layer.unwrap()).unwrap().surface().unwrap().clone();
            let (frame, info) = (d.doc.bounds(), camera_info(&d.doc));
            s.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
            let r = s.execute(LENS, p.clone()).unwrap();
            assert_eq!(r["params"]["focalLength"], focal, "{r}");
            // Re-rendering from the stored params gives the pixels the command rendered.
            let d = s.active().unwrap();
            let LayerContent::Smart(sm) = &d.doc.layer(LayerId(r["layer"].as_u64().unwrap())).unwrap().content else { panic!("smart") };
            let original = lens::correct(&src, frame, &lens_params(LENS, &p, frame, info.as_ref()).unwrap());
            let rerender = apply_to_surface(LENS, &sm.smart_filters[0].params, &src, frame).unwrap();
            assert!(original == rerender, "re-render differs for {p}");
        }
    }

    #[test]
    fn locked_smart_objects_refuse_lens_filters() {
        // As other filters do: a pixel or full lock (the layer's own or its group's) refuses the
        // smart filter, leaving the layer and the history as they were.
        let filters = [(LENS, json!({"distortion": 10})), (WIDE, json!({"model": "perspective", "scale": 90})), (RAW, json!({"saturation": -100}))];
        for lock in [json!({"all": true}), json!({"pixels": true})] {
            for on_group in [false, true] {
                for (cmd, p) in &filters {
                    let mut s = session(8);
                    s.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
                    let layer = s.active().unwrap().active_layer.unwrap();
                    if on_group {
                        s.execute("layer.new.groupFromLayers", json!({})).unwrap();
                    }
                    s.execute("layer.lockLayers", lock.clone()).unwrap();
                    s.execute("layer.select", json!({"layer": layer.0})).unwrap();
                    let locks = s.active().unwrap().doc.effective_locks(layer);
                    assert!(locks.all || locks.pixels, "the lock reaches the smart object ({lock}, group: {on_group})");
                    let steps = s.active().unwrap().history.past_len();
                    let r = s.execute(cmd, p.clone());
                    assert!(r.is_err(), "{cmd} edited a smart object locked with {lock} (group: {on_group}): {r:?}");
                    let st = s.active().unwrap();
                    let LayerContent::Smart(sm) = &st.doc.layer(layer).unwrap().content else { panic!("not smart") };
                    assert!(sm.smart_filters.is_empty(), "{cmd} {lock} group: {on_group}");
                    assert_eq!(st.history.past_len(), steps, "{cmd} {lock} group: {on_group}: no history step");
                }
            }
        }
    }

    #[test]
    fn adaptive_wide_angle_straightens() {
        let mut s = session(8);
        let r = s
            .execute(WIDE, json!({"model": "fisheye", "focalLength": 10, "constraints": [{"a": [10, 15], "b": [110, 15], "orientation": "horizontal"}]}))
            .unwrap();
        assert_eq!(r["model"], "fisheye");
        assert!(r["residual"].as_f64().unwrap() < 2.0, "{r}");
        assert!(s.execute(WIDE, json!({"constraints": [{"a": [0, 0]}]})).is_err());
        // Smart filter re-render.
        let mut s = session(16);
        s.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
        s.execute(WIDE, json!({"model": "perspective", "scale": 90})).unwrap();
        assert!(active_px(&s, 1, 1)[3] < 0.5);
    }

    #[test]
    fn camera_raw_filter_on_layers_selection_and_smart_objects() {
        for depth in [8, 16, 32] {
            let mut s = session(depth);
            assert!(s.is_enabled(RAW));
            let before = active_px(&s, 60, 40);
            s.execute(RAW, json!({"exposure": 1.0, "vibrance": 30, "clarity": 20})).unwrap();
            let after = active_px(&s, 60, 40);
            assert!(after[1] > before[1] + 0.05, "depth {depth}: {before:?} → {after:?}");
            s.undo();
        }
        // Selection limits it.
        let mut s = session(8);
        s.execute("select.rect", json!({"x": 0, "y": 0, "width": 60, "height": 80})).unwrap();
        let inside_before = active_px(&s, 10, 40);
        let outside_before = active_px(&s, 100, 40);
        s.execute(RAW, json!({"exposure": -1.0})).unwrap();
        assert!(active_px(&s, 10, 40)[1] < inside_before[1]);
        assert_eq!(active_px(&s, 100, 40), outside_before);
        assert!(s.execute(RAW, json!({"exposure": "bright"})).is_err());
        let legacy_curve = json!([[0, 0], [60, 40], [60, 200], [255, 255]]);
        assert!(s.execute(RAW, json!({"pointCurve": legacy_curve})).is_err(), "new curves are validated");
        // A curve an older editor saved must still re-apply as a Smart Filter.
        let surf = s.active().unwrap().doc.layer(s.active().unwrap().active_layer.unwrap()).unwrap().surface().unwrap().clone();
        let stored = apply_to_surface(RAW, &json!({"pointCurve": legacy_curve, "exposure": 1.0}), &surf, Rect::new(0, 0, 120, 80));
        assert!(stored.is_some(), "a stored legacy curve must not drop the whole filter");
        // Smart filter.
        let mut s = session(8);
        s.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
        s.execute(RAW, json!({"saturation": -100})).unwrap();
        let p = active_px(&s, 60, 40);
        assert!((p[0] - p[2]).abs() < 0.01, "{p:?}");
    }

    #[test]
    fn camera_raw_decodes_light_with_the_documents_curve() {
        // A raw opens in ProPhoto (gamma 1.8): the filter keeps that with its settings, so Whites,
        // Blacks, Shadows and Highlights work on the same light as when it was applied.
        let mut s = session(16);
        s.execute("edit.assignProfile", json!({"profile": "prophoto-compat"})).unwrap();
        assert_eq!(encoding_gamma(&s.active().unwrap().doc), 1.8);
        s.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
        s.execute(RAW, json!({"shadows": 40, "whites": -30})).unwrap();
        let d = s.active().unwrap();
        let filters = match &d.doc.layer(d.active_layer.unwrap()).unwrap().content {
            LayerContent::Smart(so) => so.smart_filters.clone(),
            _ => panic!("smart object expected"),
        };
        assert_eq!(filters[0].params["encodingGamma"], json!(1.8));
        // sRGB documents use the sRGB curve, the default, and store nothing.
        let mut s = session(8);
        assert_eq!(encoding_gamma(&s.active().unwrap().doc), 0.0);
        s.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap();
        s.execute(RAW, json!({"shadows": 40})).unwrap();
        let d = s.active().unwrap();
        if let LayerContent::Smart(so) = &d.doc.layer(d.active_layer.unwrap()).unwrap().content {
            assert!(so.smart_filters[0].params.get("encodingGamma").is_none());
        }
    }

    #[test]
    fn camera_raw_settings_clamp_sharpen_detail_without_changing_valid_values() {
        for (stored, expected) in [(-1.0, 0.0), (0.0, 0.0), (37.5, 37.5), (100.0, 100.0), (101.0, 100.0)] {
            let params = raw_params(RAW, &json!({"sharpenDetail": stored})).unwrap();
            assert_eq!(params.sharpen_detail, expected);
        }
    }

    #[test]
    fn camera_raw_rejects_an_area_too_large_to_develop() {
        // #962: `area.width() * area.height()` overflowed u32 on a legal 65536×65536 canvas,
        // so `run` panicked and dispatch reported an internal error.
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 8, "height": 8, "background": "transparent"})).unwrap();
        s.execute("image.canvasSize", json!({"width": 65536, "height": 65536, "extensionColor": "transparent"})).unwrap();
        let err = s.execute(RAW, json!({"exposure": 1})).unwrap_err();
        assert!(matches!(err, EngineError::BadParams { .. }), "{err}");
        assert!(err.to_string().contains("too large"), "{err}");
        // The surface function itself never overflows either: an oversized area is left alone.
        let d = s.active().unwrap();
        let surf = d.doc.layer(d.active_layer.unwrap()).unwrap().surface().unwrap();
        let cr = raw_params(RAW, &json!({"exposure": 1})).unwrap();
        let out = camera_raw_surface(surf, Rect::from_xywh(0, 0, 65536, 65536), &cr, &camera_raw::DevelopInputs::default());
        assert_eq!(out.content_bounds(), surf.content_bounds());
        // A normal document still develops.
        let mut s = session(8);
        s.execute(RAW, json!({"exposure": 1})).unwrap();
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn lens_correction_batch_over_files() {
        let dir = std::env::temp_dir().join(format!("pc-lens-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("in")).unwrap();
        let mut s = session(8);
        s.execute("layer.flattenImage", json!({})).unwrap();
        for k in 0..2 {
            let path = dir.join("in").join(format!("shot{k}.png"));
            crate::file_cmds::save_doc(&s.active().unwrap().doc, path.to_str().unwrap(), None).unwrap();
        }
        let r = s
            .execute(
                LENS_BATCH,
                json!({"input": dir.join("in").to_str().unwrap(), "output": dir.join("out").to_str().unwrap(), "vignetteAmount": 60, "edge": "edgeExtension"}),
            )
            .unwrap();
        assert_eq!(r["files"].as_array().unwrap().len(), 2, "{r}");
        assert!(r["errors"].as_array().unwrap().is_empty());
        assert!(dir.join("out").join("shot0.png").is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "lens_batch_close_tests.rs"]
mod lens_batch_close_tests;
