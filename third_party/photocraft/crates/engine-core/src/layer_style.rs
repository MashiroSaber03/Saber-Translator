//! `layer.layerStyle.*` commands: add/replace layer effects on a layer.

use crate::presets::PresetsExt;
use crate::presets::presets_changed;
use photocraft_color::{BlendMode, Color};
use photocraft_doc::adjust::CurvePoint;
use photocraft_doc::effects::PATTERN_SCALE_RANGE;
use photocraft_doc::{
    Bevel, BevelStyle, BevelTechnique, Contour, Effect, FxCommon, FxPaint, Glow, GlowSource, GlowTechnique, Gradient, GradientStyle, Satin, Shadow, StrokeFx,
    StrokePosition,
};
use serde_json::{Value, json};

use crate::commands::{CommandSpec, parse_blend};
use crate::presets::{always, bad};
use crate::{EngineError, Result, Session};

mod gradient_overlay;

/// Parses a gradient style name (`linear`, `radial`, `angle`, `reflected`, `diamond`).
pub fn gradient_style(s: &str) -> GradientStyle {
    match s.to_ascii_lowercase().as_str() {
        "radial" => GradientStyle::Radial,
        "angle" => GradientStyle::Angle,
        "reflected" => GradientStyle::Reflected,
        "diamond" => GradientStyle::Diamond,
        _ => GradientStyle::Linear,
    }
}

/// A gradient stroke's style name: the five of [`gradient_style`] plus `shapeburst`, which runs the
/// gradient across the stroke's width. `None` for any other name, which the stroke commands
/// refuse ([`check_stroke_style`]) instead of drawing Linear.
fn stroke_gradient_style(s: &str) -> Option<GradientStyle> {
    match s.to_ascii_lowercase().as_str() {
        "linear" => Some(GradientStyle::Linear),
        "radial" => Some(GradientStyle::Radial),
        "angle" => Some(GradientStyle::Angle),
        "reflected" => Some(GradientStyle::Reflected),
        "diamond" => Some(GradientStyle::Diamond),
        "shapeburst" => Some(GradientStyle::ShapeBurst),
        _ => None,
    }
}

/// `Err` when a stroke's `style` is not a gradient style name.
fn check_stroke_style(p: &Value, cmd: &str) -> Result<()> {
    match p.get("style").and_then(Value::as_str) {
        Some(name) if stroke_gradient_style(name).is_none() => {
            Err(bad(cmd, format!("unknown stroke gradient style {name:?} (linear, radial, angle, reflected, diamond or shapeburst)")))
        }
        _ => Ok(()),
    }
}

fn f(p: &Value, k: &str, d: f32) -> f32 {
    p.get(k).and_then(Value::as_f64).map_or(d, |v| v as f32)
}
fn b(p: &Value, k: &str, d: bool) -> bool {
    p.get(k).and_then(Value::as_bool).unwrap_or(d)
}
fn f_of(p: &Value, k: &str) -> Option<f32> {
    p.get(k).and_then(Value::as_f64).map(|v| v as f32)
}
fn b_of(p: &Value, k: &str) -> Option<bool> {
    p.get(k).and_then(Value::as_bool)
}
fn color_of(p: &Value, k: &str) -> Option<Color> {
    match p.get(k) {
        Some(Value::Array(a)) if a.len() >= 3 => {
            Some(Color::rgb(a[0].as_f64().unwrap_or(0.0) as f32, a[1].as_f64().unwrap_or(0.0) as f32, a[2].as_f64().unwrap_or(0.0) as f32))
        }
        Some(Value::String(s)) => {
            let s = s.trim_start_matches('#');
            let h = |i: usize| s.get(i..i + 2).and_then(|x| u8::from_str_radix(x, 16).ok()).map_or(0.0, |v| f32::from(v) / 255.0);
            (s.len() >= 6).then_some(Color::rgb(h(0), h(2), h(4)))
        }
        Some(v @ Value::Object(_)) => serde_json::from_value::<Color>(v.clone())
            .ok()
            .filter(|c| c.c.iter().all(|v| v.is_finite()) && c.alpha.is_finite() && (0.0..=1.0).contains(&c.alpha)),
        _ => None,
    }
}
fn color(p: &Value, k: &str, d: [f32; 3]) -> Color {
    let c = color_of(p, k).map_or(d, |c| c.to_rgb());
    Color::rgb(c[0], c[1], c[2])
}
/// The stops of a two-colour gradient, baked with Photoshop's interpolation when `method` names
/// one (`classic`, `perceptual`, `linear`, `smooth`; `smoothness` 0..=100, default 100 as in
/// Photoshop): the compositors interpolate stops linearly, so the curve becomes dense stops, as on
/// PSD import. Photoshop 27.11's Classic Gradient Overlay eases (t + smoothstep(t)) / 2 between the
/// colours: a straight ramp was up to 12 levels off.
fn gradient_stops(p: &Value, from: Color, to: Color) -> Vec<(f32, Color)> {
    let stops = vec![(0.0, from), (1.0, to)];
    match p.get("method").and_then(Value::as_str).and_then(photocraft_io::GradientMethod::from_name) {
        Some(m) => photocraft_io::bake_gradient(stops, &[0.5], (f(p, "smoothness", 100.0) / 100.0).clamp(0.0, 1.0), m),
        None => stops,
    }
}
/// The gradient of a stroke or overlay's params. Bad `stops` are ignored here, as bad values of
/// any other key are; the commands refuse them first ([`check_gradient_params`]).
fn gradient(p: &Value) -> Gradient {
    let stops = match stops_param(p, "layer.layerStyle").ok().flatten() {
        Some(stops) => stops,
        None => gradient_stops(p, color(p, "from", [0.0; 3]), color(p, "to", [1.0; 3])),
    };
    Gradient {
        stops,
        opacity_stops: opacity_stops_param(p, "layer.layerStyle").ok().flatten().unwrap_or_default(),
        style: gradient_style(p.get("style").and_then(Value::as_str).unwrap_or("linear")),
        angle: f(p, "angle", 90.0),
        scale: (f(p, "scale", 100.0) / 100.0).clamp(0.1, 1.5),
        reverse: b(p, "reverse", false),
        ..Gradient::default()
    }
}

/// `Err` when `stops` or `opacityStops` are present but malformed, so a command refuses them
/// instead of silently keeping the old gradient.
pub fn check_gradient_params(p: &Value, cmd: &str) -> Result<()> {
    stops_param(p, cmd)?;
    opacity_stops_param(p, cmd)?;
    Ok(())
}

/// Most stops a gradient parameter may carry.
const MAX_STOPS: usize = 256;

/// Explicit colour stops (#5177): `"stops": [[position 0..1, "#rrggbb" | [r, g, b]], …]`, at
/// least 2 and at most [`MAX_STOPS`], returned sorted by position. `None` without the key.
fn stops_param(p: &Value, cmd: &str) -> Result<Option<Vec<(f32, Color)>>> {
    let Some(v) = p.get("stops") else { return Ok(None) };
    let bad = |msg: String| EngineError::BadParams { cmd: cmd.into(), msg };
    let a = v.as_array().ok_or_else(|| bad("\"stops\" must be an array of [position, colour]".into()))?;
    if a.len() < 2 {
        return Err(bad("\"stops\" needs at least 2 stops".into()));
    }
    if a.len() > MAX_STOPS {
        return Err(bad(format!("\"stops\": at most {MAX_STOPS} stops")));
    }
    let mut stops = Vec::with_capacity(a.len());
    for (i, s) in a.iter().enumerate() {
        let t = s.get(0).and_then(Value::as_f64).filter(|t| t.is_finite()).ok_or_else(|| bad(format!("\"stops\"[{i}] must be [position 0..1, colour]")))?;
        let c = s.get(1).and_then(|c| color_of(&json!({"c": c}), "c")).ok_or_else(|| bad(format!("\"stops\"[{i}]: no colour (\"#rrggbb\" or [r, g, b])")))?;
        stops.push((t.clamp(0.0, 1.0) as f32, c));
    }
    stops.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(Some(stops))
}

/// Explicit transparency stops: `"opacityStops": [[position 0..1, opacity 0..100], …]`; an empty
/// array means fully opaque. `None` without the key.
fn opacity_stops_param(p: &Value, cmd: &str) -> Result<Option<Vec<(f32, f32)>>> {
    let Some(v) = p.get("opacityStops") else { return Ok(None) };
    let bad = |msg: String| EngineError::BadParams { cmd: cmd.into(), msg };
    let a = v.as_array().ok_or_else(|| bad("\"opacityStops\" must be an array of [position, opacity]".into()))?;
    if a.len() > MAX_STOPS {
        return Err(bad(format!("\"opacityStops\": at most {MAX_STOPS} stops")));
    }
    if a.len() == 1 {
        return Err(bad("\"opacityStops\" needs at least 2 stops (or none)".into()));
    }
    let mut stops = Vec::with_capacity(a.len());
    for (i, s) in a.iter().enumerate() {
        let num = |k: usize| s.get(k).and_then(Value::as_f64).filter(|x| x.is_finite());
        let (t, o) = num(0).zip(num(1)).ok_or_else(|| bad(format!("\"opacityStops\"[{i}] must be [position 0..1, opacity 0..100]")))?;
        stops.push((t.clamp(0.0, 1.0) as f32, (o / 100.0).clamp(0.0, 1.0) as f32));
    }
    stops.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(Some(stops))
}

/// Factory defaults for each effect kind, in the command's parameter units
/// (what the Layer Style dialog starts a new effect from).
pub fn effect_defaults(kind: &str) -> Value {
    match kind {
        "dropShadow" => {
            json!({"blend": "Multiply", "color": "#000000", "opacity": 75, "angle": 120, "useGlobalLight": true, "distance": 5, "spread": 0, "size": 5, "contour": "Linear", "antiAlias": false, "noise": 0, "knocksOut": true})
        }
        "innerShadow" => {
            json!({"blend": "Multiply", "color": "#000000", "opacity": 75, "angle": 120, "useGlobalLight": true, "distance": 5, "choke": 0, "size": 5, "contour": "Linear", "antiAlias": false, "noise": 0})
        }
        "outerGlow" => {
            json!({"blend": "Screen", "opacity": 35, "color": "#ffffff", "technique": "softer", "spread": 0, "size": 7, "range": 50, "contour": "Linear", "antiAlias": false, "noise": 0})
        }
        "innerGlow" => {
            json!({"blend": "Screen", "opacity": 35, "color": "#ffffff", "technique": "softer", "source": "edge", "choke": 0, "size": 7, "range": 50, "contour": "Linear", "antiAlias": false, "noise": 0})
        }
        "stroke" => json!({"size": 1, "position": "inside", "blend": "Normal", "opacity": 100, "overprint": false, "color": "#000000"}),
        "colorOverlay" => json!({"blend": "Normal", "color": "#ff0000", "opacity": 100}),
        "gradientOverlay" => {
            // The reference application's "Gray, White" with the Smooth method (#14900). The page
            // edits the stop list; From/To name the same ends for callers that read them.
            json!({"blend": "Normal", "opacity": 100, "from": "#d7d7d7", "to": "#ffffff", "stops": [[0, "#d7d7d7"], [1, "#ffffff"]], "reverse": false, "style": "linear", "angle": 90, "scale": 100, "method": "smooth", "smoothness": 100})
        }
        "patternOverlay" => json!({"blend": "Normal", "opacity": 100, "pattern": "", "angle": 0, "scale": 100, "link": true}),
        "bevelEmboss" => {
            json!({"style": "inner", "technique": "smooth", "depth": 100, "direction": "up", "size": 5, "soften": 0, "angle": 120, "useGlobalLight": true, "altitude": 30, "glossContour": "Linear", "glossAntiAlias": false, "highlightBlend": "Screen", "highlightColor": "#ffffff", "highlightOpacity": 75, "shadowBlend": "Multiply", "shadowColor": "#000000", "shadowOpacity": 75, "contour": false, "contourName": "Linear", "contourRange": 50, "contourAntiAlias": false})
        }
        "satin" => {
            json!({"blend": "Multiply", "color": "#000000", "opacity": 50, "angle": 90, "distance": 50, "size": 80, "contour": "Linear", "antiAlias": true, "invert": true})
        }
        _ => json!({}),
    }
}

/// A contour preset point: input, output (both `0..=1`) and whether it is a corner.
pub type ContourPoint = (f32, f32, bool);

/// Built-in contour presets, in the order of Photoshop's default contour picker. Each is Photoshop's
/// own curve as measured in Photoshop 27.11 (a Satin of each preset against a Linear one, 38
/// levels per curve, read back through Satin's mirrored lookup — see
/// `photocraft_compose::effects::satin_lut` — and thinned to within 1 %), joined by straight
/// segments (every inner point a corner). Imported PSD contours keep their own points.
pub const CONTOURS: &[(&str, &[ContourPoint])] = &[
    ("Linear", &[(0.0, 0.0, false), (1.0, 1.0, false)]),
    (
        "Cone",
        &[
            (0.0, 0.0, false),
            (0.172, 0.477, true),
            (0.195, 0.555, true),
            (0.266, 0.711, true),
            (0.383, 0.922, true),
            (0.43, 0.969, true),
            (0.477, 0.992, true),
            (0.523, 0.992, true),
            (0.57, 0.969, true),
            (0.664, 0.859, true),
            (0.703, 0.789, true),
            (0.742, 0.711, true),
            (0.836, 0.477, true),
            (0.859, 0.398, true),
            (0.914, 0.266, true),
            (0.945, 0.156, true),
            (0.977, 0.078, true),
            (1.0, 0.0, false),
        ],
    ),
    (
        "Cone - Inverted",
        &[
            (0.0, 1.0, false),
            (0.031, 0.922, true),
            (0.07, 0.789, true),
            (0.172, 0.523, true),
            (0.195, 0.445, true),
            (0.266, 0.289, true),
            (0.383, 0.078, true),
            (0.43, 0.031, true),
            (0.477, 0.008, true),
            (0.523, 0.008, true),
            (0.57, 0.031, true),
            (0.664, 0.141, true),
            (0.703, 0.211, true),
            (0.742, 0.289, true),
            (0.836, 0.523, true),
            (0.859, 0.602, true),
            (0.914, 0.734, true),
            (0.945, 0.844, true),
            (0.977, 0.922, true),
            (1.0, 1.0, false),
        ],
    ),
    (
        "Cove - Deep",
        &[
            (0.0, 0.258, false),
            (0.344, 0.289, true),
            (0.383, 0.297, true),
            (0.477, 0.352, true),
            (0.57, 0.43, true),
            (0.617, 0.484, true),
            (0.664, 0.57, true),
            (0.703, 0.711, true),
            (0.742, 0.906, true),
            (0.773, 1.0, true),
            (1.0, 1.0, false),
        ],
    ),
    (
        "Cove - Shallow",
        &[
            (0.0, 0.0, false),
            (0.008, 0.164, true),
            (0.016, 0.477, true),
            (0.039, 0.508, true),
            (0.172, 0.57, true),
            (0.305, 0.688, true),
            (0.344, 0.734, true),
            (0.477, 0.945, true),
            (0.523, 1.0, true),
            (1.0, 1.0, false),
        ],
    ),
    (
        "Gaussian",
        &[
            (0.0, 0.0, false),
            (0.117, 0.023, true),
            (0.172, 0.055, true),
            (0.234, 0.117, true),
            (0.305, 0.234, true),
            (0.383, 0.414, true),
            (0.523, 0.688, true),
            (0.617, 0.812, true),
            (0.703, 0.891, true),
            (0.805, 0.953, true),
            (1.0, 1.0, false),
        ],
    ),
    (
        "Half Round",
        &[
            (0.0, 0.0, false),
            (0.07, 0.18, true),
            (0.195, 0.445, true),
            (0.266, 0.555, true),
            (0.383, 0.703, true),
            (0.523, 0.828, true),
            (0.617, 0.883, true),
            (0.773, 0.945, true),
            (1.0, 1.0, false),
        ],
    ),
    (
        "Ring",
        &[
            (0.0, 0.0, false),
            (0.031, 0.078, true),
            (0.039, 0.117, true),
            (0.117, 0.383, true),
            (0.172, 0.609, true),
            (0.195, 0.734, true),
            (0.266, 0.953, true),
            (0.305, 1.0, true),
            (0.344, 0.992, true),
            (0.383, 0.922, true),
            (0.43, 0.805, true),
            (0.477, 0.641, true),
            (0.57, 0.281, true),
            (0.617, 0.141, true),
            (0.664, 0.055, true),
            (0.703, 0.016, true),
            (0.742, 0.016, true),
            (0.773, 0.062, true),
            (0.836, 0.234, true),
            (0.859, 0.344, true),
            (0.891, 0.445, true),
            (0.914, 0.547, true),
            (0.945, 0.734, true),
            (0.977, 0.875, true),
            (1.0, 1.0, false),
        ],
    ),
    (
        "Ring - Double",
        &[
            (0.0, 0.0, false),
            (0.055, 0.086, true),
            (0.094, 0.172, true),
            (0.117, 0.242, true),
            (0.172, 0.477, true),
            (0.195, 0.625, true),
            (0.266, 0.891, true),
            (0.305, 0.945, true),
            (0.344, 0.891, true),
            (0.383, 0.695, true),
            (0.43, 0.367, true),
            (0.477, 0.07, true),
            (0.523, 0.047, true),
            (0.57, 0.32, true),
            (0.617, 0.648, true),
            (0.664, 0.867, true),
            (0.703, 0.93, true),
            (0.742, 0.852, true),
            (0.773, 0.641, true),
            (0.805, 0.375, true),
            (0.836, 0.156, true),
            (0.859, 0.031, true),
            (0.891, 0.023, true),
            (0.914, 0.109, true),
            (0.977, 0.703, true),
            (0.984, 0.82, true),
            (1.0, 1.0, false),
        ],
    ),
    (
        "Rolling Slope - Descending",
        &[
            (0.0, 1.0, false),
            (0.008, 1.0, true),
            (0.031, 0.93, true),
            (0.039, 0.883, true),
            (0.07, 0.758, true),
            (0.141, 0.539, true),
            (0.195, 0.406, true),
            (0.266, 0.352, true),
            (0.305, 0.352, true),
            (0.523, 0.57, true),
            (0.57, 0.602, true),
            (0.617, 0.617, true),
            (0.703, 0.602, true),
            (0.742, 0.562, true),
            (0.836, 0.391, true),
            (0.914, 0.211, true),
            (0.945, 0.109, true),
            (0.977, 0.039, true),
            (0.984, 0.008, true),
            (1.0, 0.0, false),
        ],
    ),
    (
        "Rounded Steps",
        &[
            (0.0, 0.234, false),
            (0.031, 0.305, true),
            (0.039, 0.336, true),
            (0.094, 0.43, true),
            (0.141, 0.477, true),
            (0.234, 0.492, true),
            (0.266, 0.516, true),
            (0.305, 0.602, true),
            (0.344, 0.664, true),
            (0.383, 0.711, true),
            (0.477, 0.734, true),
            (0.523, 0.797, true),
            (0.57, 0.898, true),
            (0.617, 0.953, true),
            (0.664, 0.984, true),
            (0.773, 0.984, true),
            (0.836, 0.906, true),
            (0.891, 0.891, true),
            (0.914, 0.898, true),
            (1.0, 1.0, false),
        ],
    ),
    (
        "Sawtooth 1",
        &[
            (0.0, 0.0, false),
            (0.031, 0.047, true),
            (0.195, 0.375, true),
            (0.266, 0.492, true),
            (0.477, 0.047, true),
            (0.523, 0.055, true),
            (0.742, 0.469, true),
            (0.773, 0.445, true),
            (0.914, 0.18, true),
            (0.945, 0.102, true),
            (1.0, 0.0, false),
        ],
    ),
];

/// Names earlier versions offered, still accepted by `contour` params (scripts, saved defaults).
const LEGACY_CONTOURS: &[(&str, &[ContourPoint])] = &[
    ("Cone (Inverted)", &[(0.0, 1.0, false), (0.5, 0.0, false), (1.0, 0.0, false)]),
    ("Domed", &[(0.0, 0.0, false), (0.25, 1.0, false), (0.75, 1.0, false), (1.0, 0.0, false)]),
    ("Domed (Inverted)", &[(0.0, 1.0, false), (0.25, 0.0, false), (0.75, 0.0, false), (1.0, 1.0, false)]),
    ("Diagonal (Descending)", &[(0.0, 1.0, false), (1.0, 0.0, false)]),
];

/// Most points a contour param may carry.
pub const MAX_CONTOUR_POINTS: usize = 64;

fn preset_contour(name: &str, pts: &[ContourPoint]) -> Contour {
    let corners: Vec<bool> = pts.iter().map(|p| p.2).collect();
    Contour::Custom {
        name: name.to_string(),
        points: pts.iter().map(|(input, output, _)| CurvePoint { input: *input, output: *output }).collect(),
        corners: if corners.contains(&true) { corners } else { Vec::new() },
    }
}

/// The built-in contour called `name` (`Linear` is the identity); `None` for
/// names we don't ship, so imported contours are carried rather than clobbered.
pub fn builtin_contour(name: &str) -> Option<Contour> {
    if name.eq_ignore_ascii_case("Linear") {
        return Some(Contour::Linear);
    }
    CONTOURS.iter().skip(1).chain(LEGACY_CONTOURS).find(|(n, _)| *n == name).map(|(n, pts)| preset_contour(n, pts))
}

/// The param naming a contour: `"Linear"` or a built-in preset's name when the contour is that
/// preset, else the curve itself as `{"name", "points": [[input, output], …], "corners": [bool, …]}`
/// (inputs and outputs `0..=1`), so a round trip through the param keeps an imported or edited
/// curve exactly.
pub fn contour_param(c: &Contour) -> Value {
    match c {
        Contour::Linear => json!("Linear"),
        Contour::Custom { name, .. } if builtin_contour(name).as_ref() == Some(c) => json!(name),
        Contour::Custom { name, points, corners } => {
            let pts: Vec<Value> = points.iter().map(|p| json!([short(p.input), short(p.output)])).collect();
            let corners: Vec<bool> = (0..points.len()).map(|i| corners.get(i).copied().unwrap_or(false)).collect();
            json!({"name": name, "points": pts, "corners": corners})
        }
    }
}

/// `x` as the shortest decimal that reads back as the same `f32` (`0.2`, not `0.20000000298…`).
fn short(x: f32) -> Value {
    x.to_string().parse::<f64>().map_or(Value::Null, |v| json!(v))
}

/// The contour a `contour` param names: a built-in preset's name, or a curve object (see
/// [`contour_param`]). `None` for an unknown name or a malformed curve (fewer than two points,
/// more than [`MAX_CONTOUR_POINTS`], non-finite values), so the effect keeps its contour.
/// Points are clamped to `0..=1` and sorted by input; points at the same input collapse.
pub fn contour_from_param(v: &Value) -> Option<Contour> {
    match v {
        Value::String(name) => builtin_contour(name),
        Value::Object(o) => {
            let raw = o.get("points")?.as_array()?;
            if raw.len() < 2 || raw.len() > MAX_CONTOUR_POINTS {
                return None;
            }
            let flags = o.get("corners").and_then(Value::as_array);
            let mut pts: Vec<ContourPoint> = Vec::with_capacity(raw.len());
            for (i, q) in raw.iter().enumerate() {
                let q = q.as_array()?;
                let (x, y) = (q.first()?.as_f64()? as f32, q.get(1)?.as_f64()? as f32);
                if !x.is_finite() || !y.is_finite() {
                    return None;
                }
                let corner = flags.and_then(|f| f.get(i)).and_then(Value::as_bool).unwrap_or(false);
                pts.push((x.clamp(0.0, 1.0), y.clamp(0.0, 1.0), corner));
            }
            pts.sort_by(|a, b| a.0.total_cmp(&b.0));
            pts.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-6);
            if pts.len() < 2 {
                return None;
            }
            let name = o.get("name").and_then(Value::as_str).unwrap_or("Custom");
            Some(preset_contour(name, &pts))
        }
        _ => None,
    }
}

/// The contours of an `.shc` contour preset file (Contour Editor › Load…), as `contour` params.
/// Points are rescaled from the file's `0..=255` levels; unusable curves are skipped.
pub fn contours_from_shc(bytes: &[u8]) -> Result<Vec<Value>> {
    let file = craft_psd::shc::parse(bytes).map_err(|e| EngineError::Other(format!("not a contour file: {e}")))?;
    Ok(file
        .into_iter()
        .filter_map(|c| {
            let v = json!({
                "name": c.name,
                "points": c.points.iter().map(|p| json!([p.input / 255.0, p.output / 255.0])).collect::<Vec<_>>(),
                "corners": c.points.iter().map(|p| !p.continuous).collect::<Vec<_>>(),
            });
            contour_from_param(&v).map(|c| contour_param(&c))
        })
        .collect())
}

/// An `.shc` file holding `contour` (Contour Editor › Save…).
pub fn contour_to_shc(contour: &Contour) -> Result<Vec<u8>> {
    contour_to_shc_all(&[contour])
}

/// An `.shc` file holding every contour of `list` (Save Contours…).
pub fn contour_to_shc_all(list: &[&Contour]) -> Result<Vec<u8>> {
    let file: Vec<craft_psd::shc::ShcContour> = list
        .iter()
        .map(|contour| {
            let (name, points) = match contour {
                Contour::Linear => ("Linear".to_string(), vec![CurvePoint { input: 0.0, output: 0.0 }, CurvePoint { input: 1.0, output: 1.0 }]),
                Contour::Custom { name, points, .. } => (name.clone(), points.clone()),
            };
            let points = points
                .iter()
                .enumerate()
                .map(|(i, p)| craft_psd::shc::ShcPoint { input: p.input * 255.0, output: p.output * 255.0, continuous: !contour.is_corner(i) })
                .collect();
            craft_psd::shc::ShcContour { name, points }
        })
        .collect();
    craft_psd::shc::write(&file).map_err(|e| EngineError::Other(format!("can't write the contour: {e}")))
}

/// A Gradient Overlay with `Gradient::default()` (black to white, straight stops) and no recorded
/// method: what a command that names its own colours or stops starts from.
fn blank_gradient_overlay() -> Effect {
    Effect::GradientOverlay { common: FxCommon::new(BlendMode::Normal, 1.0), gradient: Gradient::default(), dither: false, interpolation: None }
}

/// An effect of `kind` with its factory settings (before params are applied).
fn fresh_effect(kind: &str) -> Option<Effect> {
    let shadow = |inner: bool| Shadow {
        common: FxCommon::new(BlendMode::Multiply, 0.75),
        color: Color::BLACK,
        angle: 120.0,
        use_global_light: true,
        distance: 5.0,
        spread: 0.0,
        size: 5.0,
        contour: Contour::Linear,
        anti_alias: false,
        noise: 0.0,
        knocks_out: !inner,
    };
    // Both glows start at the reference application's white 35 % Size 7 (#14944, #14917).
    let glow = || Glow {
        common: FxCommon::new(BlendMode::Screen, 0.35),
        paint: FxPaint::Color(Color::WHITE),
        technique: GlowTechnique::Softer,
        spread: 0.0,
        size: 7.0,
        contour: Contour::Linear,
        anti_alias: false,
        range: 0.5,
        jitter: 0.0,
        noise: 0.0,
        source: GlowSource::Edge,
    };
    Some(match kind {
        "dropShadow" => Effect::DropShadow(shadow(false)),
        "innerShadow" => Effect::InnerShadow(shadow(true)),
        "outerGlow" => Effect::OuterGlow(glow()),
        "innerGlow" => Effect::InnerGlow(glow()),
        "stroke" => Effect::Stroke(StrokeFx {
            common: FxCommon::new(BlendMode::Normal, 1.0),
            size: 1.0,
            position: StrokePosition::Inside,
            paint: FxPaint::Color(Color::BLACK),
            overprint: false,
        }),
        "colorOverlay" => Effect::ColorOverlay { common: FxCommon::new(BlendMode::Normal, 1.0), color: Color::rgb(1.0, 0.0, 0.0) },
        "gradientOverlay" => {
            // The factory values carry the recorded Smooth method, so build them like the page does.
            let mut fx = blank_gradient_overlay();
            overlay_effect(&mut fx, &effect_defaults(kind));
            fx
        }
        "patternOverlay" => Effect::PatternOverlay {
            common: FxCommon::new(BlendMode::Normal, 1.0),
            name: String::new(),
            id: String::new(),
            scale: 1.0,
            angle: 0.0,
            link: true,
            phase: (0.0, 0.0),
        },
        "satin" => Effect::Satin(Satin {
            common: FxCommon::new(BlendMode::Multiply, 0.5),
            color: Color::BLACK,
            angle: 90.0,
            distance: 50.0,
            size: 80.0,
            contour: Contour::Linear,
            anti_alias: true,
            invert: true,
        }),
        "bevelEmboss" => Effect::BevelEmboss(Bevel {
            enabled: true,
            style: BevelStyle::InnerBevel,
            technique: BevelTechnique::Smooth,
            depth: 1.0,
            up: true,
            size: 5.0,
            soften: 0.0,
            angle: 120.0,
            altitude: 30.0,
            use_global_light: true,
            gloss_contour: Contour::Linear,
            gloss_anti_alias: false,
            highlight: FxCommon::new(BlendMode::Screen, 0.75),
            highlight_color: Color::WHITE,
            shadow: FxCommon::new(BlendMode::Multiply, 0.75),
            shadow_color: Color::BLACK,
            contour: None,
            texture: None,
        }),
        _ => return None,
    })
}

/// Edits an existing gradient in place: explicit `stops` / `opacityStops` replace the lists;
/// otherwise only the end colours and geometry change, and intermediate stops, opacity stops,
/// alignment and offset survive a round trip.
fn overlay_gradient(g: &mut Gradient, p: &Value) {
    if let Some(stops) = stops_param(p, "layer.layerStyle").ok().flatten() {
        g.stops = stops;
    }
    if let Some(os) = opacity_stops_param(p, "layer.layerStyle").ok().flatten() {
        g.opacity_stops = os;
    }
    // A method rebuilds the gradient from its end colours (the stops between are the old curve).
    if p.get("stops").is_none() && p.get("method").and_then(Value::as_str).is_some_and(|m| photocraft_io::GradientMethod::from_name(m).is_some()) {
        let ends = (g.stops.first().map(|s| s.1), g.stops.last().map(|s| s.1));
        let from = color_of(p, "from").or(ends.0).unwrap_or(Color::BLACK);
        let to = color_of(p, "to").or(ends.1).unwrap_or(Color::WHITE);
        g.stops = gradient_stops(p, from, to);
    }
    if let Some(c) = color_of(p, "from")
        && let Some(first) = g.stops.first_mut()
    {
        first.1 = c;
    }
    if let Some(c) = color_of(p, "to")
        && let Some(last) = g.stops.last_mut()
    {
        last.1 = c;
    }
    if let Some(s) = p.get("style").and_then(Value::as_str) {
        g.style = gradient_style(s);
    }
    if let Some(x) = f_of(p, "angle") {
        g.angle = x;
    }
    if let Some(x) = f_of(p, "scale") {
        g.scale = (x / 100.0).clamp(0.1, 1.5);
    }
    if let Some(x) = b_of(p, "reverse") {
        g.reverse = x;
    }
    // The gradient's centre as a fraction of the layer's bounds, `[x, y]` (0: centred); a drag on
    // the image with the Layer Style dialog on the page moves it (#10763).
    if let Some(a) = p.get("offset").and_then(Value::as_array)
        && let (Some(x), Some(y)) = (a.first().and_then(Value::as_f64), a.get(1).and_then(Value::as_f64))
        && x.is_finite()
        && y.is_finite()
    {
        g.offset = (x.clamp(-4.0, 4.0) as f32, y.clamp(-4.0, 4.0) as f32);
    }
}

/// Applies the params present in `p` onto an existing effect, in the command's
/// parameter units. Absent (or unparseable) keys leave the effect unchanged, so
/// a dialog round trip never touches what it doesn't model: an imported
/// gradient stroke keeps its gradient while its opacity is edited.
fn overlay_color(p: &Value, k: &str, c: &mut Color) {
    if let Some(x) = color_of(p, k) {
        *c = x;
    }
}

fn overlay_contour(p: &Value, key: &str, c: &mut Contour) {
    if let Some(x) = p.get(key).and_then(contour_from_param) {
        *c = x;
    }
}

fn overlay_bool(p: &Value, key: &str, b: &mut bool) {
    if let Some(x) = b_of(p, key) {
        *b = x;
    }
}

fn overlay_common(c: &mut FxCommon, p: &Value) {
    if let Some(x) = b_of(p, "enabled") {
        c.enabled = x;
    }
    if let Some(x) = p.get("blend").and_then(Value::as_str).and_then(parse_blend) {
        c.blend = x;
    }
    if let Some(x) = f_of(p, "opacity") {
        c.opacity = (x / 100.0).clamp(0.0, 1.0);
    }
}

/// The Inner Shadow page's typed ranges (#14940): Distance 0..30000 px, Size 0..250 px and an
/// Angle of -360..360. `layer.layerStyle.innerShadow` follows them, as the epic's measured
/// clamping table says; the Drop Shadow page's own ranges are #14893.
const INNER_DISTANCE_RANGE: (f32, f32) = (0.0, 30_000.0);
const INNER_SIZE_RANGE: (f32, f32) = (0.0, 250.0);
const INNER_ANGLE_RANGE: (f32, f32) = (-360.0, 360.0);

/// The angle Photoshop stores for an Inner Shadow typed past half a turn: 200 becomes -160 and
/// -200 becomes 160 (#14940). An angle already inside -180..180 is kept exactly, so in-range
/// params, imported PSD values and the shared light angle stay as they were (a plain
/// `rem_euclid` would move a stored 180 to -180).
fn inner_shadow_angle(a: f32) -> f32 {
    let a = a.clamp(INNER_ANGLE_RANGE.0, INNER_ANGLE_RANGE.1);
    if (-180.0..=180.0).contains(&a) { a } else { (a + 180.0).rem_euclid(360.0) - 180.0 }
}

fn overlay_shadow(s: &mut Shadow, p: &Value, inner: bool) {
    overlay_common(&mut s.common, p);
    overlay_color(p, "color", &mut s.color);
    if let Some(x) = f_of(p, "angle") {
        s.angle = if inner { inner_shadow_angle(x) } else { x };
    }
    if let Some(x) = b_of(p, "useGlobalLight") {
        s.use_global_light = x;
    }
    if let Some(x) = f_of(p, "distance") {
        s.distance = if inner { x.clamp(INNER_DISTANCE_RANGE.0, INNER_DISTANCE_RANGE.1) } else { x };
    }
    if let Some(x) = f_of(p, if inner { "choke" } else { "spread" }) {
        s.spread = (x / 100.0).clamp(0.0, 1.0);
    }
    if let Some(x) = f_of(p, "size") {
        s.size = if inner { x.clamp(INNER_SIZE_RANGE.0, INNER_SIZE_RANGE.1) } else { x };
    }
    overlay_contour(p, "contour", &mut s.contour);
    overlay_bool(p, "antiAlias", &mut s.anti_alias);
    if let Some(x) = f_of(p, "noise") {
        s.noise = (x / 100.0).clamp(0.0, 1.0);
    }
    if !inner && let Some(x) = b_of(p, "knocksOut") {
        s.knocks_out = x;
    }
}

fn overlay_glow(g: &mut Glow, p: &Value, inner: bool) {
    overlay_common(&mut g.common, p);
    if let Some(c) = color_of(p, "color") {
        g.paint = FxPaint::Color(c);
    }
    if let Some(t) = p.get("technique").and_then(Value::as_str) {
        g.technique = if t == "precise" { GlowTechnique::Precise } else { GlowTechnique::Softer };
    }
    if let Some(x) = f_of(p, if inner { "choke" } else { "spread" }) {
        g.spread = (x / 100.0).clamp(0.0, 1.0);
    }
    if let Some(x) = f_of(p, "size") {
        g.size = x;
    }
    overlay_contour(p, "contour", &mut g.contour);
    overlay_bool(p, "antiAlias", &mut g.anti_alias);
    if let Some(x) = f_of(p, "range") {
        g.range = (x / 100.0).clamp(0.01, 1.0);
    }
    if let Some(x) = f_of(p, "noise") {
        g.noise = (x / 100.0).clamp(0.0, 1.0);
    }
    if inner && let Some(s) = p.get("source").and_then(Value::as_str) {
        g.source = if s == "center" { GlowSource::Center } else { GlowSource::Edge };
    }
}

fn overlay_stroke(s: &mut StrokeFx, p: &Value) {
    overlay_common(&mut s.common, p);
    if let Some(x) = f_of(p, "size") {
        s.size = x;
    }
    if let Some(pos) = p.get("position").and_then(Value::as_str) {
        s.position = match pos {
            "inside" => StrokePosition::Inside,
            "center" => StrokePosition::Center,
            _ => StrokePosition::Outside,
        };
    }
    overlay_bool(p, "overprint", &mut s.overprint);
    let style = p.get("style").and_then(Value::as_str).and_then(stroke_gradient_style);
    if p.get("from").is_some() || p.get("stops").is_some() {
        let mut g = gradient(p);
        g.style = style.unwrap_or(g.style);
        s.paint = FxPaint::Gradient(g);
    } else if let Some(c) = color_of(p, "color") {
        s.paint = FxPaint::Color(c);
    } else if let (FxPaint::Gradient(g), Some(style)) = (&mut s.paint, style) {
        g.style = style;
    }
}

fn overlay_pattern(fx: &mut Effect, p: &Value) {
    let Effect::PatternOverlay { common, name, id, scale, angle, link, phase } = fx else { return };
    overlay_common(common, p);
    if let Some(x) = p.get("pattern").and_then(Value::as_str) {
        *name = x.to_string();
        *id = String::new();
    }
    if let Some(x) = f_of(p, "scale") {
        *scale = (x / 100.0).clamp(PATTERN_SCALE_RANGE.0, PATTERN_SCALE_RANGE.1);
    }
    if let Some(x) = f_of(p, "angle") {
        *angle = x;
    }
    if let Some(x) = b_of(p, "link") {
        *link = x;
    }
    if let Some(x) = f_of(p, "phaseX") {
        phase.0 = x;
    }
    if let Some(x) = f_of(p, "phaseY") {
        phase.1 = x;
    }
}

fn overlay_satin(s: &mut Satin, p: &Value) {
    overlay_common(&mut s.common, p);
    overlay_color(p, "color", &mut s.color);
    if let Some(x) = f_of(p, "angle") {
        s.angle = x;
    }
    if let Some(x) = f_of(p, "distance") {
        s.distance = x;
    }
    if let Some(x) = f_of(p, "size") {
        s.size = x;
    }
    if let Some(x) = b_of(p, "invert") {
        s.invert = x;
    }
    overlay_contour(p, "contour", &mut s.contour);
    overlay_bool(p, "antiAlias", &mut s.anti_alias);
}

/// Edit commands use the page's ranges. Preset construction keeps the stored values.
fn clamp_satin_edit(fx: &mut Effect, opening: Option<[f32; 3]>) {
    let Effect::Satin(satin) = fx else { return };
    let [angle, distance, size] = opening.map_or([None; 3], |values| values.map(Some));
    for (value, before, lo, hi) in [(&mut satin.angle, angle, -360.0, 360.0), (&mut satin.distance, distance, 1.0, 250.0), (&mut satin.size, size, 0.0, 250.0)]
    {
        // A dialog can send its displayed value back unchanged alongside a PSD snapshot.
        if before != Some(*value) {
            *value = value.clamp(lo, hi);
        }
    }
}

fn overlay_bevel(bv: &mut Bevel, p: &Value) {
    if let Some(x) = b_of(p, "enabled") {
        bv.enabled = x;
    }
    if let Some(s) = p.get("style").and_then(Value::as_str) {
        bv.style = match s {
            "outer" => BevelStyle::OuterBevel,
            "emboss" => BevelStyle::Emboss,
            "pillow" => BevelStyle::PillowEmboss,
            "stroke" => BevelStyle::StrokeEmboss,
            _ => BevelStyle::InnerBevel,
        };
    }
    if let Some(t) = p.get("technique").and_then(Value::as_str) {
        bv.technique = match t {
            "chiselHard" => BevelTechnique::ChiselHard,
            "chiselSoft" => BevelTechnique::ChiselSoft,
            _ => BevelTechnique::Smooth,
        };
    }
    if let Some(x) = f_of(p, "depth") {
        bv.depth = x / 100.0;
    }
    if let Some(d) = p.get("direction").and_then(Value::as_str) {
        bv.up = d != "down";
    }
    if let Some(x) = f_of(p, "size") {
        bv.size = x;
    }
    if let Some(x) = f_of(p, "soften") {
        bv.soften = x;
    }
    if let Some(x) = f_of(p, "angle") {
        bv.angle = x;
    }
    if let Some(x) = f_of(p, "altitude") {
        bv.altitude = x;
    }
    if let Some(x) = b_of(p, "useGlobalLight") {
        bv.use_global_light = x;
    }
    overlay_contour(p, "glossContour", &mut bv.gloss_contour);
    overlay_bool(p, "glossAntiAlias", &mut bv.gloss_anti_alias);
    if let Some(blend) = p.get("highlightBlend").and_then(Value::as_str).and_then(parse_blend) {
        bv.highlight.blend = blend;
    }
    if let Some(blend) = p.get("shadowBlend").and_then(Value::as_str).and_then(parse_blend) {
        bv.shadow.blend = blend;
    }
    overlay_color(p, "highlightColor", &mut bv.highlight_color);
    overlay_color(p, "shadowColor", &mut bv.shadow_color);
    if let Some(x) = f_of(p, "highlightOpacity") {
        bv.highlight.opacity = (x / 100.0).clamp(0.0, 1.0);
    }
    if let Some(x) = f_of(p, "shadowOpacity") {
        bv.shadow.opacity = (x / 100.0).clamp(0.0, 1.0);
    }
    match b_of(p, "contour") {
        Some(false) => bv.contour = None,
        Some(true) if bv.contour.is_none() => bv.contour = Some(photocraft_doc::BevelContour::default()),
        _ => {}
    }
    if let Some(c) = &mut bv.contour {
        overlay_contour(p, "contourName", &mut c.contour);
        if let Some(x) = f_of(p, "contourRange") {
            c.range = (x / 100.0).clamp(0.01, 1.0);
        }
        overlay_bool(p, "contourAntiAlias", &mut c.anti_alias);
    }
    if let Some(t) = p.get("texture").and_then(Value::as_str).filter(|t| !t.is_empty()) {
        bv.texture = Some(photocraft_doc::BevelTexture {
            name: t.to_string(),
            id: t.to_string(),
            scale: (f(p, "textureScale", 100.0) / 100.0).clamp(PATTERN_SCALE_RANGE.0, PATTERN_SCALE_RANGE.1),
            depth: (f(p, "textureDepth", 100.0) / 100.0).clamp(-10.0, 10.0),
            invert: b(p, "textureInvert", false),
            link: b(p, "textureLink", true),
            phase: (0.0, 0.0),
        });
    }
}

pub fn overlay_effect(fx: &mut Effect, p: &Value) {
    if crate::commands::check_f32_values("layer.layerStyle", p).is_err() {
        return;
    }
    match fx {
        Effect::DropShadow(s) => overlay_shadow(s, p, false),
        Effect::InnerShadow(s) => overlay_shadow(s, p, true),
        Effect::OuterGlow(g) => overlay_glow(g, p, false),
        Effect::InnerGlow(g) => overlay_glow(g, p, true),
        Effect::Stroke(s) => overlay_stroke(s, p),
        Effect::ColorOverlay { common, color } => {
            overlay_common(common, p);
            overlay_color(p, "color", color);
        }
        Effect::GradientOverlay { common, gradient, dither, interpolation } => {
            overlay_common(common, p);
            gradient_overlay::overlay(gradient, interpolation, p);
            if let Some(x) = b_of(p, "dither") {
                *dither = x;
            }
        }
        Effect::PatternOverlay { .. } => overlay_pattern(fx, p),
        Effect::Satin(s) => overlay_satin(s, p),
        Effect::BevelEmboss(bv) => overlay_bevel(bv, p),
    }
}

/// Builds an effect of `kind` from JSON params (Photoshop units: opacity,
/// spread, range in percent; sizes in px; angles in degrees).
pub fn effect_from_params(kind: &str, p: &Value) -> Option<Effect> {
    crate::commands::check_f32_values("layer.layerStyle", p).ok()?;
    // A Gradient Overlay given its own colours or stops keeps today's straight stops unless the
    // params pick a method; only the factory one (#14900) starts from the Smooth grey to white.
    let mut fx =
        if kind == "gradientOverlay" && ["from", "to", "stops"].iter().any(|k| p.get(k).is_some()) { blank_gradient_overlay() } else { fresh_effect(kind)? };
    overlay_effect(&mut fx, p);
    Some(fx)
}

/// The effect's kind as the commands and dialog name it.
pub fn kind_of(e: &Effect) -> &'static str {
    match e {
        Effect::DropShadow(_) => "dropShadow",
        Effect::InnerShadow(_) => "innerShadow",
        Effect::OuterGlow(_) => "outerGlow",
        Effect::InnerGlow(_) => "innerGlow",
        Effect::Stroke(_) => "stroke",
        Effect::ColorOverlay { .. } => "colorOverlay",
        Effect::GradientOverlay { .. } => "gradientOverlay",
        Effect::PatternOverlay { .. } => "patternOverlay",
        Effect::Satin(_) => "satin",
        Effect::BevelEmboss(_) => "bevelEmboss",
    }
}

fn same_kind(a: &Effect, b: &Effect) -> bool {
    std::mem::discriminant(a) == std::mem::discriminant(b)
}

/// Kinds a layer can hold several of, as the Layer Style dialog's "+" adds them (PSD keeps them
/// in a `…Multi` list). The other kinds have one instance per layer.
pub(crate) fn allows_several(e: &Effect) -> bool {
    matches!(e, Effect::Stroke(_) | Effect::DropShadow(_) | Effect::InnerShadow(_) | Effect::ColorOverlay { .. } | Effect::GradientOverlay { .. })
}

/// Upper bound on the effects one `layer.layerStyle.replace` call accepts, so an
/// automation mistake can't ask for an unbounded document change.
const MAX_EFFECTS: usize = 256;

/// The most strokes `add` puts on one layer: the Layer Style dialog's limit (#15140).
pub(crate) const MAX_STROKES: usize = 10;

/// Applies blending options, effects, and shared light changes in one history step.
/// Each entry builds an effect from `params`, or edits the snapshot it carried
/// (`fx`: the effect JSON as the dialog loaded it, kept verbatim for everything the
/// dialog doesn't model) with the params present. Unknown kinds, kind/snapshot
/// mismatches and malformed snapshots are errors, never panics.
fn replace_effects(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "layer.layerStyle.replace";
    crate::commands::check_f32_values(CMD, p)?;
    let id = crate::commands::layer_param(s, p)?;
    let entries = p.get("effects").and_then(Value::as_array).ok_or_else(|| bad(CMD, "need `effects`: [{kind, params, fx?}]"))?;
    if entries.len() > MAX_EFFECTS {
        return Err(bad(CMD, format!("at most {MAX_EFFECTS} effects")));
    }
    let mut list = Vec::with_capacity(entries.len());
    let mut pats = Vec::new();
    for e in entries {
        let kind = e.get("kind").and_then(Value::as_str).ok_or_else(|| bad(CMD, "each effect needs a `kind` string"))?;
        let mut params = match e.get("params") {
            None | Some(Value::Null) => json!({}),
            Some(Value::Object(_)) => e.get("params").cloned().unwrap_or_default(),
            Some(_) => return Err(bad(CMD, "`params` must be an object")),
        };
        let fx = match e.get("fx") {
            Some(fx_json) => {
                let mut fx: Effect = serde_json::from_value(fx_json.clone()).map_err(|err| bad(CMD, format!("bad effect snapshot: {err}")))?;
                if kind_of(&fx) != kind {
                    return Err(bad(CMD, format!("effect snapshot is a {}, not `{kind}`", kind_of(&fx))));
                }
                if let Effect::GradientOverlay { gradient, interpolation, .. } = &fx {
                    let stops = interpolation.as_ref().map_or(&gradient.stops, |s| &s.stops);
                    if exact_stops(&params).as_ref() == Some(stops)
                        && let Some(o) = params.as_object_mut()
                    {
                        o.remove("stops");
                    }
                    let opacity = interpolation.as_ref().filter(|s| !s.opacity_stops.is_empty()).map_or(&gradient.opacity_stops, |s| &s.opacity_stops);
                    if opacity_stops_param(&params, CMD).ok().flatten().as_ref() == Some(opacity)
                        && let Some(o) = params.as_object_mut()
                    {
                        o.remove("opacityStops");
                    }
                }
                check_gradient_params(&params, CMD)?;
                if kind == "stroke" {
                    check_stroke_style(&params, CMD)?;
                }
                let opening = if let Effect::Satin(satin) = &fx { Some([satin.angle, satin.distance, satin.size]) } else { None };
                overlay_effect(&mut fx, &params);
                clamp_satin_edit(&mut fx, opening);
                fx
            }
            None => {
                check_gradient_params(&params, CMD)?;
                if kind == "stroke" {
                    check_stroke_style(&params, CMD)?;
                }
                let mut fx = effect_from_params(kind, &params).ok_or_else(|| bad(CMD, format!("unknown effect {kind}")))?;
                clamp_satin_edit(&mut fx, None);
                fx
            }
        };
        let (fx, pat) = crate::pattern_cmds::resolve_effect(s, fx)?;
        if let Some(pat) = pat {
            pats.push(pat);
        }
        list.push(fx);
    }
    let options = |key: &str| match p.get(key) {
        None => Ok(None),
        Some(value) if value.is_object() => Ok(Some(value)),
        Some(_) => Err(bad(CMD, format!("`{key}` must be an object"))),
    };
    let blending = options("blendingOptions")?;
    let light = options("globalLight")?
        .map(|params| {
            let current = s.active().ok_or(EngineError::NoDocument)?.doc.global_light;
            crate::layer_menu_cmds::global_light_params(current, params)
        })
        .transpose()?;
    let count = list.len();
    let label = if blending.is_some() || light.is_some() {
        "Layer Style"
    } else if list.is_empty() {
        "Clear Layer Style"
    } else {
        "Edit Layer Style"
    };
    s.edit(label, |doc, _| {
        if let Some(params) = blending {
            crate::layer_menu_cmds::apply_blending_options(doc, id, params)?;
        }
        if let Some(light) = light {
            doc.global_light = light;
        }
        for pat in &pats {
            crate::pattern_cmds::ensure_in_doc(doc, pat);
        }
        let mode = doc.mode;
        if !list.is_empty() {
            crate::extra_cmds::background_to_layer(doc, id);
        }
        let l = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        // The list's master switch (`layer.setEffectsVisible`, the Layers panel's "Effects" eye)
        // survives the edit: the dialog models per-effect state, not the switch (#3648). A layer
        // with no effects yet still has the default `enabled: true`, so its style shows.
        l.effects.items = list.into_iter().map(|e| e.in_mode(mode)).collect();
        Ok(())
    })?;
    Ok(json!({ "layer": id.0, "effects": count }))
}

fn set_effect(s: &mut Session, p: &Value, kind: &str) -> Result<Value> {
    crate::commands::check_f32_values(&format!("layer.layerStyle.{kind}"), p)?;
    check_gradient_params(p, &format!("layer.layerStyle.{kind}"))?;
    if kind == "stroke" {
        check_stroke_style(p, &format!("layer.layerStyle.{kind}"))?;
    }
    let mut fx = effect_from_params(kind, p).ok_or_else(|| EngineError::Other(format!("unknown effect {kind}")))?;
    clamp_satin_edit(&mut fx, None);
    let (fx, pattern) = crate::pattern_cmds::resolve_effect(s, fx)?;
    let label = format!("Layer Style: {}", fx.label());
    let add = b(p, "add", false);
    let id = crate::commands::layer_param(s, p)?;
    s.edit(&label, |doc, _| {
        if let Some(pat) = &pattern {
            crate::pattern_cmds::ensure_in_doc(doc, pat);
        }
        // Colours in the document's mode, as Image › Mode keeps them.
        let fx = fx.in_mode(doc.mode);
        crate::extra_cmds::background_to_layer(doc, id);
        let l = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        // Adding or replacing one effect leaves the list's master switch alone (#3648); a fresh
        // effects list already has the default `enabled: true`, so a first effect still shows.
        match l.effects.items.iter_mut().find(|e| same_kind(e, &fx)) {
            Some(slot) if !add => *slot = fx,
            _ => {
                // A new stroke stops at ten, as the dialog's "+" does (#15140). A layer that
                // already holds more (from a file or a script) keeps them; editing one still works.
                if matches!(fx, Effect::Stroke(_)) && l.effects.items.iter().filter(|e| matches!(e, Effect::Stroke(_))).count() >= MAX_STROKES {
                    return Err(bad(&format!("layer.layerStyle.{kind}"), format!("a layer takes at most {MAX_STROKES} strokes")));
                }
                l.effects.items.push(fx);
            }
        }
        Ok(())
    })?;
    Ok(json!({ "layer": id.0 }))
}

/// Stores the user default for one effect kind ("Make Default" in the Layer Style dialog).
fn make_default(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "layer.layerStyle.makeDefault";
    let kind = req_str_kind(p, CMD)?;
    let params = match p.get("params") {
        Some(v) if v.is_object() => v.clone(),
        _ => return Err(bad(CMD, "`params` must be an object")),
    };
    crate::commands::check_f32_values(CMD, &params)?;
    s.presets_mut().layer_defaults.insert(kind.to_string(), params);
    presets_changed(s);
    Ok(json!({"kind": kind}))
}

/// The user default for one effect kind, else its factory defaults.
fn default_for(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "layer.layerStyle.defaultFor";
    let kind = req_str_kind(p, CMD)?;
    match s.presets().layer_defaults.get(kind) {
        Some(v) if v.is_object() => Ok(json!({"params": v, "user": true})),
        _ => Ok(json!({"params": effect_defaults(kind), "user": false})),
    }
}

fn req_str_kind<'a>(p: &'a Value, cmd: &str) -> Result<&'a str> {
    let kind = p.get("kind").and_then(Value::as_str).ok_or_else(|| bad(cmd, "need `kind`"))?;
    if effect_from_params(kind, &Value::Null).is_none() {
        return Err(bad(cmd, format!("unknown effect {kind}")));
    }
    Ok(kind)
}

fn has_layer(s: &Session) -> std::result::Result<(), String> {
    let d = s.active().ok_or("no document open")?;
    d.active_layer.filter(|id| d.doc.layer(*id).is_some()).map(|_| ()).ok_or_else(|| "no active layer".into())
}

macro_rules! style_cmd {
    ($kind:literal, $label:literal, $params:literal) => {
        CommandSpec {
            id: concat!("layer.layerStyle.", $kind),
            label: $label,
            menu: &["Layer", "Layer Style"],
            shortcut: None,
            params: $params,
            enabled: has_layer,
            run: |s, p| set_effect(s, p, $kind),
            journal: true,
        }
    };
}

/// The `layer.layerStyle.*` command specs.
pub fn specs() -> Vec<CommandSpec> {
    vec![
        style_cmd!(
            "dropShadow",
            "Drop Shadow…",
            r##"{"enabled":bool,"color":"#rrggbb","opacity":0..100=75,"blend":str="multiply","angle":deg=120,"useGlobalLight":bool,"distance":px=5,"spread":0..100,"size":px=5,"contour":"Linear|Cone|Cone - Inverted|Cove - Deep|Cove - Shallow|Gaussian|Half Round|Ring|Ring - Double|Rolling Slope - Descending|Rounded Steps|Sawtooth 1"|{"name":str,"points":[[in 0..1,out 0..1],…],"corners":[bool,…]}="Linear","antiAlias":bool,"noise":0..100,"knocksOut":bool,"add":bool,"layer":id}"##
        ),
        style_cmd!(
            "innerShadow",
            "Inner Shadow…",
            r##"{"color":"#rrggbb","opacity":0..100=75,"blend":str,"angle":-360..360 (clamped, then wrapped into -180..180: 400 -> 0; the shared light angle of layer.layerStyle.globalLight only wraps: 400 -> 40),"distance":0..30000,"choke":0..100,"size":0..250,"contour":name|curve,"antiAlias":bool,"noise":0..100,"add":bool}"##
        ),
        style_cmd!(
            "outerGlow",
            "Outer Glow…",
            r##"{"layer":id|name|reference? (default: active layer),"enabled":bool=true,"color":"#rrggbb"|[r,g,b]|color?,"opacity":0..100=35,"blend":str="screen","technique":"softer|precise","spread":0..100,"size":px,"range":1..100=50,"contour":name|curve,"antiAlias":bool,"noise":0..100,"add":bool}"##
        ),
        style_cmd!(
            "innerGlow",
            "Inner Glow…",
            r##"{"layer":id|name|reference? (default: active layer),"enabled":bool=true,"color":"#rrggbb"|[r,g,b]|color?,"opacity":0..100=35,"blend":str="screen","technique":"softer|precise","source":"edge|center","choke":0..100,"size":px,"range":1..100=50,"contour":name|curve,"antiAlias":bool,"noise":0..100,"add":bool}"##
        ),
        style_cmd!(
            "stroke",
            "Stroke…",
            r##"{"size":px=1,"position":"inside|outside|center","color":"#rrggbb","from":"#rrggbb","to":"#rrggbb","method":"classic|perceptual|linear|smooth"?,"smoothness":0..100=100,"style":str,"angle":deg,"opacity":0..100,"blend":str,"overprint":bool,"add":bool}"##
        ),
        style_cmd!(
            "colorOverlay",
            "Color Overlay…",
            r##"{"layer":id|name|reference? (default: active layer),"enabled":bool=true,"color":"#rrggbb"|[r,g,b]|color?,"opacity":0..100=100,"blend":str,"add":bool}"##
        ),
        style_cmd!(
            "gradientOverlay",
            "Gradient Overlay…",
            r##"{"from":"#rrggbb","to":"#rrggbb","stops":[[0..1,"#rrggbb"],.]? (2..256 source stops),"opacityStops":[[0..1,0..100],.]?,"method":"classic|perceptual|linear|smooth|custom"? (Photoshop's interpolation; omitted on new effects: straight stops; edits retain the recorded method; custom uses straight stops),"smoothness":0..100=100,"style":"linear|radial|angle|reflected|diamond","angle":deg=90,"scale":10..150=100,"offset":[x,y]? (fractions of the layer bounds; [0,0] is centered),"reverse":bool,"dither":bool,"opacity":0..100,"blend":str,"add":bool,"enabled":bool=true,"layer":id|name|{"name":str}|{"background":true}|{"index":index}|{"ordinal":str}?}"##
        ),
        style_cmd!(
            "patternOverlay",
            "Pattern Overlay…",
            r##"{"pattern":id|name?=first library pattern,"opacity":0..100=100,"blend":str,"scale":1..1000=100,"angle":deg=0,"link":bool=true,"phaseX":px,"phaseY":px,"add":bool,"enabled":bool=true,"layer":id|name}"##
        ),
        style_cmd!(
            "bevelEmboss",
            "Bevel & Emboss…",
            r##"{"layer":id|name|reference? (default: active layer),"enabled":bool=true,"style":"inner|outer|emboss|pillow|stroke","technique":"smooth|chiselHard|chiselSoft","contour":bool,"contourName":name|curve,"contourRange":1..100=50,"contourAntiAlias":bool,"glossContour":name|curve,"glossAntiAlias":bool,"highlightBlend":str,"highlightColor":"#rrggbb"|[r,g,b]|color?,"highlightOpacity":0..100,"shadowBlend":str,"shadowColor":"#rrggbb"|[r,g,b]|color?,"shadowOpacity":0..100,"texture":pattern id|name?,"textureScale":1..1000=100,"textureDepth":-1000..1000=100,"textureInvert":bool,"textureLink":bool=true,"depth":1..1000=100,"direction":"up|down","size":px=5,"soften":px,"angle":deg,"altitude":deg,"useGlobalLight":bool=true,"add":bool}"##
        ),
        style_cmd!(
            "satin",
            "Satin…",
            r##"{"layer":id|name|reference? (default: active layer),"enabled":bool=true,"color":"#rrggbb","opacity":0..100=50,"blend":str,"angle":deg,"distance":px,"size":px,"contour":name|curve,"antiAlias":bool=true,"invert":bool,"add":bool}"##
        ),
        CommandSpec {
            id: "layer.layerStyle.replace",
            label: "Edit Layer Style",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id,"blendingOptions":{…layer.layerStyle.blendingOptions params…}?,"globalLight":{"angle":deg?,"altitude":deg?}?,"effects":[{"kind":"dropShadow|innerShadow|outerGlow|innerGlow|stroke|colorOverlay|gradientOverlay|patternOverlay|satin|bevelEmboss","params":{…layer.layerStyle.<kind> params…},"fx":<effect snapshot carried through the Layer Style dialog, optional>}]} (replaces the layer's whole effect list and applies optional blending and light settings in one history state; an entry with `fx` edits that effect with the params present, one without builds from params)"##,
            enabled: has_layer,
            run: replace_effects,
            journal: true,
        },
        CommandSpec {
            id: "layer.layerStyle.makeDefault",
            label: "Make Layer Style Default",
            menu: &[],
            shortcut: None,
            params: r##"{"kind":"stroke|dropShadow|innerShadow|outerGlow|innerGlow|colorOverlay|gradientOverlay|patternOverlay|satin|bevelEmboss","params":{…param set…}} (stores the user default the Layer Style dialog's Reset to Default restores)"##,
            enabled: always,
            run: make_default,
            journal: false,
        },
        CommandSpec {
            id: "layer.layerStyle.defaultFor",
            label: "Layer Style Default",
            menu: &[],
            shortcut: None,
            params: r##"{"kind":str} → {"params":{…},"user":bool} (the saved user default, else the factory defaults)"##,
            enabled: always,
            run: default_for,
            journal: false,
        },
        CommandSpec {
            id: "layer.layerStyle.clear",
            label: "Clear Layer Style",
            menu: &["Layer", "Layer Style"],
            shortcut: None,
            params: r##"{"layer":id? (no layer: every selected layer that has a style),"effect":index? (only that effect of "layer", as an effect row dropped on the Layers panel's Delete button)}"##,
            enabled: has_layer,
            run: |s, p| {
                if let Some(effect) = p.get("effect").filter(|v| !v.is_null()) {
                    return delete_effect(s, p, effect);
                }
                let ids = crate::extra_cmds::style_targets(s, p, |l| !l.effects.items.is_empty())?;
                s.edit("Clear Layer Style", |doc, _| {
                    for id in ids {
                        let l = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
                        l.effects = photocraft_doc::Effects { enabled: true, ..Default::default() };
                    }
                    Ok(())
                })?;
                Ok(Value::Null)
            },
            journal: true,
        },
    ]
}

/// `layer.layerStyle.clear` with an `effect` index: deletes that one effect of `layer` (the active
/// layer without one), as Photoshop does for an effect row dropped on the Delete button.
fn delete_effect(s: &mut Session, p: &Value, effect: &Value) -> Result<Value> {
    const CMD: &str = "layer.layerStyle.clear";
    let index = effect.as_u64().and_then(|i| usize::try_from(i).ok()).ok_or_else(|| bad(CMD, "`effect` must be an effect index"))?;
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let id = match p.get("layer").filter(|v| !v.is_null()) {
        Some(v) => photocraft_doc::LayerId(v.as_u64().ok_or_else(|| bad(CMD, "`layer` must be a layer id"))?),
        None => d.active_layer.ok_or_else(|| bad(CMD, "no active layer"))?,
    };
    let count = d.doc.layer(id).ok_or(EngineError::NoLayer(id))?.effects.items.len();
    if index >= count {
        return Err(bad(CMD, format!("the layer has {count} effect(s), no effect {index}")));
    }
    s.edit("Delete Effect", |doc, _| {
        let l = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        if index < l.effects.items.len() {
            l.effects.items.remove(index);
        }
        Ok(())
    })?;
    Ok(Value::Null)
}

#[cfg(test)]
mod gradient_overlay_defaults_tests;
#[cfg(test)]
mod satin_defaults_tests;
#[cfg(test)]
mod satin_ranges_tests;

#[cfg(test)]
mod outer_glow_defaults_tests;

#[cfg(test)]
mod inner_glow_defaults_tests;

#[cfg(test)]
mod inner_shadow_ranges_tests;
#[cfg(test)]
mod tests;

#[cfg(test)]
mod stroke_max_ten_tests;

fn exact_stops(p: &Value) -> Option<Vec<(f32, Color)>> {
    p.get("stops")?
        .as_array()?
        .iter()
        .map(|s| {
            let t = s.get(0)?.as_f64()? as f32;
            let color = color_of(&json!({"c":s.get(1)?}), "c")?;
            Some((t, color))
        })
        .collect()
}
