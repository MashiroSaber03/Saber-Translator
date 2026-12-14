//! The Type menu: anti-aliasing, orientation, point ⇄ paragraph conversion, Create Work Path,
//! Convert to Shape, Rasterize, Warp Text, the OpenType toggles (with the Numerals submenu and the 20
//! Stylistic Sets), Paste Lorem Ipsum, Update All Text Layers, missing-font replacement and the
//! default type styles.
//!
//! Everything edits the typed [`TextLayer`] model and re-renders through `type_cmds::refresh`,
//! so the PSD `TySh` data (and with it warp, anti-aliasing and the OpenType flags) is regenerated
//! and the layer saves as editable text.

use photocraft_doc::text::{AntiAlias, FontFeature, Orientation, TextAlign, TextShape, TextWarp};
use photocraft_doc::vector::{Knot, Path, PathOp, Subpath};
use photocraft_doc::{Affine, Document, Fill, Layer, LayerContent, LayerId, ShapeLayer, TextLayer};
use photocraft_geom::Point;
use photocraft_text::render::PathEl;
use serde_json::{Value, json};

use crate::commands::{CommandSpec, explicit_layer, layer_param};
use crate::type_cmds::{
    check_text_unlocked, format_targets, has_format_target, is_auto_named, layer_name, refresh_at, replace_text, style_paragraphs, style_range, typed_name,
    with_text_targets,
};
use crate::{EngineError, Result, Session};

/// One paragraph of Paste Lorem Ipsum filler.
pub const LOREM_IPSUM: &str = concat!(
    "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. ",
    "Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat. ",
    "Duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla pariatur. ",
    "Excepteur sint occaecat cupidatat non proident, sunt in culpa qui officia deserunt mollit anim id est laborum. ",
    "Neque porro quisquam est qui dolorem ipsum quia dolor sit amet, consectetur, adipisci velit. ",
    "Dum verba in pagina disponuntur, lector ordinem litterarum et spatium inter lineas considerat. ",
    "Scriptor idem initium retinet et diversas sententias addit, ut forma paginae sine imagine clarius appareat. ",
    "Alia verba brevia sunt, alia longiora, et finis cuiusque lineae pro latitudine spatii mutatur. ",
    "Interdum pagina amplior plures litteras recipit, interdum angusta paucis verbis impletur. ",
    "Utraque forma exemplum praebet, dum verba suo ordine manent.",
);

#[cfg(test)]
#[path = "type_paste_lorem_length_tests.rs"]
mod paste_lorem_length_tests;

// ---------- predicates ----------

fn has_doc(s: &Session) -> std::result::Result<(), String> {
    s.active().map(|_| ()).ok_or_else(|| "no document open".into())
}

fn active_text(s: &Session) -> std::result::Result<&TextLayer, String> {
    let d = s.active().ok_or("no document open")?;
    match d.active_layer.and_then(|id| d.doc.layer(id)).map(|l| &l.content) {
        Some(LayerContent::Text(t)) => Ok(t),
        _ => Err("the active layer is not a type layer".into()),
    }
}

fn has_text(s: &Session) -> std::result::Result<(), String> {
    active_text(s).map(|_| ())
}

fn has_point_text(s: &Session) -> std::result::Result<(), String> {
    match active_text(s)?.shape {
        TextShape::Point => Ok(()),
        TextShape::Box { .. } => Err("the type layer is already paragraph text".into()),
        TextShape::Path { .. } | TextShape::Area { .. } => Err("release the type layer from its path first".into()),
    }
}

fn has_box_text(s: &Session) -> std::result::Result<(), String> {
    match active_text(s)?.shape {
        TextShape::Box { .. } => Ok(()),
        TextShape::Point => Err("the type layer is already point text".into()),
        TextShape::Path { .. } => Err("the type layer is path text".into()),
        TextShape::Area { .. } => Err("the type layer is area type; release it from its path first".into()),
    }
}

fn any_text(s: &Session) -> std::result::Result<(), String> {
    let d = s.active().ok_or("no document open")?;
    if d.doc.walk().iter().any(|(_, _, l)| matches!(l.content, LayerContent::Text(_))) { Ok(()) } else { Err("the document has no type layers".into()) }
}

fn has_defaults(s: &Session) -> std::result::Result<(), String> {
    has_format_target(s)?;
    s.type_defaults.as_ref().map(|_| ()).ok_or_else(|| "no default type styles have been saved".into())
}

// ---------- helpers ----------

/// Edits a type layer as one history step and re-renders it. `f` gets the document's resolution
/// (dpi).
pub fn with_text<R>(s: &mut Session, p: &Value, label: &str, f: impl FnOnce(&mut TextLayer, f32) -> Result<R>) -> Result<R> {
    let id = layer_param(s, p)?;
    check_text_unlocked(&s.active().ok_or(EngineError::NoDocument)?.doc, id)?;
    let typed = typed_name(s, id);
    s.edit(label, |doc, _| {
        let (dpi, format) = (doc.resolution_dpi, doc.pixel_format());
        let l = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let auto_named = is_auto_named(l, typed.as_deref());
        let LayerContent::Text(t) = &mut l.content else {
            return Err(EngineError::Other(format!("layer {} is {} {} layer, not a type layer", id.0, l.content.article(), l.content.kind_name())));
        };
        // Only a text change renames: a style or layout edit keeps a copy's "Title copy" (#9023).
        let old_text = auto_named.then(|| t.text.clone());
        let r = f(t, dpi)?;
        refresh_at(dpi, format, t);
        let name = old_text.is_some_and(|old| old != t.text).then(|| layer_name(&t.text));
        if let Some(n) = name {
            l.name = n;
        }
        Ok(r)
    })
}

fn layout(doc: &Document, t: &TextLayer) -> photocraft_text::TextLayout {
    layout_at(doc.resolution_dpi, t)
}

fn layout_at(dpi: f32, t: &TextLayer) -> photocraft_text::TextLayout {
    photocraft_text::shared().lock().unwrap_or_else(|e| e.into_inner()).layout(t, dpi)
}

/// `m ∘ translate(tx, ty)`.
fn then_translate(m: &Affine, tx: f64, ty: f64) -> Affine {
    let [a, b, c, d, e, f] = m.m;
    Affine { m: [a, b, c, d, a * tx + c * ty + e, b * tx + d * ty + f] }
}

fn first_align(t: &TextLayer) -> TextAlign {
    t.paragraph_runs().first().map(|p| p.style.align).unwrap_or_default()
}

fn char_index(text: &str, byte: usize) -> usize {
    text[..byte.min(text.len())].chars().count()
}

fn byte_index(text: &str, ci: usize) -> usize {
    text.char_indices().nth(ci).map_or(text.len(), |(b, _)| b)
}

// ---------- anti-aliasing / orientation ----------

pub fn aa_name(a: AntiAlias) -> &'static str {
    match a {
        AntiAlias::None => "none",
        AntiAlias::Sharp => "sharp",
        AntiAlias::Crisp => "crisp",
        AntiAlias::Strong => "strong",
        AntiAlias::Smooth => "smooth",
        AntiAlias::Windows => "windows",
        AntiAlias::WindowsLcd => "windowsLcd",
    }
}

fn set_aa(s: &mut Session, p: &Value, aa: AntiAlias) -> Result<Value> {
    // The History state is named after the method, as in the reference application (#17959).
    let label = match aa {
        AntiAlias::None => "Anti Alias None",
        AntiAlias::Sharp => "Anti Alias Sharp",
        AntiAlias::Crisp => "Anti Alias Crisp",
        AntiAlias::Strong => "Anti Alias Strong",
        AntiAlias::Smooth => "Anti Alias Smooth",
        AntiAlias::WindowsLcd => "Anti Alias Windows LCD",
        AntiAlias::Windows => "Anti Alias Windows",
    };
    with_text_targets(s, p, label, |t, _| {
        t.antialias = aa;
        Ok(())
    })?;
    Ok(json!({"antialias": aa_name(aa)}))
}

fn set_orientation(s: &mut Session, p: &Value, o: Orientation) -> Result<Value> {
    with_text_targets(s, p, "Change Text Orientation", |t, _| {
        t.orientation = o;
        Ok(())
    })?;
    Ok(json!({"orientation": if o == Orientation::Vertical { "vertical" } else { "horizontal" }}))
}

// ---------- point ⇄ paragraph ----------

fn to_paragraph(s: &mut Session, p: &Value) -> Result<Value> {
    let r = with_text(s, p, "Convert to Paragraph Text", |t, dpi| {
        let l = layout_at(dpi, t);
        let size_px = t.char_runs().iter().map(|r| r.style.size_pt).fold(t.size_pt, f32::max) * dpi / 72.0;
        let ps = t.paragraph_runs().first().map(|p| p.style.clone()).unwrap_or_default();
        let indents = (ps.start_indent_pt + ps.end_indent_pt).max(0.0) * dpi / 72.0;
        if l.vertical {
            // Line space: u along the columns, v across them (first column centred on v = 0).
            let [u0, v0, u1, v1] = l.line_bounds().unwrap_or([0.0, -size_px / 2.0, size_px, size_px / 2.0]);
            let height = (u1 - u0).max(1.0) + indents + (size_px * 0.5).max(4.0);
            let width = (v1 - v0).max(1.0) + size_px * 0.5;
            let y = match ps.align {
                TextAlign::Center | TextAlign::JustifyCenter => -height / 2.0,
                TextAlign::Right | TextAlign::JustifyRight => -height,
                _ => 0.0,
            };
            // Measure the paragraph baseline, as below for horizontal text: its capital-height
            // offset can differ from the point column's half-em logical bounds.
            let mut probe = t.clone();
            probe.shape = TextShape::Box { x: 0.0, y: 0.0, width, height };
            let x = layout_at(dpi, &probe).lines.first().map_or(-v0 - width, |ln| ln.baseline);
            t.shape = TextShape::Box { x: 0.0, y: 0.0, width, height };
            t.transform = then_translate(&t.transform, f64::from(x), f64::from(y));
            return Ok(json!([x, y, width, height]));
        }
        let [x0, y0, x1, y1] = l.bounds().unwrap_or([0.0, -t.size_pt, t.size_pt, 0.0]);
        // A little slack so no line re-wraps; the box keeps the text where it was.
        let width = (x1 - x0).max(1.0) + indents + (size_px * 0.5).max(4.0);
        let text_height = (y1 - y0).max(1.0);
        let probe_height = text_height + size_px * 0.5;
        let x = match ps.align {
            TextAlign::Center | TextAlign::JustifyCenter => -width / 2.0,
            TextAlign::Right | TextAlign::JustifyRight => -width,
            _ => 0.0,
        };
        let mut probe = t.clone();
        probe.shape = TextShape::Box { x, y: y0, width, height: probe_height };
        // Box text puts the first baseline at the box top plus the ascender height: measure it and
        // shift the box so that baseline stays at the point-text anchor (y = 0).
        let boxed = layout_at(dpi, &probe);
        let b0 = boxed.lines.first().map_or(0.0, |ln| ln.baseline);
        let mut height = text_height;
        if t.text.is_empty() || l.lines.is_empty() {
            height = probe_height;
        } else if l.lines.len() == 1 {
            // A single line still gets its leading. Across multiple lines the bounds already
            // account for the laid-out baseline spacing.
            let leading = l
                .glyphs
                .iter()
                .map(|glyph| {
                    let style = &l.styles[glyph.style as usize];
                    style.leading_pt.map_or(ps.auto_leading * l.faces[glyph.face as usize].size_px, |points| points * l.px_per_pt)
                })
                .fold(0.0, f32::max);
            height = height.max(leading);
        }
        // The box uses ascender placement; keep every baseline that fit the original probe.
        height = height.max(boxed.lines.last().map_or(0.0, |ln| ln.baseline - y0));
        let y = y0 - b0;
        t.shape = TextShape::Box { x: 0.0, y: 0.0, width, height };
        t.transform = then_translate(&t.transform, f64::from(x), f64::from(y));
        Ok(json!([x, y, width, height]))
    })?;
    Ok(json!({"box": r}))
}

fn to_point(s: &mut Session, p: &Value) -> Result<Value> {
    let r = with_text(s, p, "Convert to Point Text", |t, dpi| {
        let TextShape::Box { x, y, width, height } = t.shape else { return Err(EngineError::Other("already point text".into())) };
        let l = layout_at(dpi, t);
        // Vertical type: columns run along the box height.
        let (x, width) = if l.vertical { (y, height) } else { (x, width) };
        let baseline = l.lines.first().map_or(0.0, |ln| ln.baseline);
        // A hard return at every soft wrap: when the wrap falls on a space, replace that space so
        // the text length is unchanged (#18340); otherwise insert a return (not measured for
        // mid-word / after-hyphen wraps keeps today's insert).
        let mut breaks: Vec<usize> = l.lines.windows(2).filter(|w| w[0].paragraph == w[1].paragraph).map(|w| w[1].range.start).collect();
        // Lines a box overflows are dropped from the layout; keep their text after a break.
        breaks.sort_unstable();
        breaks.dedup();
        for at in breaks.iter().rev() {
            if *at > 0 && t.text.as_bytes().get(*at - 1) == Some(&b' ') {
                replace_text(t, *at - 1, *at, "\n");
            } else {
                replace_text(t, *at, *at, "\n");
            }
        }
        let ax = match first_align(t) {
            TextAlign::Center | TextAlign::JustifyCenter => x + width / 2.0,
            TextAlign::Right | TextAlign::JustifyRight => x + width,
            _ => x,
        };
        t.shape = TextShape::Point;
        // `baseline` is in line space (it already includes the box edge).
        let (tx, ty) = l.to_text(ax, baseline);
        t.transform = then_translate(&t.transform, f64::from(tx), f64::from(ty));
        Ok(breaks.len())
    })?;
    Ok(json!({"inserted": r}))
}

// ---------- outlines → paths ----------

fn signed_area(knots: &[Knot]) -> f64 {
    let n = knots.len();
    (0..n)
        .map(|i| {
            let (a, b) = (knots[i].anchor, knots[(i + 1) % n].anchor);
            a.x * b.y - b.x * a.y
        })
        .sum::<f64>()
        / 2.0
}

/// One glyph's outline elements as closed subpaths.
fn contours(els: &[PathEl]) -> Vec<Vec<Knot>> {
    let mut out: Vec<Vec<Knot>> = Vec::new();
    let mut cur: Vec<Knot> = Vec::new();
    let p = |v: [f64; 2]| Point::new(v[0], v[1]);
    let finish = |cur: &mut Vec<Knot>, out: &mut Vec<Vec<Knot>>| {
        if cur.len() >= 2 {
            // The closing point duplicates the first anchor: fold its incoming handle in.
            let (f, l) = (cur[0], cur[cur.len() - 1]);
            if (f.anchor.x - l.anchor.x).abs() < 1e-9 && (f.anchor.y - l.anchor.y).abs() < 1e-9 {
                cur[0].in_ctrl = l.in_ctrl;
                cur.pop();
            }
        }
        if cur.len() >= 2 {
            out.push(std::mem::take(cur));
        } else {
            cur.clear();
        }
    };
    for el in els {
        match *el {
            PathEl::MoveTo(a) => {
                finish(&mut cur, &mut out);
                cur.push(Knot::corner(a[0], a[1]));
            }
            PathEl::LineTo(a) => cur.push(Knot::corner(a[0], a[1])),
            PathEl::QuadTo(c, a) => {
                // Exact quadratic → cubic elevation.
                let Some(last) = cur.last_mut() else { continue };
                let s = last.anchor;
                last.out_ctrl = Point::new(s.x + 2.0 / 3.0 * (c[0] - s.x), s.y + 2.0 / 3.0 * (c[1] - s.y));
                let c2 = Point::new(a[0] + 2.0 / 3.0 * (c[0] - a[0]), a[1] + 2.0 / 3.0 * (c[1] - a[1]));
                cur.push(Knot { anchor: p(a), in_ctrl: c2, out_ctrl: p(a), smooth: false });
            }
            PathEl::CurveTo(c1, c2, a) => {
                let Some(last) = cur.last_mut() else { continue };
                last.out_ctrl = p(c1);
                cur.push(Knot { anchor: p(a), in_ctrl: p(c2), out_ctrl: p(a), smooth: false });
            }
            PathEl::Close => finish(&mut cur, &mut out),
        }
    }
    finish(&mut cur, &mut out);
    out
}

/// The type layer's glyph outlines as a document-space path. Within each glyph, contours wound
/// like its largest contour combine and the others (counters such as the hole in "o") subtract,
/// which reproduces the nonzero fill under Photoshop's per-subpath path operations.
pub fn text_path(doc: &Document, t: &TextLayer) -> Path {
    let l = layout(doc, t);
    let warp = photocraft_text::render::layout_deform(&l, t);
    let mut subpaths = Vec::new();
    for glyph in photocraft_text::render::outlines(&l, &t.transform, warp.as_ref()) {
        let cs = contours(&glyph);
        let Some(outer) = cs.iter().map(|k| signed_area(k)).max_by(|a, b| a.abs().total_cmp(&b.abs())) else { continue };
        let (fills, holes): (Vec<_>, Vec<_>) = cs.into_iter().partition(|k| signed_area(k).signum() == outer.signum());
        subpaths.extend(fills.into_iter().map(|knots| Subpath { closed: true, knots, op: PathOp::Combine }));
        subpaths.extend(holes.into_iter().map(|knots| Subpath { closed: true, knots, op: PathOp::Subtract }));
    }
    Path::new(subpaths)
}

fn create_work_path(s: &mut Session, p: &Value) -> Result<Value> {
    let id = layer_param(s, p)?;
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let Some(LayerContent::Text(t)) = d.doc.layer(id).map(|l| &l.content) else { return Err(EngineError::Other("not a type layer".into())) };
    let path = text_path(&d.doc, t);
    let n = path.subpaths.len();
    s.edit("Create Work Path", |doc, _| {
        doc.work_path = Some(path);
        Ok(())
    })?;
    Ok(json!({"subpaths": n}))
}

fn convert_to_shape(s: &mut Session, p: &Value) -> Result<Value> {
    let id = layer_param(s, p)?;
    let n = s.edit("Convert to Shape", |doc, _| {
        let snapshot = doc.clone();
        let l = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let LayerContent::Text(t) = &l.content else { return Err(EngineError::Other("not a type layer".into())) };
        let color = t.char_runs().first().map_or(t.color, |r| r.style.color);
        let mut sh = ShapeLayer { path: text_path(&snapshot, t), fill: Some(Fill::Solid(color)), ..Default::default() };
        crate::vector_cmds::refresh_shape(&snapshot, &mut sh);
        let n = sh.path.subpaths.len();
        l.content = LayerContent::Shape(sh);
        l.psd_blocks.retain(|(k, _)| k != b"TySh");
        Ok(n)
    })?;
    Ok(json!({"layer": id.0, "subpaths": n}))
}

// ---------- type on a path ----------

/// Largest anchor count of a path that type can follow (a hostile document cannot make the
/// layout walk millions of segments).
const MAX_TYPE_PATH_KNOTS: usize = 100_000;

/// The subpath `type.attachToPath` follows, in document space: the work path (default) or a
/// shape layer's path (`"shape":id`), subpath `"subpath"` (default 0).
fn path_source(doc: &Document, p: &Value) -> Result<Subpath> {
    let bad = |m: &str| EngineError::BadParams { cmd: "type.attachToPath".into(), msg: m.into() };
    let path = match p.get("shape") {
        None | Some(Value::Null) => doc.work_path.as_ref().ok_or_else(|| bad("the document has no work path; draw a path or pass \"shape\":layerId"))?,
        Some(v) => {
            let id = v.as_u64().ok_or_else(|| bad("\"shape\" must be a layer id"))?;
            match doc.layer(LayerId(id)).map(|l| &l.content) {
                Some(LayerContent::Shape(sh)) => &sh.path,
                Some(_) => return Err(bad("\"shape\" is not a shape layer")),
                None => return Err(EngineError::NoLayer(LayerId(id))),
            }
        }
    };
    let index = match p.get("subpath") {
        None | Some(Value::Null) => 0,
        Some(v) => v.as_u64().and_then(|n| usize::try_from(n).ok()).ok_or_else(|| bad("\"subpath\" must be a non-negative index"))?,
    };
    let sub = path.subpaths.get(index).ok_or_else(|| bad("the path has no such subpath"))?;
    if sub.knots.len() < 2 {
        return Err(bad("the subpath needs at least two anchor points"));
    }
    if sub.knots.len() > MAX_TYPE_PATH_KNOTS {
        return Err(bad("the subpath has too many anchor points"));
    }
    Ok(sub.clone())
}

/// Attaches the active type layer to a target subpath with optional start offset and flip orientation.
fn attach_to_path(s: &mut Session, p: &Value) -> Result<Value> {
    let bad = |m: &str| EngineError::BadParams { cmd: "type.attachToPath".into(), msg: m.into() };
    let start = match p.get("start") {
        None | Some(Value::Null) => 0.0,
        Some(v) => v.as_f64().filter(|n| n.is_finite()).ok_or_else(|| bad("\"start\" must be a finite number of pixels"))? as f32,
    };
    let flip = match p.get("flip") {
        None | Some(Value::Null) => false,
        Some(v) => v.as_bool().ok_or_else(|| bad("\"flip\" must be true or false"))?,
    };
    // A document point: the type starts where the path passes nearest it (the Type tool's click).
    let at = match p.get("at") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let xy = v.as_array().filter(|a| a.len() == 2).and_then(|a| Some((a.first()?.as_f64()?, a.get(1)?.as_f64()?)));
            Some(xy.filter(|(x, y)| x.is_finite() && y.is_finite()).ok_or_else(|| bad("\"at\" must be [x, y] in document pixels"))?)
        }
    };
    if at.is_some() && p.get("start").is_some_and(|v| !v.is_null()) {
        return Err(bad("pass \"start\" or \"at\", not both"));
    }
    let id = layer_param(s, p)?;
    let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
    if doc.effective_locks(id).all {
        return Err(EngineError::Other("the type layer is locked".into()));
    }
    let sub = path_source(doc, p)?;
    let start = with_text(s, p, "Type on a Path", |t, _| {
        // The path lives in document space; the type layer keeps it in its own text space, so
        // the type lands on the path where it is drawn.
        let inv = t.transform.inverse().ok_or_else(|| EngineError::Other("the type layer's transform cannot be inverted".into()))?;
        let map = |q: Point| inv.apply(q);
        let knots = sub.knots.iter().map(|k| Knot { anchor: map(k.anchor), in_ctrl: map(k.in_ctrl), out_ctrl: map(k.out_ctrl), smooth: k.smooth }).collect();
        let path = Subpath { closed: sub.closed, knots, op: PathOp::Combine };
        if !path.knots.iter().all(|k| [k.anchor, k.in_ctrl, k.out_ctrl].iter().all(|q| q.x.is_finite() && q.y.is_finite())) {
            return Err(EngineError::Other("the path cannot be mapped into the type layer".into()));
        }
        let start = match at {
            None => start,
            Some((x, y)) => {
                let q = map(Point::new(x, y));
                photocraft_text::warp::arc_length_at(&path, flip, q.x, q.y).ok_or_else(|| bad("the path has no length"))? as f32
            }
        };
        t.shape = TextShape::Path { path, start, end: None, flip };
        Ok(start)
    })?;
    Ok(json!({"layer": id.0, "start": start, "flip": flip}))
}

/// Type on a path's own path in document space (#9114): what the Direct Selection tool shows and
/// edits, as Photoshop's Type Path. `None` unless `t` is type on a path.
pub fn type_path(t: &TextLayer) -> Option<Path> {
    let TextShape::Path { path, .. } = &t.shape else { return None };
    let map = |q: Point| t.transform.apply(q);
    let knots = path.knots.iter().map(|k| Knot { anchor: map(k.anchor), in_ctrl: map(k.in_ctrl), out_ctrl: map(k.out_ctrl), smooth: k.smooth }).collect();
    Some(Path::new(vec![Subpath { closed: path.closed, knots, op: path.op }]))
}

/// Puts an edited [`type_path`] back into `t` (its text space), keeping where the type starts and
/// which side it runs on. It must still be one subpath with two or more points.
pub fn set_type_path(t: &mut TextLayer, edited: &Path) -> Result<()> {
    let TextShape::Path { start, end, flip, .. } = &t.shape else { return Err(EngineError::Other("the type layer is not on a path".into())) };
    let (start, end, flip) = (*start, *end, *flip);
    let [sub] = edited.subpaths.as_slice() else { return Err(EngineError::Other("type on a path follows one path".into())) };
    if sub.knots.len() < 2 {
        return Err(EngineError::Other("type on a path needs a path of two or more points".into()));
    }
    if sub.knots.len() > MAX_TYPE_PATH_KNOTS {
        return Err(EngineError::Other("the type path has too many anchor points".into()));
    }
    let inv = t.transform.inverse().ok_or_else(|| EngineError::Other("the type layer's transform cannot be inverted".into()))?;
    let map = |q: Point| inv.apply(q);
    let knots: Vec<Knot> =
        sub.knots.iter().map(|k| Knot { anchor: map(k.anchor), in_ctrl: map(k.in_ctrl), out_ctrl: map(k.out_ctrl), smooth: k.smooth }).collect();
    if !knots.iter().all(|k| [k.anchor, k.in_ctrl, k.out_ctrl].iter().all(|q| q.x.is_finite() && q.y.is_finite())) {
        return Err(EngineError::Other("the path cannot be mapped into the type layer".into()));
    }
    t.shape = TextShape::Path { path: Subpath { closed: sub.closed, knots, op: sub.op }, start, end, flip };
    Ok(())
}

fn is_path_text(s: &Session) -> std::result::Result<(), String> {
    match active_text(s)?.shape {
        TextShape::Path { .. } | TextShape::Area { .. } => Ok(()),
        _ => Err("the type layer is not on a path".into()),
    }
}

/// Validates that the active layer contains path text eligible for placement adjustments.
fn is_path_placement_text(s: &Session) -> std::result::Result<(), String> {
    match active_text(s)?.shape {
        TextShape::Path { .. } => Ok(()),
        _ => Err("the type layer is not on a path".into()),
    }
}

/// Updates the path text placement range (`start`, `end`) and `flip` orientation, validating boundaries against curve geometry.
fn set_path_placement(s: &mut Session, p: &Value) -> Result<Value> {
    let bad = |msg: &str| EngineError::BadParams { cmd: "type.setPathPlacement".into(), msg: msg.into() };
    if !p.is_object() {
        return Err(bad("params must be an object"));
    }
    let start = p
        .get("start")
        .map(|v| {
            let n = v.as_f64().ok_or_else(|| bad("start must be a finite number representable as f32"))?;
            let n = n as f32;
            if n.is_finite() { Ok(n) } else { Err(bad("start must be a finite number representable as f32")) }
        })
        .transpose()?;
    let end = p
        .get("end")
        .map(|v| {
            if v.is_null() {
                return Ok(None);
            }
            let n = v.as_f64().ok_or_else(|| bad("end must be null or a finite number representable as f32"))? as f32;
            if n.is_finite() { Ok(Some(n)) } else { Err(bad("end must be null or a finite number representable as f32")) }
        })
        .transpose()?;
    let flip = p.get("flip").map(|v| v.as_bool().ok_or_else(|| bad("flip must be a boolean"))).transpose()?;
    let id = layer_param(s, p)?;
    let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
    let locks = doc.effective_locks(id);
    if locks.position || locks.all {
        return Err(EngineError::Other("the type layer's position is locked".into()));
    }
    with_text(s, p, "Set Path Placement", |t, _| {
        let TextShape::Path { path, start: current_start, end: current_end, flip: current_flip } = &mut t.shape else {
            return Err(EngineError::Other("the type layer is not path text".into()));
        };
        let mut new_end = end.unwrap_or(*current_end);
        let mut new_start = start.unwrap_or(*current_start);
        let validate_range = start.is_some() || end.is_some();
        if validate_range && new_end.is_some_and(|end| end < new_start) {
            return Err(bad("end must not be before start"));
        }
        if validate_range {
            if let Some(mut end_val) = new_end {
                if !new_start.is_finite() || !end_val.is_finite() {
                    return Err(bad("range must be finite"));
                }
                let geometry = photocraft_text::warp::PathGeometry::new(path, false)
                    .filter(|geometry| geometry.length().is_finite() && geometry.length() > 0.0)
                    .ok_or_else(|| bad("path must have a finite nonzero length"))?;
                if !path.closed {
                    let length = geometry.length();
                    let max_f32 = length as f32;
                    if new_start < 0.0 || new_start > max_f32 || end_val > max_f32 {
                        return Err(bad("range must lie on the path"));
                    }
                    let canonical_max = geometry.canonical_length_f32();
                    if end_val > canonical_max {
                        end_val = canonical_max;
                    }
                    if new_start > canonical_max {
                        new_start = canonical_max;
                    }
                    new_end = Some(end_val);
                }
                *current_start = new_start;
            } else if let Some(start_val) = start {
                if !path.closed {
                    let geometry = photocraft_text::warp::PathGeometry::new(path, false)
                        .filter(|geometry| geometry.length().is_finite() && geometry.length() > 0.0)
                        .ok_or_else(|| bad("path must have a finite nonzero length"))?;
                    let length = geometry.length();
                    let max_f32 = length as f32;
                    if start_val < 0.0 || start_val > max_f32 {
                        return Err(bad("range must lie on the path"));
                    }
                    let canonical_max = geometry.canonical_length_f32();
                    new_start = start_val.min(canonical_max);
                }
                *current_start = new_start;
            }
            *current_end = new_end;
        }
        if let Some(flip) = flip {
            *current_flip = flip;
        }
        Ok(json!({"start": *current_start, "end": *current_end, "flip": *current_flip}))
    })
}

fn detach_from_path(s: &mut Session, p: &Value) -> Result<Value> {
    let id = layer_param(s, p)?;
    with_text(s, p, "Release Type from Path", |t, _| {
        match &t.shape {
            TextShape::Path { .. } => {
                // Point text starts where the type started on the path.
                let origin = photocraft_text::warp::Warp::on_path(&t.shape).map_or((0.0, 0.0), |w| w.apply(0.0, 0.0));
                t.shape = TextShape::Point;
                t.transform = then_translate(&t.transform, origin.0, origin.1);
            }
            // Area type keeps wrapping, in a text box over the path's bounds.
            TextShape::Area { path } => {
                let (x0, y0, x1, y1) = photocraft_text::area::path_bounds(path)
                    .ok_or_else(|| EngineError::Other("the area type's path is empty or has coordinates that aren't finite".into()))?;
                t.shape = TextShape::Box { x: x0 as f32, y: y0 as f32, width: ((x1 - x0) as f32).max(1.0), height: ((y1 - y0) as f32).max(1.0) };
            }
            _ => return Err(EngineError::Other("the type layer is not on a path".into())),
        }
        Ok(())
    })?;
    Ok(json!({"layer": id.0}))
}

// ---------- warp ----------

fn warp_text(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "type.warpText";
    let style = p.get("style").and_then(Value::as_str).unwrap_or("arc");
    let psd =
        photocraft_text::warp::psd_style(style).ok_or_else(|| EngineError::BadParams { cmd: cmd.into(), msg: format!("unknown warp style \"{style}\"") })?;
    let f = |k: &str, d: f64| p.get(k).and_then(Value::as_f64).unwrap_or(d).clamp(-100.0, 100.0) as f32;
    let warp = (psd != "warpNone").then(|| TextWarp {
        style: psd.into(),
        value: f("bend", 50.0),
        horizontal_distortion: f("horizontalDistortion", 0.0),
        vertical_distortion: f("verticalDistortion", 0.0),
        horizontal: p.get("orientation").and_then(Value::as_str) != Some("vertical"),
    });
    let out = json!({"warp": warp});
    with_text_targets(s, p, "Warp Text", |t, _| {
        t.warp = warp.clone();
        Ok(())
    })?;
    Ok(out)
}

// ---------- OpenType toggles ----------

/// The OpenType tags of Type › OpenType › Stylistic Sets: `STYLISTIC_SET_TAGS[n - 1]` is Set n.
pub const STYLISTIC_SET_TAGS: [&str; 20] = [
    "ss01", "ss02", "ss03", "ss04", "ss05", "ss06", "ss07", "ss08", "ss09", "ss10", "ss11", "ss12", "ss13", "ss14", "ss15", "ss16", "ss17", "ss18", "ss19",
    "ss20",
];

/// OpenType figure tags Type › OpenType › Numerals clears or sets (`lnum`/`onum`/`pnum`/`tnum`).
pub const NUMERAL_FEATURE_TAGS: [&str; 4] = ["lnum", "onum", "pnum", "tnum"];

/// One item of Type › OpenType › Numerals (Adobe figure-style radio set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NumeralsStyle {
    Default,
    Lining,
    Oldstyle,
    Proportional,
    Tabular,
    ProportionalLining,
    TabularLining,
    ProportionalOldstyle,
    TabularOldstyle,
}

impl NumeralsStyle {
    /// Command-id suffix after `type.openType.numerals.`.
    pub const fn id(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Lining => "lining",
            Self::Oldstyle => "oldstyle",
            Self::Proportional => "proportional",
            Self::Tabular => "tabular",
            Self::ProportionalLining => "proportionalLining",
            Self::TabularLining => "tabularLining",
            Self::ProportionalOldstyle => "proportionalOldstyle",
            Self::TabularOldstyle => "tabularOldstyle",
        }
    }

    /// Menu label for this numerals style.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Default => "Default",
            Self::Lining => "Lining",
            Self::Oldstyle => "Oldstyle",
            Self::Proportional => "Proportional",
            Self::Tabular => "Tabular",
            Self::ProportionalLining => "Proportional Lining",
            Self::TabularLining => "Tabular Lining",
            Self::ProportionalOldstyle => "Proportional Oldstyle",
            Self::TabularOldstyle => "Tabular Oldstyle",
        }
    }

    /// Parse a `type.openType.numerals.*` suffix.
    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|style| style.id() == id)
    }

    /// Every Numerals menu item, in menu order.
    pub const ALL: [Self; 9] = [
        Self::Default,
        Self::Lining,
        Self::Oldstyle,
        Self::Proportional,
        Self::Tabular,
        Self::ProportionalLining,
        Self::TabularLining,
        Self::ProportionalOldstyle,
        Self::TabularOldstyle,
    ];

    /// OpenType tags this style turns on (the other [`NUMERAL_FEATURE_TAGS`] are cleared).
    pub const fn tags(self) -> &'static [&'static str] {
        match self {
            Self::Default => &[],
            Self::Lining => &["lnum"],
            Self::Oldstyle => &["onum"],
            Self::Proportional => &["pnum"],
            Self::Tabular => &["tnum"],
            Self::ProportionalLining => &["pnum", "lnum"],
            Self::TabularLining => &["tnum", "lnum"],
            Self::ProportionalOldstyle => &["pnum", "onum"],
            Self::TabularOldstyle => &["tnum", "onum"],
        }
    }
}

/// Is the OpenType toggle `tag` on for a character style? (`liga`/`dlig` have dedicated fields.)
pub fn feature_on(st: &photocraft_doc::text::CharStyle, tag: &str) -> bool {
    match tag {
        "liga" => st.ligatures,
        "dlig" => st.discretionary_ligatures,
        // The shaper enables contextual alternates by default.
        _ => st.features.iter().find(|f| f.tag == tag).map_or(tag == "calt", |f| f.value > 0),
    }
}

/// The character style at character `ci` of `t`: its run's, or past the end the last run's.
fn style_at(t: &TextLayer, ci: usize) -> Option<photocraft_doc::text::CharStyle> {
    let at = byte_index(&t.text, ci);
    let mut end = 0usize;
    let mut last = None;
    for run in t.char_runs() {
        end = end.saturating_add(run.len);
        if at < end {
            return Some(run.style);
        }
        last = Some(run.style);
    }
    last
}

/// Is the OpenType toggle `tag` on at character `ci` of `t`? Past the end it reads the last run.
pub fn feature_on_at(t: &TextLayer, ci: usize, tag: &str) -> bool {
    style_at(t, ci).is_some_and(|st| feature_on(&st, tag))
}

/// Which Numerals menu item matches `st`'s figure tags? `None` when the mix is not a menu item.
pub fn numerals_style_of(st: &photocraft_doc::text::CharStyle) -> Option<NumeralsStyle> {
    NumeralsStyle::ALL.into_iter().find(|style| NUMERAL_FEATURE_TAGS.iter().all(|tag| feature_on(st, tag) == style.tags().contains(tag)))
}

/// Numerals style at character `ci` of `t` (same run pick as [`feature_on_at`]).
pub fn numerals_style_at(t: &TextLayer, ci: usize) -> Option<NumeralsStyle> {
    style_at(t, ci).and_then(|st| numerals_style_of(&st))
}

fn set_feature(st: &mut photocraft_doc::text::CharStyle, tag: &str, on: bool) {
    match tag {
        "liga" => st.ligatures = on,
        "dlig" => st.discretionary_ligatures = on,
        _ => {
            st.features.retain(|f| f.tag != tag);
            if on || tag == "calt" {
                st.features.push(FontFeature { tag: tag.into(), value: u16::from(on) });
            }
        }
    }
}

fn apply_numerals(st: &mut photocraft_doc::text::CharStyle, style: NumeralsStyle) {
    let on = style.tags();
    for tag in NUMERAL_FEATURE_TAGS {
        set_feature(st, tag, on.contains(&tag));
    }
}

fn set_numerals(s: &mut Session, p: &Value, style: NumeralsStyle) -> Result<Value> {
    with_text_targets(s, p, "Change OpenType Numerals", |t, (a, b)| {
        style_range(t, a.min(b), a.max(b), &|st| apply_numerals(st, style));
        Ok(())
    })?;
    Ok(json!({"numerals": style.id()}))
}

fn toggle_opentype(s: &mut Session, p: &Value, tag: &'static str) -> Result<Value> {
    let ids = format_targets(s, p)?;
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let representative = st.active_layer.filter(|id| ids.contains(id)).or_else(|| ids.first().copied());
    // The toggle direction follows the style where the edit starts: the range start on a single
    // layer, else the first character.
    let start_char = if p.get("layers").is_none() || p.get("layer").is_some() {
        p.get("range").and_then(Value::as_array).filter(|r| r.len() == 2).map_or(0, |r| {
            let a = r.first().and_then(Value::as_u64).unwrap_or(0);
            let b = r.get(1).and_then(Value::as_u64).unwrap_or(a);
            usize::try_from(a.min(b)).unwrap_or(usize::MAX)
        })
    } else {
        0
    };
    let cur = representative.and_then(|id| st.doc.layer(id)).is_some_and(|l| matches!(&l.content, LayerContent::Text(t) if feature_on_at(t, start_char, tag)));
    let on = p.get("on").and_then(Value::as_bool).unwrap_or(!cur);
    with_text_targets(s, p, "Change OpenType Feature", |t, (a, b)| {
        style_range(t, a.min(b), a.max(b), &|st| set_feature(st, tag, on));
        Ok(())
    })?;
    Ok(json!({"feature": tag, "on": on}))
}

// ---------- lorem ipsum / update / fonts / defaults ----------

fn paste_lorem(s: &mut Session, p: &Value) -> Result<Value> {
    // Into the layer `with_text` edits: an explicit "layer" (an error unless it is a type layer),
    // else the active layer when it is a type layer.
    let new = p.get("new").and_then(Value::as_bool) == Some(true);
    if !new && (explicit_layer(s, p)?.is_some() || has_text(s).is_ok()) {
        let range_end = p.get("end").and_then(Value::as_u64);
        // The editor sends a range and its typing session's coalesce key. A new layer keeps its
        // existing creation step; the first edit of an existing layer gets the type-edit label.
        let label = if range_end.is_some() && p.get("coalesce").and_then(Value::as_str).is_some() { "Edit Type Layer" } else { "Paste Lorem Ipsum" };
        let caret = with_text(s, p, label, |t, _| {
            let to_byte = |c| byte_index(&t.text, usize::try_from(c).unwrap_or(usize::MAX));
            let at = p.get("at").and_then(Value::as_u64).map_or(t.text.len(), to_byte);
            let end = range_end.map_or(at, to_byte);
            let start = at.min(end);
            replace_text(t, start, at.max(end), LOREM_IPSUM);
            Ok(char_index(&t.text, start + LOREM_IPSUM.len()))
        })?;
        return Ok(json!({"caret": caret}));
    }
    // No type layer active: a paragraph text box over most of the canvas.
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let (w, h) = (d.doc.size.width as f64, d.doc.size.height as f64);
    let size = p.get("size").and_then(Value::as_f64).unwrap_or((h / 20.0 * 72.0 / f64::from(d.doc.resolution_dpi)).clamp(6.0, 72.0));
    let r = s.execute("type.create", json!({"box": [w * 0.1, h * 0.1, w * 0.8, h * 0.8], "text": LOREM_IPSUM, "size": size}))?;
    Ok(json!({"layer": r["layer"]}))
}

fn update_all(s: &mut Session) -> Result<Value> {
    let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
    let mut texts = doc
        .walk()
        .into_iter()
        .filter_map(|(_, _, l)| match &l.content {
            LayerContent::Text(text) => Some((l.id, text)),
            _ => None,
        })
        .peekable();
    if texts.peek().is_none() {
        return Ok(json!({"updated": 0}));
    }
    let generation = photocraft_raster::spill::read_error_generation();
    doc.scratch_health().map_err(EngineError::Other)?;
    let (dpi, format) = (doc.resolution_dpi, doc.pixel_format());
    let mut count = 0;
    let mut changes = Vec::new();
    for (id, text) in texts {
        let mut refreshed = text.clone();
        refresh_at(dpi, format, &mut refreshed);
        // An identical render keeps its existing PSD block, including imported metadata.
        // A missing block can still be restored even if its pixels were already current.
        if text.cache != refreshed.cache || (text.psd_raw.is_none() && refreshed.psd_raw.is_some()) {
            changes.push((id, refreshed.cache, refreshed.psd_raw));
        }
        count += 1;
    }
    photocraft_raster::spill::check_since(generation).and_then(|()| doc.scratch_health()).map_err(EngineError::Other)?;
    if !changes.is_empty() {
        s.edit("Update All Text Layers", |doc, _| {
            for (id, cache, psd_raw) in changes {
                if let Some(Layer { content: LayerContent::Text(text), .. }) = doc.layer_mut(id) {
                    text.cache = cache;
                    text.psd_raw = psd_raw;
                }
            }
            Ok(())
        })?;
    }
    Ok(json!({"updated": count}))
}

/// Whether the font database cannot supply `style`'s font: the rule of the missing-font warnings,
/// which the type controls' bracketed font names follow too.
pub fn style_font_missing(fonts: &mut photocraft_text::FontDb, style: &photocraft_doc::text::CharStyle) -> bool {
    if style.font_family.is_empty() || fonts.has_family(&style.font_family) {
        return false;
    }
    // Match layout's choice: an exact PostScript face wins over the import-time family guess;
    // a heuristic family is usable only when the stored family is unavailable.
    if let Some(ps) = &style.postscript_name {
        let resolved = fonts.resolve_postscript(ps);
        if resolved.exact || fonts.has_family(&resolved.family) {
            return false;
        }
    }
    true
}

/// The document's type layers, inside groups too.
fn type_layers(doc: &Document) -> Vec<&TextLayer> {
    doc.walk()
        .into_iter()
        .filter_map(|(_, _, l)| match &l.content {
            LayerContent::Text(t) => Some(t),
            _ => None,
        })
        .collect()
}

/// Whether `doc` has a type layer. Only then does checking its fonts need the shared text engine,
/// whose first use waits for the installed-font scan started at launch: minutes on some machines
/// (#7332).
pub fn has_type_layers(doc: &Document) -> bool {
    doc.walk().iter().any(|(_, _, l)| matches!(l.content, LayerContent::Text(_)))
}

/// Font families used by type layers that the font database cannot supply. A document without
/// type returns at once, without touching the shared text engine: the shell asks this on the UI
/// thread for every file it opens, and waiting there for the font scan froze the window on the
/// first open after launch (#7332).
pub fn missing_fonts(doc: &Document) -> Vec<String> {
    let layers = type_layers(doc);
    if layers.is_empty() {
        return Vec::new();
    }
    let mut engine = photocraft_text::shared().lock().unwrap_or_else(|e| e.into_inner());
    let mut out: Vec<String> = Vec::new();
    for t in layers {
        for r in t.char_runs() {
            if style_font_missing(&mut engine.fonts, &r.style) && !out.contains(&r.style.font_family) {
                out.push(r.style.font_family);
            }
        }
    }
    out
}

/// Font families used by a type layer that the font database cannot supply.
pub fn missing_fonts_in_layer(t: &TextLayer) -> Vec<String> {
    let mut engine = photocraft_text::shared().lock().unwrap_or_else(|e| e.into_inner());
    let mut out: Vec<String> = Vec::new();
    for r in t.char_runs() {
        if style_font_missing(&mut engine.fonts, &r.style) && !out.contains(&r.style.font_family) {
            out.push(r.style.font_family);
        }
    }
    out
}

/// The type layers of `doc`, inside groups too, that use a font family the font database cannot
/// supply; `None` while the installed-font scan still runs. Unlike [`missing_fonts`] it never waits
/// for that scan, so the UI can ask on its own thread (#18326).
pub fn try_layers_with_missing_fonts(doc: &Document) -> Option<Vec<LayerId>> {
    let layers: Vec<(LayerId, &TextLayer)> = doc
        .walk()
        .into_iter()
        .filter_map(|(_, _, l)| match &l.content {
            LayerContent::Text(t) => Some((l.id, t)),
            _ => None,
        })
        .collect();
    if layers.is_empty() {
        return Some(Vec::new());
    }
    let mut engine = photocraft_text::try_shared()?.lock().unwrap_or_else(|e| e.into_inner());
    Some(layers.into_iter().filter(|(_, t)| t.char_runs().into_iter().any(|r| style_font_missing(&mut engine.fonts, &r.style))).map(|(id, _)| id).collect())
}

/// Warnings for missing font families in `doc`.
pub fn missing_font_warnings(doc: &Document) -> Vec<String> {
    fonts_to_warnings(missing_fonts(doc))
}

/// Warnings for missing font families in `layer`.
pub fn missing_font_warnings_for_layer(t: &TextLayer) -> Vec<String> {
    fonts_to_warnings(missing_fonts_in_layer(t))
}

fn fonts_to_warnings(fonts: Vec<String>) -> Vec<String> {
    fonts.into_iter().map(|font| format!("font '{font}' is not installed; text may render using a fallback face")).collect()
}

/// Replace missing families per `map` (missing → installed; unmapped ones → the default family).
fn replace_fonts(s: &mut Session, map: &serde_json::Map<String, Value>, all: bool) -> Result<Value> {
    let d = s.active().ok_or(EngineError::NoDocument)?;
    let missing = missing_fonts(&d.doc);
    let pick = |f: &str| -> Option<String> {
        if !missing.iter().any(|m| m == f) {
            return None;
        }
        map.get(f).and_then(Value::as_str).map(str::to_string).or_else(|| all.then(|| photocraft_text::fonts::DEFAULT_FAMILY.to_string()))
    };
    let ids: Vec<LayerId> = d.doc.walk().into_iter().filter(|(_, _, l)| matches!(l.content, LayerContent::Text(_))).map(|(_, _, l)| l.id).collect();
    if missing.is_empty() {
        return Ok(json!({"missing": [], "replaced": 0}));
    }
    // A map that names none of the missing families replaces nothing, and that adds no History state (#18324).
    if !missing.iter().any(|f| pick(f).is_some()) {
        return Ok(json!({"missing": missing, "replaced": 0}));
    }
    // The state is named after what ran: the fonts of a map, or all of them (#18324).
    let name = if all { "Replace All Missing Fonts" } else { "Replace Fonts" };
    let mut n = 0;
    s.edit(name, |doc, _| {
        let (dpi, format) = (doc.resolution_dpi, doc.pixel_format());
        for id in &ids {
            if let Some(Layer { content: LayerContent::Text(t), .. }) = doc.layer_mut(*id) {
                let mut changed = false;
                let runs = t.char_runs();
                let mut at = 0;
                for r in runs {
                    let missing_run = {
                        let mut engine = photocraft_text::shared().lock().unwrap_or_else(|e| e.into_inner());
                        style_font_missing(&mut engine.fonts, &r.style)
                    };
                    if missing_run && let Some(to) = pick(&r.style.font_family) {
                        style_range(t, at, at + r.len, &|st| {
                            st.font_family = to.clone();
                            st.postscript_name = None;
                        });
                        changed = true;
                    }
                    at += r.len;
                }
                if changed {
                    refresh_at(dpi, format, t);
                    n += 1;
                }
            }
        }
        Ok(())
    })?;
    Ok(json!({"missing": missing, "replaced": n}))
}

fn resolve_missing(s: &mut Session, p: &Value) -> Result<Value> {
    match p.get("map").and_then(Value::as_object) {
        Some(m) => replace_fonts(s, &m.clone(), false),
        None => Ok(json!({"missing": missing_fonts(&s.active().ok_or(EngineError::NoDocument)?.doc)})),
    }
}

fn save_defaults(s: &mut Session) -> Result<Value> {
    let t = active_text(s).map_err(EngineError::Other)?;
    let c = t.char_runs().first().map(|r| r.style.clone()).unwrap_or_default();
    let pp = t.paragraph_runs().first().map(|r| r.style.clone()).unwrap_or_default();
    let out = json!({"font": c.font_family, "size": c.size_pt});
    s.type_defaults = Some((c, pp));
    Ok(out)
}

fn load_defaults(s: &mut Session, p: &Value) -> Result<Value> {
    let (c, pp) = s.type_defaults.clone().ok_or(EngineError::Other("no default type styles have been saved".into()))?;
    with_text_targets(s, p, "Load Default Type Styles", |t, _| {
        let n = t.text.len();
        style_range(t, 0, n, &|st| *st = c.clone());
        style_paragraphs(t, 0, n, &|st| *st = pp.clone());
        Ok(())
    })?;
    Ok(json!({"font": c.font_family, "size": c.size_pt}))
}

// ---------- Reset Character ----------

/// Character panel menu › Reset Character (#17954): every character setting of the targeted type
/// layers back to its default, at `size` (the Type tool's size option, which the UI passes). The
/// default family, Regular, every toggle off, tracking and kerning 0 with Metrics kerning, scales
/// 100 %, baseline shift 0, Auto leading, black, then Sharp anti-aliasing as a state of its own
/// when that changes. The language and Fractional Widths stay as they are.
fn reset_character(s: &mut Session, p: &Value) -> Result<Value> {
    let bad = |m: String| EngineError::BadParams { cmd: "type.resetCharacter".into(), msg: m };
    let size = match p.get("size") {
        None | Some(Value::Null) => photocraft_doc::text::CharStyle::default().size_pt,
        Some(v) => match v.as_f64() {
            Some(pt) if pt.is_finite() && (crate::type_cmds::TYPE_SIZE_MIN_PT..=crate::type_cmds::TYPE_SIZE_MAX_PT).contains(&pt) => pt as f32,
            _ => return Err(bad(format!("size must be between {} and {} pt", crate::type_cmds::TYPE_SIZE_MIN_PT, crate::type_cmds::TYPE_SIZE_MAX_PT))),
        },
    };
    let ids = with_text_targets(s, p, "Set Type Style", |t, _| {
        let n = t.text.len();
        style_range(t, 0, n, &|st| {
            *st = photocraft_doc::text::CharStyle { size_pt: size, language: st.language.clone(), ..Default::default() };
        });
        Ok(())
    })?;
    let aliased = s
        .active()
        .is_some_and(|st| ids.iter().any(|id| matches!(st.doc.layer(*id).map(|l| &l.content), Some(LayerContent::Text(t)) if t.antialias != AntiAlias::Sharp)));
    if aliased {
        let layers: Vec<u64> = ids.iter().map(|id| id.0).collect();
        with_text_targets(s, &json!({"layers": layers}), "Anti-Alias", |t, _| {
            t.antialias = AntiAlias::Sharp;
            Ok(())
        })?;
    }
    Ok(json!({"layers": ids.iter().map(|id| id.0).collect::<Vec<_>>(), "size": size, "antialias": aa_name(AntiAlias::Sharp)}))
}

// ---------- registry ----------

/// Registers extra type commands including path attachment, detachment, rasterization, and path placement.
pub fn specs() -> Vec<CommandSpec> {
    macro_rules! spec {
        ($id:expr, $label:expr, $menu:expr, $params:expr, $enabled:expr, $run:expr) => {
            CommandSpec { id: $id, label: $label, menu: $menu, shortcut: None, params: $params, enabled: $enabled, journal: true, run: $run }
        };
    }
    const LP: &str = r##"{"layer":id?}"##;
    const FP: &str = r##"{"layer":id? or "layers":[id,…]? (default selected Type layers),"range":[startChar,endChar]? (an inline edit's selection; the setting applies to the whole layer)}"##;
    const NP: &str = r##"{"layer":id? or "layers":[id,…]? (default selected Type layers),"range":[startChar,endChar]? (single layer; default all)}"##;
    const OT: &str = r##"{"layer":id? or "layers":[id,…]? (default selected Type layers),"on":bool? (default: toggle representative),"range":[startChar,endChar]? (single layer; default all)}"##;
    // One toggle per stylistic set; a run fn can't capture, so each indexes the tag table itself.
    macro_rules! stylistic_sets {
        ($($n:literal),* $(,)?) => {
            [$(spec!(concat!("type.openType.stylisticSets.set", $n), concat!("Set ", $n), &["Type", "OpenType", "Stylistic Sets"], OT, has_format_target, |s, p| toggle_opentype(s, p, STYLISTIC_SET_TAGS[$n - 1]))),*]
        };
    }
    let sets = stylistic_sets![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20];
    let mut all = vec![
        spec!("type.antiAlias.none", "None", &["Type", "Anti-Alias"], FP, has_format_target, |s, p| set_aa(s, p, AntiAlias::None)),
        spec!("type.antiAlias.sharp", "Sharp", &["Type", "Anti-Alias"], FP, has_format_target, |s, p| set_aa(s, p, AntiAlias::Sharp)),
        spec!("type.antiAlias.crisp", "Crisp", &["Type", "Anti-Alias"], FP, has_format_target, |s, p| set_aa(s, p, AntiAlias::Crisp)),
        spec!("type.antiAlias.strong", "Strong", &["Type", "Anti-Alias"], FP, has_format_target, |s, p| set_aa(s, p, AntiAlias::Strong)),
        spec!("type.antiAlias.smooth", "Smooth", &["Type", "Anti-Alias"], FP, has_format_target, |s, p| set_aa(s, p, AntiAlias::Smooth)),
        spec!("type.antiAlias.windowsLcd", "Windows LCD", &["Type", "Anti-Alias"], FP, has_format_target, |s, p| set_aa(s, p, AntiAlias::WindowsLcd)),
        spec!("type.antiAlias.windows", "Windows", &["Type", "Anti-Alias"], FP, has_format_target, |s, p| set_aa(s, p, AntiAlias::Windows)),
        spec!("type.orientation.horizontal", "Horizontal", &["Type", "Orientation"], FP, has_format_target, |s, p| set_orientation(
            s,
            p,
            Orientation::Horizontal
        )),
        spec!("type.orientation.vertical", "Vertical", &["Type", "Orientation"], FP, has_format_target, |s, p| set_orientation(s, p, Orientation::Vertical)),
        spec!("type.openType.standardLigatures", "Standard Ligatures", &["Type", "OpenType"], OT, has_format_target, |s, p| toggle_opentype(s, p, "liga")),
        spec!("type.openType.contextualAlternates", "Contextual Alternates", &["Type", "OpenType"], OT, has_format_target, |s, p| toggle_opentype(
            s, p, "calt"
        )),
        spec!("type.openType.discretionaryLigatures", "Discretionary Ligatures", &["Type", "OpenType"], OT, has_format_target, |s, p| toggle_opentype(
            s, p, "dlig"
        )),
        spec!("type.openType.swash", "Swash", &["Type", "OpenType"], OT, has_format_target, |s, p| toggle_opentype(s, p, "swsh")),
        spec!("type.openType.oldstyle", "Oldstyle", &["Type", "OpenType"], OT, has_format_target, |s, p| toggle_opentype(s, p, "onum")),
        spec!("type.openType.stylisticAlternates", "Stylistic Alternates", &["Type", "OpenType"], OT, has_format_target, |s, p| toggle_opentype(s, p, "salt")),
        spec!("type.openType.titlingAlternates", "Titling Alternates", &["Type", "OpenType"], OT, has_format_target, |s, p| toggle_opentype(s, p, "titl")),
        spec!("type.openType.ornaments", "Ornaments", &["Type", "OpenType"], OT, has_format_target, |s, p| toggle_opentype(s, p, "ornm")),
        spec!("type.openType.ordinals", "Ordinals", &["Type", "OpenType"], OT, has_format_target, |s, p| toggle_opentype(s, p, "ordn")),
        spec!("type.openType.fractions", "Fractions", &["Type", "OpenType"], OT, has_format_target, |s, p| toggle_opentype(s, p, "frac")),
        spec!("type.openType.numerals.default", "Default", &["Type", "OpenType", "Numerals"], NP, has_format_target, |s, p| set_numerals(
            s,
            p,
            NumeralsStyle::Default
        )),
        spec!("type.openType.numerals.lining", "Lining", &["Type", "OpenType", "Numerals"], NP, has_format_target, |s, p| {
            set_numerals(s, p, NumeralsStyle::Lining)
        }),
        spec!("type.openType.numerals.oldstyle", "Oldstyle", &["Type", "OpenType", "Numerals"], NP, has_format_target, |s, p| {
            set_numerals(s, p, NumeralsStyle::Oldstyle)
        }),
        spec!("type.openType.numerals.proportional", "Proportional", &["Type", "OpenType", "Numerals"], NP, has_format_target, |s, p| set_numerals(
            s,
            p,
            NumeralsStyle::Proportional
        )),
        spec!("type.openType.numerals.tabular", "Tabular", &["Type", "OpenType", "Numerals"], NP, has_format_target, |s, p| {
            set_numerals(s, p, NumeralsStyle::Tabular)
        }),
        spec!("type.openType.numerals.proportionalLining", "Proportional Lining", &["Type", "OpenType", "Numerals"], NP, has_format_target, |s, p| {
            set_numerals(s, p, NumeralsStyle::ProportionalLining)
        }),
        spec!("type.openType.numerals.tabularLining", "Tabular Lining", &["Type", "OpenType", "Numerals"], NP, has_format_target, |s, p| set_numerals(
            s,
            p,
            NumeralsStyle::TabularLining
        )),
        spec!("type.openType.numerals.proportionalOldstyle", "Proportional Oldstyle", &["Type", "OpenType", "Numerals"], NP, has_format_target, |s, p| {
            set_numerals(s, p, NumeralsStyle::ProportionalOldstyle)
        }),
        spec!("type.openType.numerals.tabularOldstyle", "Tabular Oldstyle", &["Type", "OpenType", "Numerals"], NP, has_format_target, |s, p| set_numerals(
            s,
            p,
            NumeralsStyle::TabularOldstyle
        )),
        spec!("type.createWorkPath", "Create Work Path", &["Type"], LP, has_text, create_work_path),
        spec!("type.convertToShape", "Convert to Shape", &["Type"], LP, has_text, convert_to_shape),
        spec!("type.rasterizeTypeLayer", "Rasterize Type Layer", &["Type"], LP, has_text, |s, p| s.execute("type.rasterize", p.clone())),
        spec!("type.convertToParagraphText", "Convert to Paragraph Text", &["Type"], LP, has_point_text, to_paragraph),
        spec!("type.convertToPointText", "Convert to Point Text", &["Type"], LP, has_box_text, to_point),
        spec!(
            "type.warpText",
            "Warp Text…",
            &["Type"],
            r##"{"layer":id? or "layers":[id,…]? (default selected Type layers),"range":[startChar,endChar]? (an inline edit's selection; the warp applies to the whole layer),"style":"none|arc|arcLower|arcUpper|arch|bulge|shellLower|shellUpper|flag|wave|fish|rise|fisheye|inflate|squeeze|twist"="arc","orientation":"horizontal|vertical"="horizontal","bend":-100..100=50,"horizontalDistortion":-100..100=0,"verticalDistortion":-100..100=0}"##,
            has_format_target,
            warp_text
        ),
        spec!(
            "type.attachToPath",
            "Type on a Path",
            &[],
            r##"{"layer":id? (default active Type layer),"shape":layerId? (a shape layer; default the work path),"subpath":index=0,"start":px=0 (offset along the path),"at":[x,y]? (instead of "start": begin where the path passes nearest this document point, as a Type tool click does),"flip":bool=false (run along the path the other way, on its other side)}"##,
            has_text,
            attach_to_path
        ),
        spec!(
            "type.setPathPlacement",
            "Set Path Placement",
            &[],
            r##"{"layer":id? (default active Type layer),"start":finite f32 arc-length pixels?,"end":finite f32 arc-length pixels|null?,"flip":bool?}. Updates existing path text; omitted values are preserved. Offsets are text-space pixels in the current travel direction. end:null clears the limit and restores legacy placement; an explicit end must be at least start. Position-locked and fully locked layers are rejected."##,
            is_path_placement_text,
            set_path_placement
        ),
        spec!("type.detachFromPath", "Release Type from Path", &[], LP, is_path_text, detach_from_path),
        spec!("type.updateAllTextLayers", "Update All Text Layers", &["Type"], "{}", has_doc, |s, _| update_all(s)),
        spec!("type.replaceAllMissingFonts", "Replace All Missing Fonts", &["Type"], "{} (with the default family)", any_text, |s, _| replace_fonts(
            s,
            &serde_json::Map::new(),
            true
        )),
        spec!(
            "type.resolveMissingFonts",
            "Resolve Missing Fonts…",
            &["Type"],
            r##"{"map":{"Missing Family":"Installed Family"}?} (no map: list the missing families)"##,
            any_text,
            resolve_missing
        ),
        spec!(
            "type.pasteLoremIpsum",
            "Paste Lorem Ipsum",
            &["Type"],
            r##"{"layer":id?,"at":char? (default end),"end":char? (replace the range between at and end; omit to insert),"new":bool=false (new paragraph text layer)}"##,
            has_doc,
            paste_lorem
        ),
        spec!(
            "type.saveDefaultTypeStyles",
            "Save Default Type Styles",
            &["Type"],
            "{} (from the active type layer; new type layers start from them)",
            has_text,
            |s, _| save_defaults(s)
        ),
        spec!("type.loadDefaultTypeStyles", "Load Default Type Styles", &["Type"], FP, has_defaults, load_defaults),
        spec!(
            "type.resetCharacter",
            "Reset Character",
            &[],
            r##"{"layer":id? or "layers":[id,…]? (default selected Type layers),"size":pt? (0.1..=1296, the Type tool's size option; default 12)} (every character setting back to its default; Sharp anti-aliasing as a second state when it changes)"##,
            has_format_target,
            reset_character
        ),
    ];
    all.extend(sets);
    all
}

#[cfg(test)]
#[path = "type_convert_paragraph_box_tests.rs"]
mod type_convert_paragraph_box_tests;

#[cfg(test)]
#[path = "type_convert_point_wrap_tests.rs"]
mod type_convert_point_wrap_tests;

#[cfg(test)]
#[path = "type_extra_cmds/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "type_reset_character_tests.rs"]
mod type_reset_character_tests;

#[cfg(test)]
#[path = "type_update_all_layers_tests.rs"]
mod update_all_layers_tests;

#[cfg(test)]
#[path = "type_anti_alias_history_tests.rs"]
mod anti_alias_history_tests;

#[cfg(test)]
#[path = "type_missing_fonts_history_tests.rs"]
mod missing_fonts_history_tests;

#[cfg(test)]
#[path = "type_paste_lorem_selection_tests.rs"]
mod type_paste_lorem_selection_tests;
