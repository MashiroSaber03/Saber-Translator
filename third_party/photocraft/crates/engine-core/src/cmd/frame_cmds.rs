//! Photoshop-style image frames: independently editable vector containers with smart content.
use crate::commands::CommandSpec;
use crate::{EngineError, Result, Session};
use photocraft_color::{BlendMode, Color, ColorMode};
use photocraft_doc::{Document, Frame, Layer, LayerContent, LayerId, LiveShape, Path, VectorMask};
use photocraft_geom::Affine;
use photocraft_vector as vector;
use serde_json::{Value, json};

fn bad(msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: "layer.frame".into(), msg: msg.into() }
}
fn has_doc(s: &Session) -> std::result::Result<(), String> {
    s.active().map(|_| ()).ok_or("no document open".into())
}
/// The Frame tool makes no frame in Bitmap or Indexed Color documents (#13886): the reference
/// application's drag does nothing there. Only `layer.new.frame` uses this predicate; Frame from
/// Layers has its own mode guard (`frame_from_layers_enabled`, #18163), while Convert to Frame
/// and the other `layer.frame.*` commands keep today's behaviour.
fn frames_enabled(s: &Session) -> std::result::Result<(), String> {
    let st = s.active().ok_or("no document open")?;
    match st.doc.mode {
        ColorMode::Bitmap => Err("the Frame tool does not work in Bitmap mode".into()),
        ColorMode::Indexed => Err("the Frame tool does not work in Indexed Color mode".into()),
        _ => Ok(()),
    }
}
fn has_layer(s: &Session) -> std::result::Result<(), String> {
    s.active().and_then(|d| d.active_layer).map(|_| ()).ok_or("select a layer".into())
}
/// Frame from Layers, as measured in the reference (#17327): greyed when the one targeted layer
/// is a type or shape layer (those take Convert to Frame), a group or a frame. Pixel layers,
/// the Background, smart objects and the kinds not measured (fill and adjustment layers,
/// artboards, several selected layers) keep it. Bitmap, Indexed Color and Multichannel documents
/// grey it for every layer.
fn frame_from_layers_enabled(s: &Session) -> std::result::Result<(), String> {
    crate::edit_cmds::layer_new_mode_enabled(s)?;
    has_layer(s)?;
    let d = s.active().ok_or("no document open")?;
    if d.selected_layers().len() > 1 {
        return Ok(());
    }
    let l = d.active_layer.and_then(|id| d.doc.layer(id)).ok_or("select a layer")?;
    match &l.content {
        LayerContent::Text(_) | LayerContent::Shape(_) => Err("type and shape layers take Convert to Frame".into()),
        LayerContent::Group(_) if l.frame.is_some() => Err("the layer is already a frame".into()),
        LayerContent::Group(_) if l.artboard().is_none() => Err("a group can't be framed".into()),
        _ => Ok(()),
    }
}
/// Convert to Frame works on a type or shape layer only (#17327).
fn convert_enabled(s: &Session) -> std::result::Result<(), String> {
    let d = s.active().ok_or("no document open")?;
    let l = d.active_layer.and_then(|id| d.doc.layer(id)).ok_or("select a shape or type layer")?;
    match l.content {
        LayerContent::Text(_) | LayerContent::Shape(_) => Ok(()),
        _ => Err("select a shape or type layer".into()),
    }
}
/// The enclosing frame, including a frame's selected content.
pub fn frame_of(doc: &Document, id: LayerId) -> Option<LayerId> {
    let path = doc.path_of(id)?;
    (1..=path.len()).rev().filter_map(|n| doc.layer_at(path.get(..n)?)).find(|l| l.frame.is_some()).map(|l| l.id)
}
fn frame_id(s: &Session, p: &Value) -> Result<LayerId> {
    let id = crate::vector_cmds::layer_id(s, p)?;
    frame_of(&s.active().ok_or(EngineError::NoDocument)?.doc, id).ok_or_else(|| bad("select a frame"))
}
fn check_lock(doc: &Document, id: LayerId) -> Result<()> {
    let locks = doc.effective_locks(id);
    if locks.all || locks.position { Err(bad("the frame or its containing group is locked")) } else { Ok(()) }
}
/// The largest corner radius a frame takes, in pixels (#13875).
pub const MAX_FRAME_RADIUS: f64 = 150_000.0;

/// A star Polygon frame's unit outline (#13876), as the reference application draws it: `sides`
/// outer points, the inner ones at `percent` of the polygon's apothem (not of its radius), the
/// whole star stretched to fill the frame's `w` × `h` box; the outer points rounded by `radius` px.
///
/// The star is built from its live shape, not through `shape.create`, which clamps the ratio to
/// 1 %: 1 % of the apothem is below that (0.8 % of the radius on five sides, 0.5 % on three).
/// The sharp star is stretched to the box first and rounded there, in document pixels, so the arcs
/// stay circular and `radius` is the radius drawn on a frame that isn't square.
pub fn star_path(sides: u64, percent: f64, radius: f64, w: f64, h: f64) -> Result<Path> {
    let sides = sides.clamp(3, 100);
    let inner = percent / 100.0 * (std::f64::consts::PI / sides as f64).cos();
    let sharp = vector::shapes::live_path(&LiveShape::Polygon { rect: [0.0, 0.0, w, h], sides: sides as u32, star_ratio: inner, corner_radius: 0.0 });
    let sized = normalized(&sharp)?.0.transform(&Affine { m: [w, 0.0, 0.0, h, 0.0, 0.0] });
    let rounded = vector::shapes::round_corners_where(sized, radius, |i| vector::shapes::polygon_rounds_vertex(inner, i));
    Ok(rounded.transform(&Affine { m: [1.0 / w, 0.0, 0.0, 1.0 / h, 0.0, 0.0] }))
}

fn geometry(p: &Value) -> Result<Frame> {
    let get = |key: &str| crate::commands::int_i32("layer.new.frame", p, key)?.ok_or_else(|| bad(format!("missing `{key}`")));
    let (x, y, w, h) = (get("x")?, get("y")?, get("width")?, get("height")?);
    if !(1..=300_000).contains(&w) || !(1..=300_000).contains(&h) || x.checked_add(w).is_none() || y.checked_add(h).is_none() {
        return Err(bad("frame sides must be 1..=300000 pixels, within the coordinate range"));
    }
    let shape = p.get("shape").map_or(Some("rectangle"), Value::as_str).ok_or_else(|| bad("shape must be a string"))?;
    // The corner radius in document pixels (#13875); Ellipse and Custom frames have no corners.
    let radius = match p.get("radius") {
        None | Some(Value::Null) => 0.0,
        Some(v) => v
            .as_f64()
            .filter(|r| r.is_finite() && (0.0..=MAX_FRAME_RADIUS).contains(r))
            .ok_or_else(|| bad("radius must be a number from 0 to 150000 pixels"))?,
    };
    let path = match shape {
        "rectangle" | "ellipse" | "triangle" | "polygon" => {
            let sides = p.get("sides").map_or(Some(5), Value::as_u64).ok_or_else(|| bad("sides must be an integer"))?;
            if !(3..=100).contains(&sides) {
                return Err(bad("sides must be 3..=100"));
            }
            let kind = match shape {
                "rectangle" => "rect",
                "ellipse" => "ellipse",
                _ => "polygon",
            };
            let sides = if shape == "triangle" { 3 } else { sides };
            // A Polygon frame's star ratio in percent (#13876); 100 is the plain polygon.
            let star = match p.get("starRatio") {
                None | Some(Value::Null) => 100.0,
                Some(v) => {
                    v.as_f64().filter(|r| r.is_finite() && (1.0..=100.0).contains(r)).ok_or_else(|| bad("starRatio must be a number from 1 to 100 (%)"))?
                }
            };
            if shape == "polygon" && star < 100.0 {
                star_path(sides, star, radius, f64::from(w), f64::from(h))?
            } else if radius > 0.0 && shape != "ellipse" {
                // Rounded at the frame's size, then scaled into its unit outline, so the corners
                // stay circular on a frame that isn't square.
                let (fw, fh) = (f64::from(w), f64::from(h));
                let sized = crate::vector_cmds::shape_path(
                    &json!({"kind": kind, "rect": [0.0, 0.0, fw, fh], "sides": sides, "radius": radius, "cornerRadius": radius}),
                )?;
                sized.transform(&Affine { m: [1.0 / fw, 0.0, 0.0, 1.0 / fh, 0.0, 0.0] })
            } else {
                crate::vector_cmds::shape_path(&json!({"kind": kind, "rect": [0, 0, 1, 1], "sides": sides}))?
            }
        }
        "custom" => {
            let path = crate::vector_cmds::parse_path(p.get("path").ok_or_else(|| bad("a custom frame needs path"))?).map_err(bad)?;
            normalized(&path)?.0
        }
        _ => return Err(bad("shape must be rectangle, ellipse, triangle, polygon or custom")),
    };
    let stroke = p.get("stroke").map(|v| crate::vector_cmds::parse_stroke(v, None, Color::BLACK).map_err(bad)).transpose()?.flatten();
    let f = Frame { path, transform: Affine { m: [f64::from(w), 0.0, 0.0, f64::from(h), f64::from(x), f64::from(y)] }, stroke };
    if !f.valid() {
        return Err(bad("invalid or excessively complex frame geometry"));
    }
    Ok(f)
}
fn normalized(path: &Path) -> Result<(Path, Affine)> {
    let (x0, y0, x1, y1) = path.control_bounds().ok_or_else(|| bad("the outline is empty"))?;
    let (w, h) = (x1 - x0, y1 - y0);
    if ![x0, y0, x1, y1, w, h].iter().all(|v| v.is_finite()) || w <= 0.0 || h <= 0.0 {
        return Err(bad("the outline must have finite nonzero dimensions"));
    }
    let transform = Affine { m: [w, 0.0, 0.0, h, x0, y0] };
    let inverse = transform.inverse().ok_or_else(|| bad("the outline is too small"))?;
    Ok((path.transform(&inverse), transform))
}
/// Keep the clipping path in the ordinary document model, so every compositor and exporter masks it.
pub fn refresh(layer: &mut Layer) {
    if let Some(f) = &layer.frame {
        layer.vector_mask = Some(VectorMask { path: f.outline(), enabled: true, linked: true, density: 1.0, feather: 0.0 });
    }
}
fn info(layer: &Layer) -> Value {
    layer.frame.as_ref().map_or(
        Value::Null,
        |f| json!({"layer":layer.id.0,"name":layer.name,"transform":f.transform.m,"frame":[f.bounds().x0,f.bounds().y0,f.bounds().width(),f.bounds().height()],"stroke":f.stroke,"content":layer.children().and_then(|c| c.first()).map(|l|l.id.0)}),
    )
}
fn query(s: &mut Session, p: &Value) -> Result<Value> {
    let id = frame_id(s, p)?;
    Ok(info(s.active().and_then(|st| st.doc.layer(id)).ok_or(EngineError::NoLayer(id))?))
}
fn new_frame(s: &mut Session, p: &Value) -> Result<Value> {
    let f = geometry(p)?;
    let content = match p.get("layer") {
        None | Some(Value::Null) => None,
        Some(_) => Some(crate::commands::layer_param(s, p)?),
    };
    let name = p.get("name").map(|v| v.as_str().map(str::to_owned).ok_or_else(|| bad("name must be a string"))).transpose()?;
    let gid = s.edit("New Frame", |doc, active| {
        let child = match content {
            None => None,
            Some(id) => {
                check_lock(doc, id)?;
                let l = doc.layer(id).ok_or(EngineError::NoLayer(id))?;
                if !matches!(l.content, LayerContent::Raster(_) | LayerContent::Text(_) | LayerContent::Shape(_) | LayerContent::Smart(_))
                    || doc.is_background(id)
                {
                    return Err(bad("a frame takes a pixel, type, shape or smart object layer other than the Background"));
                }
                if frame_of(doc, id).is_some() {
                    return Err(bad("that layer is already a frame's image"));
                }
                let mut child = if matches!(l.content, LayerContent::Smart(_)) { l.clone() } else { crate::smart_cmds::layer_to_smart(doc, l)? };
                child.id = id;
                Some(child)
            }
        };
        // A frame drawn around a layer is named after it ("Red Frame"); an empty one is "Frame N".
        let name = name.unwrap_or_else(|| child.as_ref().map_or_else(|| doc.next_layer_name("Frame"), |c| format!("{} Frame", c.name)));
        let mut g = Layer::group(name, vec![]);
        g.blend = BlendMode::Normal;
        g.frame = Some(Box::new(f));
        refresh(&mut g);
        // A frame is one row, as in Photoshop: closed, so the next new layer goes above it rather
        // than into it.
        if let LayerContent::Group(group) = &mut g.content {
            group.expanded = false;
        }
        let gid = crate::layer_place::insert_new(doc, content.or(*active), g, crate::layer_place::Place::AutoEditable);
        if let Some(child) = child {
            doc.remove(child.id).ok_or(EngineError::NoLayer(child.id))?;
            doc.layer_mut(gid).and_then(Layer::children_mut).ok_or(EngineError::NoLayer(gid))?.push(child);
        }
        crate::layer_multi_cmds::check_group_depth(doc, "New Frame")?;
        *active = Some(gid);
        Ok(gid)
    })?;
    crate::layer_multi_cmds::reselect(s, vec![gid], Some(gid));
    let mut result = info(s.active().and_then(|st| st.doc.layer(gid)).ok_or(EngineError::NoLayer(gid))?);
    result["shape"] = p.get("shape").cloned().unwrap_or(json!("rectangle"));
    let (x, y, w, h) = (p["x"].clone(), p["y"].clone(), p["width"].clone(), p["height"].clone());
    result["frame"] = json!([x, y, w, h]);
    Ok(result)
}
/// The existing Frame from Layers defaults, without grouping, changing the selection or editing.
pub fn from_layers_defaults(s: &Session, p: &Value) -> Result<(String, photocraft_geom::Rect)> {
    let (_, bounds) = from_layers_source(s, p)?;
    let st = s.active().ok_or(EngineError::NoDocument)?;
    Ok((st.doc.next_layer_name("Frame"), bounds))
}

// The optional single source is the longstanding Background/empty special case, whose image
// conversion must not be replaced by ordinary grouping (including its clipping/frame guards).
fn from_layers_source(s: &Session, p: &Value) -> Result<(Option<(LayerId, bool)>, photocraft_geom::Rect)> {
    // A `layer` of its own (a recorded step names its layer) is what the grouping below takes
    // in, so the frame fits that layer, not whatever is selected.
    let explicit = crate::commands::explicit_layer(s, p)?;
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let ids = explicit.map_or_else(|| st.selected_layers().to_vec(), |id| vec![id]);
    for id in &ids {
        st.doc.layer(*id).ok_or(EngineError::NoLayer(*id))?;
    }
    // A single Background or empty pixel layer can be framed even though ordinary grouping or
    // Smart Object conversion refuses it. Leave mixed selections, clipping chains and the
    // existing frame's image slot to the ordinary grouping path.
    if let [id] = ids.as_slice()
        && let Some(layer) = st.doc.layer(*id)
        && !layer.clipped
        && crate::clip_group::clipped_to(&st.doc, *id).is_empty()
        && frame_of(&st.doc, *id).is_none()
    {
        let background = st.doc.is_background(*id);
        let empty = matches!(&layer.content, LayerContent::Raster(surface) if surface.format().alpha
            && surface.content_bounds().is_empty() && surface.default_pixel().last() == Some(&0.0))
            && !(layer.effects.enabled && !layer.effects.items.is_empty());
        if background || empty {
            let (width, height) = if background { (st.doc.size.width, st.doc.size.height) } else { (1920, 1080) };
            let width = i32::try_from(width).map_err(|_| bad("frame width exceeds the coordinate range"))?;
            let height = i32::try_from(height).map_err(|_| bad("frame height exceeds the coordinate range"))?;
            return Ok((Some((*id, background)), photocraft_geom::Rect::new(0, 0, width, height)));
        }
    }
    let bounds = ids
        .iter()
        .filter_map(|id| st.doc.layer(*id))
        .map(|l| crate::transform_cmds::transform_frame(&st.doc, l))
        .reduce(|a, b| a.union(&b))
        .filter(|b| !b.is_empty())
        .unwrap_or(st.doc.bounds());
    Ok((None, bounds))
}

/// Validate the final clipping frame independently of the source span, before editing content.
fn from_layers_geometry(bounds: photocraft_geom::Rect, p: &Value) -> Result<Frame> {
    if p.get("width").is_none() && p.get("height").is_none() {
        return geometry(&json!({"x":bounds.x0,"y":bounds.y0,"width":bounds.width(),"height":bounds.height()}));
    }
    let dimension = |key: &str, old: f64| -> Result<f64> {
        p.get(key)
            .map_or(Ok(old), |v| v.as_f64().filter(|v| v.is_finite() && (1.0..=300_000.0).contains(v)).ok_or_else(|| bad(format!("{key} must be 1..=300000"))))
    };
    let (old_w, old_h) = (f64::from(bounds.width()), f64::from(bounds.height()));
    let (w, h) = (dimension("width", old_w)?, dimension("height", old_h)?);
    // The source can span more than a valid frame. Size the safe unit outline first,
    // then validate the final clipping frame; the embedded content is never resized.
    let mut frame = geometry(&json!({"x":0,"y":0,"width":1,"height":1}))?;
    frame.transform.m = [w, 0.0, 0.0, h, f64::from(bounds.x0) + (old_w - w) / 2.0, f64::from(bounds.y0) + (old_h - h) / 2.0];
    if !frame.valid() {
        return Err(bad("invalid frame size or position"));
    }
    Ok(frame)
}

fn frame_from_layers(s: &mut Session, p: &Value) -> Result<Value> {
    let (single, bounds) = from_layers_source(s, p)?;
    let f = from_layers_geometry(bounds, p)?;
    let frame_bounds = f.bounds();
    if let Some((id, background)) = single {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let opts = crate::group_options::GroupOptions::parse("layer.groupLayers", p)?;
        let name = opts.name.clone().unwrap_or_else(|| st.doc.next_layer_name("Frame"));
        let gid = s.edit("Add Frame to Layers", |doc, active| {
            let layer = doc.layer(id).ok_or(EngineError::NoLayer(id))?;
            let mut image = if background { crate::smart_cmds::layer_to_smart(doc, layer)? } else { crate::smart_cmds::empty_layer_to_smart(doc, layer)? };
            image.visible = true;
            let mut frame = Layer::group(name, vec![image]);
            opts.apply(&mut frame, false);
            frame.blend = BlendMode::Normal;
            frame.frame = Some(Box::new(f));
            refresh(&mut frame);
            let gid = frame.id;
            *doc.layer_mut(id).ok_or(EngineError::NoLayer(id))? = frame;
            crate::layer_multi_cmds::check_group_depth(doc, "Add Frame to Layers")?;
            *active = Some(gid);
            Ok(gid)
        })?;
        crate::layer_multi_cmds::reselect(s, vec![gid], Some(gid));
        return Ok(json!({"layer": gid.0, "frame": [frame_bounds.x0, frame_bounds.y0, frame_bounds.width(), frame_bounds.height()]}));
    }
    let st = s.active().ok_or(EngineError::NoDocument)?;
    // The frame is the next "Frame N", as an empty frame is, unless the caller names it (#17329).
    // A blank name is no name, as it is to the grouping; one that is not text is left for it to refuse.
    let mut grouping = p.clone();
    // Size belongs to the outer frame, not to Group from Layers' command schema.
    if let Some(params) = grouping.as_object_mut() {
        params.remove("width");
        params.remove("height");
    }
    if p.get("name").is_none_or(|n| n.is_null() || n.as_str().is_some_and(|n| n.trim().is_empty())) {
        grouping["name"] = json!(st.doc.next_layer_name("Frame"));
    }
    let journal = s.journal.len();
    let grouped = s.execute("layer.new.groupFromLayers", grouping)?;
    let id = LayerId(grouped.get("layer").and_then(Value::as_u64).ok_or_else(|| bad("grouping returned no layer"))?);
    let r = s.edit("Add Frame to Layers", |doc, _| {
        let group = doc.layer(id).ok_or(EngineError::NoLayer(id))?;
        let mut children = group.children().ok_or_else(|| bad("not a group"))?.to_vec();
        // A frame shows what it frames: when every layer it takes in is hidden, show them so the
        // smart object renders, as the reference does (#17330). A selection that also holds a
        // visible layer keeps its hidden layers hidden, as Convert to Smart Object does.
        if children.iter().all(|child| !child.visible) {
            for child in &mut children {
                child.visible = true;
            }
        }
        // The image keeps the name of the upper layer it holds, not the frame's (#17329).
        let name = children.last().map_or_else(|| group.name.clone(), |upper| upper.name.clone());
        let image = crate::smart_cmds::layers_to_smart(doc, &name, children)?;
        let l = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        if let Some(children) = l.children_mut() {
            *children = vec![image];
        }
        l.frame = Some(Box::new(f));
        l.blend = BlendMode::Normal;
        refresh(l);
        Ok(())
    });
    match r {
        Ok(()) => {
            if let Some(st) = s.active_mut() {
                st.history.purge_last();
            }
            Ok(json!({"layer":id.0,"frame":[frame_bounds.x0,frame_bounds.y0,frame_bounds.width(),frame_bounds.height()]}))
        }
        Err(e) => {
            // The group couldn't be framed: take the grouping back, leaving nothing to redo and
            // no grouping step to record.
            s.rollback();
            s.journal.truncate(journal);
            Err(e)
        }
    }
}
/// The frame stroke widths the reference application takes, in pixels (#19676).
pub const FRAME_STROKE_WIDTH: std::ops::RangeInclusive<f64> = 0.0..=288.0;

/// The history step of the frame task bar's stroke swatch, width and alignment (#19676).
pub const SET_FRAME_STROKE: &str = "Set Frame Stroke";

/// `stroke` with its width clamped to [`FRAME_STROKE_WIDTH`], and the warning naming the clamp when it moved. A
/// width equal to the frame's `current` one is kept as it is, so restoring a wider stroke the frame already had (a
/// cancelled swatch preview resends the whole stroke) doesn't narrow it.
fn clamped_stroke(stroke: &Value, current: Option<f32>) -> (Value, Option<String>) {
    let mut v = stroke.clone();
    let Some(w) = v.get("width").and_then(Value::as_f64).filter(|w| w.is_finite()) else { return (v, None) };
    let near = w.clamp(*FRAME_STROKE_WIDTH.start(), *FRAME_STROKE_WIDTH.end());
    if near == w || current.is_some_and(|c| f64::from(c) == w) {
        return (v, None);
    }
    v["width"] = json!(near);
    let (lo, hi) = (FRAME_STROKE_WIDTH.start(), FRAME_STROKE_WIDTH.end());
    (v, Some(format!("the stroke width must be between {lo} and {hi} px; the closest value, {near} px, was used instead of {w} px")))
}

fn set(s: &mut Session, p: &Value) -> Result<Value> {
    if !["transform", "stroke", "name"].iter().any(|key| p.get(key).is_some()) {
        return Err(bad("supply transform, stroke or name"));
    }
    // The Frame tool moves a frame as a "Move" step (#13880), the frame task bar's stroke cells make a "Set Frame
    // Stroke" step (#19676); every other change is "Frame Properties".
    let step = match p.get("historyName") {
        None | Some(Value::Null) => "Frame Properties",
        Some(v) if v.as_str() == Some("Move") => "Move",
        Some(v) if v.as_str() == Some(SET_FRAME_STROKE) => {
            if p.get("stroke").is_none() || p.get("transform").is_some() || p.get("name").is_some() {
                return Err(bad("`historyName` \"Set Frame Stroke\" takes a stroke and no transform or name"));
            }
            SET_FRAME_STROKE
        }
        Some(_) => return Err(bad("`historyName` must be \"Move\", \"Set Frame Stroke\" or null")),
    };
    let id = frame_id(s, p)?;
    let warning = s.edit(step, |doc, _| {
        check_lock(doc, id)?;
        let l = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let f = l.frame.as_mut().ok_or_else(|| bad("not a frame"))?;
        if let Some(v) = p.get("transform") {
            let m: [f64; 6] = serde_json::from_value(v.clone()).map_err(|_| bad("transform must be six finite numbers"))?;
            f.transform = Affine { m };
        }
        let mut warning = None;
        if let Some(v) = p.get("stroke") {
            let (v, w) = clamped_stroke(v, f.stroke.as_ref().map(|st| st.width));
            f.stroke = crate::vector_cmds::parse_stroke(&v, f.stroke.clone(), Color::BLACK).map_err(bad)?;
            warning = w;
        }
        if let Some(v) = p.get("name") {
            l.name = v.as_str().ok_or_else(|| bad("name must be a string"))?.into();
        }
        if !f.valid() {
            return Err(bad("invalid frame geometry or stroke"));
        }
        refresh(l);
        Ok(warning)
    })?;
    // A stroke step that ends where it began, such as a swatch preview the user cancelled, is no step (#19676).
    if step == SET_FRAME_STROKE && s.active().is_some_and(step_unchanged) {
        s.rollback();
    }
    let mut out = info(s.active().and_then(|st| st.doc.layer(id)).ok_or(EngineError::NoLayer(id))?);
    if let Some(w) = warning {
        out["warning"] = json!(w);
    }
    Ok(out)
}

/// Whether the latest "Set Frame Stroke" step left the whole document as the step found it. A step that a coalesce
/// key shares with another frame's change is a step still, so taking it back can't drop that change. The documents
/// share their unchanged tiles, so the comparison doesn't read their pixels.
fn step_unchanged(st: &crate::DocState) -> bool {
    st.history.undo_label() == Some(SET_FRAME_STROKE) && st.history.recorded_before().is_some_and(|before| *before == *st.doc)
}
fn convert(s: &mut Session, p: &Value) -> Result<Value> {
    let id = crate::vector_cmds::layer_id(s, p)?;
    s.edit("Convert to Frame", |doc, active| {
        check_lock(doc, id)?;
        let l = doc.layer(id).ok_or(EngineError::NoLayer(id))?;
        let outline = match &l.content {
            LayerContent::Shape(sh) => sh.path.clone(),
            LayerContent::Text(t) => crate::type_extra_cmds::text_path(doc, t),
            _ => return Err(bad("select a shape or type layer")),
        };
        let (path, transform) = normalized(&outline)?;
        let mut f = Frame { path, transform, stroke: None };
        if p.get("width").is_some() || p.get("height").is_some() {
            let [a, b, c, d, x, y] = f.transform.m;
            let n = |k: &str, old: f64| -> Result<f64> {
                match p.get(k) {
                    None => Ok(old),
                    Some(v) => v.as_f64().filter(|v| v.is_finite() && (1.0..=300_000.0).contains(v)).ok_or_else(|| bad(format!("{k} must be 1..=300000"))),
                }
            };
            // The frame keeps the layer's centre, as in the reference (#17325): a new width or height moves the
            // origin by half the change. `normalized` gives an axis-aligned transform, so `b` and `c` are 0.
            let (w, h) = (n("width", a)?, n("height", d)?);
            f.transform.m = [w, b, c, h, x + (a - w) / 2.0, y + (d - h) / 2.0];
        }
        if !f.valid() {
            return Err(bad("invalid converted frame"));
        }
        let name = p.get("name").map(|v| v.as_str().ok_or_else(|| bad("name must be a string"))).transpose()?.unwrap_or(&l.name).to_string();
        let l = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        l.content = LayerContent::Group(photocraft_doc::Group { children: vec![], expanded: false, artboard: None, frame_stroke: None });
        l.name = name;
        l.frame = Some(Box::new(f));
        l.mask = None;
        l.effects = Default::default();
        // The group would otherwise still carry the type or shape layer's PSD content blocks.
        l.fill_cache = None;
        l.psd_blocks.retain(|(k, _)| !crate::vector_cmds::SHAPE_BLOCKS.contains(&k) && !matches!(k, b"TySh" | b"tySh" | b"lmfx"));
        l.blend = BlendMode::Normal;
        refresh(l);
        *active = Some(id);
        Ok(())
    })?;
    Ok(info(s.active().and_then(|st| st.doc.layer(id)).ok_or(EngineError::NoLayer(id))?))
}
/// Insert/replace the image, preserving the container's identity and placement.
pub fn put_content(doc: &mut Document, id: LayerId, layer: Layer) -> Result<()> {
    check_lock(doc, id)?;
    let l = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
    if l.frame.is_none() {
        return Err(bad("not a frame"));
    }
    let children = l.children_mut().ok_or_else(|| bad("frame is not a container"))?;
    *children = vec![layer];
    Ok(())
}
/// Refuse an occupied frame before command dispatch can settle a floating selection.
pub(crate) fn precheck_set_content(s: &Session, p: &Value) -> Result<()> {
    let id = frame_id(s, p)?;
    let replace = p.get("replace").map_or(Some(false), Value::as_bool).ok_or_else(|| bad("replace must be a boolean"))?;
    let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
    if !replace && doc.layer(id).and_then(Layer::children).is_some_and(|children| !children.is_empty()) {
        return Err(bad("the frame already has content; pass replace: true to replace it"));
    }
    Ok(())
}
fn set_content(s: &mut Session, p: &Value) -> Result<Value> {
    let id = frame_id(s, p)?;
    let source = LayerId(p.get("content").and_then(Value::as_u64).ok_or_else(|| bad("content must name an image layer"))?);
    let copy = p.get("copy").map_or(Some(false), Value::as_bool).ok_or_else(|| bad("copy must be a boolean"))?;
    let replace = p.get("replace").map_or(Some(false), Value::as_bool).ok_or_else(|| bad("replace must be a boolean"))?;
    let child_id = s.edit("Replace Frame Content", |doc, active| {
        check_lock(doc, source)?;
        let src = doc.layer(source).ok_or(EngineError::NoLayer(source))?;
        if !matches!(src.content, LayerContent::Raster(_) | LayerContent::Smart(_)) || frame_of(doc, source) == Some(source) {
            return Err(bad("content must be a pixel or smart object layer"));
        }
        // A frame's content is thrown away only when the caller asks (#17321).
        if !replace && doc.layer(id).and_then(Layer::children).is_some_and(|c| !c.is_empty()) {
            return Err(bad("the frame already has content; pass replace: true to replace it"));
        }
        let mut child = if matches!(src.content, LayerContent::Smart(_)) { src.clone() } else { crate::smart_cmds::layer_to_smart(doc, src)? };
        if copy {
            child = child.duplicate();
        } else {
            child.id = source;
            doc.remove(source).ok_or(EngineError::NoLayer(source))?;
        }
        let child_id = child.id;
        put_content(doc, id, child)?;
        *active = Some(id);
        Ok(child_id)
    })?;
    Ok(json!({"layer":id.0,"content":child_id.0}))
}
fn fit(s: &mut Session, p: &Value) -> Result<Value> {
    let id = frame_id(s, p)?;
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let l = st.doc.layer(id).ok_or(EngineError::NoLayer(id))?;
    let f = l.frame.as_ref().ok_or_else(|| bad("not a frame"))?.clone();
    let child = l.children().and_then(|c| c.first()).ok_or_else(|| bad("the frame has no image"))?;
    check_lock(&st.doc, id)?;
    check_lock(&st.doc, child.id)?;
    // Transparent margins are part of a placed image. Fitting its painted-pixel bounds would
    // progressively zoom a PNG on every click; use the immutable source canvas instead.
    if let LayerContent::Smart(smart) = &child.content
        && smart.warp.is_none()
        && smart.perspective.is_none()
        && let Some([x0, y0, x1, y1]) = crate::smart_cmds::source_box(&st.doc, smart)
    {
        let (w, h) = (x1 - x0, y1 - y0);
        if w <= 0.0 || h <= 0.0 {
            return Err(bad("the frame image has no canvas"));
        }
        match p.get("mode").map_or(Some("contentToFrame"), Value::as_str) {
            Some("frameToContent") => {
                let transform = smart.transform.mul(&Affine { m: [w, 0.0, 0.0, h, x0, y0] });
                return set(s, &json!({"layer":id.0,"transform":transform.m}));
            }
            Some("contentToFrame") => {
                let [a, b, c, d, _, _] = f.transform.m;
                let (fw, fh) = (a.hypot(b), c.hypot(d));
                let k = (fw / w).max(fh / h);
                let transform =
                    f.transform.mul(&Affine { m: [k / fw, 0.0, 0.0, k / fh, (1.0 - w * k / fw) / 2.0 - x0 * k / fw, (1.0 - h * k / fh) / 2.0 - y0 * k / fh] });
                let child_id = child.id;
                let relative = transform.mul(&smart.transform.inverse().ok_or_else(|| bad("the frame image has a degenerate transform"))?);
                // The same path as `edit.transform`, so the image's linked masks and Smart Filter
                // mask move with it.
                return s.edit("Fit Content to Frame", |doc, _| {
                    crate::transform_cmds::transform_by(doc, child_id, relative, photocraft_algo::transform::Interp::Bicubic)?;
                    Ok(json!({"layer":id.0,"content":child_id.0}))
                });
            }
            _ => return Err(bad("mode must be contentToFrame or frameToContent")),
        }
    }
    let b = crate::transform_cmds::transform_frame(&st.doc, child);
    if b.is_empty() {
        return Err(bad("the frame content is empty"));
    }
    match p.get("mode").map_or(Some("contentToFrame"), Value::as_str) {
        Some("frameToContent") => set(s, &json!({"layer":id.0,"transform":[b.width(),0,0,b.height(),b.x0,b.y0]})),
        Some("contentToFrame") => {
            let [a, bv, c, d, _, _] = f.transform.m;
            let (w, h) = (a.hypot(bv), c.hypot(d));
            let k = (w / f64::from(b.width())).max(h / f64::from(b.height()));
            let (nw, nh) = (f64::from(b.width()) * k / w, f64::from(b.height()) * k / h);
            let quad = [
                (-0.5 * (nw - 1.0), -0.5 * (nh - 1.0)),
                (0.5 * (nw + 1.0), -0.5 * (nh - 1.0)),
                (0.5 * (nw + 1.0), 0.5 * (nh + 1.0)),
                (-0.5 * (nw - 1.0), 0.5 * (nh + 1.0)),
            ]
            .map(|(x, y)| {
                let q = f.transform.apply(photocraft_geom::Point::new(x, y));
                [q.x, q.y]
            });
            s.execute("edit.transform", json!({"layer":child.id.0,"rect":[b.x0,b.y0,b.x1,b.y1],"quad":quad}))
        }
        _ => Err(bad("mode must be contentToFrame or frameToContent")),
    }
}
pub fn specs() -> Vec<CommandSpec> {
    let spec = |id, label, params, enabled, run| CommandSpec { id, label, params, menu: &[], shortcut: None, journal: true, enabled, run };
    vec![
        spec(
            "layer.new.frame",
            "New Frame",
            r#"{"x":i32,"y":i32,"width":u32,"height":u32,"shape":"rectangle|ellipse|triangle|polygon|custom"="rectangle","sides":3..100=5,"radius":0..150000=0 (px; rounds Rectangle, Triangle and Polygon corners),"starRatio":1..100=100 (%, Polygon: below 100 a star filling the box),"path":object?,"stroke":object|null?,"layer":id?,"name":str?} → {layer,frame:[x,y,w,h],shape}"#,
            frames_enabled,
            new_frame,
        ),
        CommandSpec {
            menu: &["Layer", "New"],
            ..spec(
                "layer.new.frameFromLayers",
                "Frame from Layers",
                r#"{"layer":id?,"name":str?,"width":px?,"height":px?}"#,
                frame_from_layers_enabled,
                frame_from_layers,
            )
        },
        spec(
            "layer.frame.set",
            "Frame Properties",
            r#"{"layer":id?,"transform":[a,b,c,d,x,y]?,"stroke":object|null?,"name":str?,"historyName":"Move|Set Frame Stroke"?}"#,
            has_doc,
            set,
        ),
        CommandSpec { journal: false, ..spec("layer.frame.info", "Frame Info", r#"{"layer":id?}"#, has_doc, query) },
        CommandSpec {
            menu: &["Layer", "New"],
            ..spec("layer.frame.convert", "Convert to Frame", r#"{"layer":id?,"name":str?,"width":px?,"height":px?}"#, convert_enabled, convert)
        },
        spec(
            "layer.frame.setContent",
            "Replace Frame Content",
            r#"{"layer":id?,"content":id,"copy":bool=false,"replace":bool=false}: a layer dragged into a frame keeps its original size; a frame that has content keeps it unless replace is true"#,
            has_doc,
            set_content,
        ),
        spec("layer.frame.fit", "Fit Frame / Content", r#"{"layer":id?,"mode":"contentToFrame|frameToContent"="contentToFrame"}"#, has_doc, fit),
    ]
}
#[cfg(test)]
mod content_name_tests;
#[cfg(test)]
mod convert_resize_tests;
#[cfg(test)]
mod enabled_by_kind_tests;
#[cfg(test)]
#[path = "frame_task_bar_stroke_tests.rs"]
mod frame_task_bar_stroke_tests;
#[cfg(test)]
mod from_layers_background_tests;
#[cfg(test)]
mod from_layers_hidden_tests;
#[cfg(test)]
mod from_layers_names_tests;
#[cfg(test)]
mod from_layers_size_tests;
#[cfg(test)]
mod mode_tests;
#[cfg(test)]
mod radius_tests;
#[cfg(test)]
mod star_tests;
#[cfg(test)]
mod tests;
