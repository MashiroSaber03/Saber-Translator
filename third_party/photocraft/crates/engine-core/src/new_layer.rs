//! Layer › New › Layer: Photoshop's New Layer options (name, Use Previous Layer to Create Clipping
//! Mask, color label, mode, opacity, and Fill with neutral color), applied in one history step.

use photocraft_doc::{BlendMode, Document, LabelColor, Layer, LayerId};
use serde_json::{Value, json};

use crate::{EngineError, Result, Session};

const CMD: &str = "layer.new.layer";

/// Internal per-invocation provenance: the Layers panel footer's Alt+click dialog. It places the
/// layer as the menu does (#20886), except in the cases #20886 did not measure, which keep their
/// earlier placement: with [`FOOTER_CTRL`], and with Fill with neutral color.
pub const FOOTER_ORIGIN: &str = "_fromLayersFooter";

/// Internal provenance beside [`FOOTER_ORIGIN`]: the Alt+click also held Ctrl (⌘), the footer's
/// "new layer below" modifier. Not measured with Alt (#20886), so the dialog keeps the placement it
/// had before: beside the active layer, as Alt+click alone placed it.
pub const FOOTER_CTRL: &str = "_fromLayersFooterCtrl";

fn bad(msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: CMD.into(), msg: msg.into() }
}

fn footer_origin(p: &Value, key: &str) -> Result<bool> {
    match p.get(key) {
        None | Some(Value::Null) => Ok(false),
        Some(value) => value.as_bool().ok_or_else(|| bad(format!("`{key}` must be true or false"))),
    }
}

/// The modes the New Layer dialog greys for `doc` (RGB 32-bit, Lab 8/16-bit, Grayscale; #17369, #18166).
pub fn greyed_modes(doc: &Document) -> &'static [BlendMode] {
    crate::pixel_fill::greyed_layer_modes(doc.mode, doc.depth)
}

fn check_mode_available(s: &Session, mode: BlendMode) -> Result<()> {
    match s.active() {
        Some(st) => crate::pixel_fill::check_layer_mode_available(CMD, &st.doc, mode),
        None => Ok(()),
    }
}

/// Refuse an unavailable mode before dispatch can settle a floating selection or the UI can commit a transform.
pub(crate) fn precheck_mode(s: &Session, p: &Value) -> Result<()> {
    let _ = footer_origin(p, FOOTER_ORIGIN)?;
    let _ = footer_origin(p, FOOTER_CTRL)?;
    if let Some(mode) = p.get("mode").and_then(Value::as_str).and_then(crate::commands::parse_blend) {
        check_mode_available(s, mode)?;
    }
    Ok(())
}

/// The color that leaves everything below unchanged in `mode` (Photoshop's "Fill with
/// Multiply-neutral color (white)"), as RGB, and its name. `None` for modes that have none.
pub fn neutral_color(mode: BlendMode) -> Option<([f32; 3], &'static str)> {
    use BlendMode::*;
    match mode {
        Darken | Multiply | ColorBurn | LinearBurn | DarkerColor | Divide => Some(([1.0; 3], "white")),
        Lighten | Screen | ColorDodge | LinearDodge | LighterColor | Difference | Exclusion | Subtract => Some(([0.0; 3], "black")),
        Overlay | SoftLight | HardLight | VividLight | LinearLight | PinLight => Some(([0.5; 3], "50% gray")),
        _ => None,
    }
}

/// A New Layer call's params, checked.
pub(crate) struct NewLayer {
    clip: bool,
    mode: BlendMode,
    opacity: f32,
    label: LabelColor,
    neutral: Option<[f32; 3]>,
    below: bool,
    from_footer: bool,
    /// [`FOOTER_CTRL`] with [`FOOTER_ORIGIN`].
    footer_ctrl: bool,
    name: Option<String>,
}

/// `layer.new.layer`: a pixel layer above the topmost selected layer (or inside it
/// when it is an open group), joining the clip group it lands in, from the menu and the Layers
/// panel's Alt+click dialog alike (#20886). Explicit below keeps its active-layer placement, and so
/// do the dialog's cases #20886 did not measure: Ctrl+Alt-click and Fill with neutral color.
pub fn run(s: &mut Session, p: &Value) -> Result<Value> {
    let NewLayer { clip, mode, opacity, label, neutral, below, from_footer, footer_ctrl, name } = parse(p)?;
    check_mode_available(s, mode)?;
    let earlier_footer = from_footer && (footer_ctrl || neutral.is_some());
    let top =
        if below || earlier_footer { None } else { s.active().and_then(|st| crate::layer_place::new_layer_selection_anchor(&st.doc, st.selected_layers())) };
    let id = s.edit("New Layer", |doc, active| {
        // The edit has saved the original selection for Undo. Use the chosen
        // anchor for placement until the new layer becomes active.
        *active = top.or(*active);
        let place = crate::layer_place::new_plain_layer(doc, *active, below, earlier_footer);
        let name = name.clone().unwrap_or_else(|| doc.next_layer_suggestion());
        let mut layer = Layer::raster(name, doc.pixel_format());
        layer.blend = mode;
        layer.opacity = opacity;
        layer.label = label;
        if let Some(rgb) = neutral {
            let bounds = doc.bounds();
            let surface = layer.surface_mut().ok_or_else(|| bad("a new pixel layer has no pixels"))?;
            let px = photocraft_raster::from_rgba(&surface.format(), [rgb[0], rgb[1], rgb[2], 1.0]);
            surface.fill_rect(bounds, &px);
        }
        let id = crate::layer_place::insert_new(doc, *active, layer, place);
        crate::clip_group::settle(doc, &[id], &Default::default(), clip);
        if neutral.is_some() && !below && !from_footer && active.is_some_and(|a| loose_layer(doc, a)) {
            nest_on_covered_board(doc, id, doc.bounds());
        }
        *active = Some(id);
        Ok(id)
    })?;
    Ok(json!({ "layer": id.0 }))
}

/// `id` is a top-level layer that is neither a group (an artboard included) nor the Background:
/// #19649's measured anchor.
fn loose_layer(doc: &Document, id: LayerId) -> bool {
    doc.path_of(id).is_some_and(|path| path.len() == 1) && doc.layer(id).is_some_and(|l| l.children().is_none()) && !doc.is_background(id)
}

/// A neutral-filled layer made above a [`loose_layer`] joins the topmost artboard its pixels
/// (`filled`) cover, on top of its stack, as in Photoshop (#19649). It stays at the top level when
/// it is clipped (its base is there) or that board is locked against auto-nesting. Not measured,
/// so unchanged: an empty new layer, one placed below or from the Layers panel footer, and one made
/// with a group, an artboard (#19648 keeps that one at the top level) or the Background active.
fn nest_on_covered_board(doc: &mut Document, id: LayerId, filled: photocraft_geom::Rect) {
    if doc.path_of(id).is_none_or(|path| path.len() != 1) || doc.layer(id).is_none_or(|l| l.clipped) {
        return;
    }
    let Some(board) = doc.artboards().into_iter().rev().find(|(_, _, b)| !b.rect.intersect(&filled).is_empty()).map(|(board, _, _)| board) else {
        return;
    };
    if doc.layer(board).is_none_or(|l| l.locks.artboard || l.locks.all || l.children().is_none()) {
        return;
    }
    if let Some(layer) = doc.remove(id)
        && let Some(children) = doc.layer_mut(board).and_then(Layer::children_mut)
    {
        children.push(layer);
    }
}

/// Check a New Layer call's params without running it (Free Transform applies its box before a
/// new layer only when the new layer can be made).
pub(crate) fn parse(p: &Value) -> Result<NewLayer> {
    let flag = |k: &str| match p.get(k) {
        None | Some(Value::Null) => Ok(false),
        Some(v) => v.as_bool().ok_or_else(|| bad(format!("`{k}` must be true or false"))),
    };
    let clip = flag("clipToPrevious")?;
    let fill_neutral = flag("fillNeutral")?;
    let mode = match p.get("mode") {
        None | Some(Value::Null) => BlendMode::Normal,
        Some(v) => {
            let name = v.as_str().ok_or_else(|| bad("`mode` must be a blend mode name"))?;
            crate::commands::parse_blend(name).filter(|m| *m != BlendMode::PassThrough).ok_or_else(|| bad(format!("unknown layer blend mode `{name}`")))?
        }
    };
    let opacity = match p.get("opacity") {
        None | Some(Value::Null) => 1.0,
        Some(v) => v.as_f64().filter(|o| o.is_finite()).ok_or_else(|| bad("`opacity` must be a number from 0 to 1"))?.clamp(0.0, 1.0) as f32,
    };
    let label = match p.get("color") {
        None | Some(Value::Null) => LabelColor::None,
        Some(v) => v.as_str().and_then(LabelColor::from_id).ok_or_else(|| bad(format!("`color` must be a layer color id, not {v}")))?,
    };
    let neutral =
        if fill_neutral { Some(neutral_color(mode).ok_or_else(|| bad(format!("{} has no neutral color to fill with", mode.label())))?.0) } else { None };
    let below = match p.get("position") {
        None | Some(Value::Null) => false,
        Some(v) => match v.as_str() {
            Some("above") => false,
            Some("below") => true,
            _ => return Err(bad("`position` must be above or below")),
        },
    };
    let name = match p.get("name") {
        None | Some(Value::Null) => None,
        Some(v) => Some(v.as_str().ok_or_else(|| bad("`name` must be a string"))?.to_string()),
    };
    let from_footer = footer_origin(p, FOOTER_ORIGIN)?;
    let footer_ctrl = from_footer && footer_origin(p, FOOTER_CTRL)?;
    Ok(NewLayer { clip, mode, opacity, label, neutral, below, from_footer, footer_ctrl, name })
}

#[cfg(test)]
#[path = "new_layer_multi_selection_tests.rs"]
mod new_layer_multi_selection_tests;

#[cfg(test)]
mod tests {
    use crate::Session;
    use photocraft_doc::{BlendMode, LabelColor};
    use photocraft_geom::Rect;
    use serde_json::json;

    /// A document with a busy Background: every pixel a different colour.
    fn busy(mode: &str, depth: u32) -> Session {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 32, "height": 32, "mode": mode, "depth": depth})).unwrap();
        s.edit("busy", |doc, active| {
            let surf = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
            let fmt = surf.format();
            for y in 0..32 {
                for x in 0..32 {
                    let rgba = [x as f32 / 31.0, y as f32 / 31.0, ((x * 7 + y * 3) % 32) as f32 / 31.0, 1.0];
                    surf.fill_rect(Rect::new(x, y, x + 1, y + 1), &photocraft_raster::from_rgba(&fmt, rgba));
                }
            }
            Ok(())
        })
        .unwrap();
        s
    }

    #[test]
    fn options_apply_in_one_step() {
        let mut s = busy("rgb", 8);
        let steps = s.active().unwrap().history.past_len();
        let id =
            s.execute("layer.new.layer", json!({"name": "Shade", "mode": "Overlay", "opacity": 0.4, "color": "blue", "fillNeutral": true})).unwrap()["layer"]
                .as_u64()
                .unwrap();
        let st = s.active().unwrap();
        assert_eq!(st.history.past_len(), steps + 1);
        let l = st.doc.layer(photocraft_doc::LayerId(id)).unwrap();
        assert_eq!((l.name.as_str(), l.blend, l.opacity, l.label), ("Shade", BlendMode::Overlay, 0.4, LabelColor::Blue));
        assert_eq!(st.active_layer, Some(l.id));
        // Defaults: what the Layers panel button makes.
        s.execute("layer.new.layer", json!({})).unwrap();
        let st = s.active().unwrap();
        let l = st.doc.layers.last().unwrap();
        assert_eq!((l.blend, l.opacity, l.label, l.clipped), (BlendMode::Normal, 1.0, LabelColor::None, false));
        assert_eq!(l.surface().unwrap().tile_count(), 0);
    }

    /// `position: below` (⌘/Ctrl-click on the panel button) lands under the active layer; the
    /// Background stays at the bottom, so below it the layer lands above it.
    #[test]
    fn position_below_lands_under_the_active_layer() {
        let mut s = busy("rgb", 8);
        let names = |s: &Session| s.active().unwrap().doc.layers.iter().map(|l| l.name.clone()).collect::<Vec<_>>();
        s.execute("layer.new.layer", json!({"name": "A"})).unwrap();
        let below = s.execute("layer.new.layer", json!({"name": "Below", "position": "below"})).unwrap()["layer"].as_u64().unwrap();
        assert_eq!(names(&s), ["Background", "Below", "A"]);
        assert_eq!(s.active().unwrap().active_layer, Some(photocraft_doc::LayerId(below)));
        s.execute("layer.new.layer", json!({"name": "Above", "position": "above"})).unwrap();
        assert_eq!(names(&s), ["Background", "Below", "Above", "A"]);
        let bg = s.active().unwrap().doc.layers[0].id.0;
        s.execute("layer.select", json!({"layer": bg})).unwrap();
        s.execute("layer.new.layer", json!({"name": "OverBg", "position": "below"})).unwrap();
        assert_eq!(names(&s), ["Background", "OverBg", "Below", "Above", "A"]);
    }

    /// Bad params are errors, never panics, and change nothing.
    #[test]
    fn bad_params_are_errors() {
        let mut s = busy("rgb", 8);
        let n = s.active().unwrap().doc.layers.len();
        for p in [
            json!({"mode": "Pass Through"}),
            json!({"mode": "Sparkle"}),
            json!({"mode": 3}),
            json!({"opacity": "half"}),
            json!({"color": "plaid"}),
            json!({"color": 1}),
            json!({"fillNeutral": true}),
            json!({"fillNeutral": true, "mode": "Hue"}),
            json!({"fillNeutral": "yes"}),
            json!({"clipToPrevious": 1}),
            json!({"name": 7}),
            json!({"position": "sideways"}),
            json!({"position": 1}),
        ] {
            assert!(s.execute("layer.new.layer", p.clone()).is_err(), "{p}");
        }
        assert_eq!(s.active().unwrap().doc.layers.len(), n);
        // Out-of-range opacity is clamped, as layer.setProps does.
        s.execute("layer.new.layer", json!({"opacity": 7})).unwrap();
        assert_eq!(s.active().unwrap().doc.layers.last().unwrap().opacity, 1.0);
    }
}

#[cfg(test)]
#[path = "new_layer_modes_gray_lab16_tests.rs"]
mod new_layer_modes_gray_lab16_tests;

#[cfg(test)]
#[path = "new_layer_collapsed_artboard_tests.rs"]
mod new_layer_collapsed_artboard_tests;

#[cfg(test)]
#[path = "new_layer_neutral_fill_artboard_tests.rs"]
mod new_layer_neutral_fill_artboard_tests;

#[cfg(test)]
#[path = "new_layer_neutral_fill_nesting_tests.rs"]
mod new_layer_neutral_fill_nesting_tests;

#[cfg(test)]
#[path = "new_layer_footer_alt_click_tests.rs"]
mod new_layer_footer_alt_click_tests;
