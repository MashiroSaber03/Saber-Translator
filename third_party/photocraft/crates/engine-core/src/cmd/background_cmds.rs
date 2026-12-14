//! Layer › New › Background from Layer, and the rule that keeps the Background at the bottom.
//!
//! Photoshop's Background is the locked, opaque layer at the bottom of the stack. Background from
//! Layer turns the selected layer into it: transparent pixels take the background colour and the
//! layer drops to the bottom. While a document has a Background nothing reorders it and no layer
//! can go below it (Layer › Arrange, Reverse, dragging in the Layers panel); Layer from Background
//! (`layer.new.layerFromBackground`) turns it back into a normal layer that moves freely.

use photocraft_doc::{BlendMode, Color, ColorMode, Document, Effect, Fill, Knockout, Layer, LayerContent, LayerId};
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::{EngineError, Result, Session};

pub(crate) const CMD: &str = "layer.new.backgroundFromLayer";

/// Why Background from Layer is greyed with two or more layers selected (#17306).
const SEVERAL_SELECTED: &str = "several layers selected; select one layer to make it the Background";

/// The document's Background layer, if it has one (always the bottom layer).
pub(crate) fn background_id(doc: &Document) -> Option<LayerId> {
    doc.background().map(|l| l.id)
}

/// Refuses an edit that moved the Background `bg` (taken before the edit) off the bottom of the
/// stack, or put another layer below it. Called at the end of a `Session::edit` closure, so an
/// `Err` leaves the document and history untouched.
pub(crate) fn keep_background_at_bottom(bg: Option<LayerId>, doc: &Document) -> Result<()> {
    match bg {
        Some(id) if doc.layers.first().map(|l| l.id) != Some(id) => Err(EngineError::Other(
            "the Background layer stays at the bottom of the stack (Layer › New › Layer from Background makes it a normal layer)".into(),
        )),
        _ => Ok(()),
    }
}

/// Can `l` become the Background? Groups and adjustment layers have no pixels of their own.
fn convertible(l: &Layer) -> std::result::Result<(), String> {
    match l.content {
        LayerContent::Group(_) | LayerContent::Adjustment(_) => {
            Err(format!("{} {} layer can't become the Background", l.content.article(), l.content.kind_name()))
        }
        _ => Ok(()),
    }
}

/// The menu's precondition: greyed, as in the reference, with two or more layers selected
/// (#17306); otherwise [`can_convert_active`].
fn can_convert(s: &Session) -> std::result::Result<(), String> {
    let d = s.active().ok_or("no document open")?;
    if d.selected_layers().len() > 1 {
        return Err(SEVERAL_SELECTED.into());
    }
    can_convert_active(s)
}

/// Can the active layer become the Background? A call that names its `"layer"` (scripts,
/// actions) is checked with this alone: it converts that layer whatever else is selected.
pub(crate) fn can_convert_active(s: &Session) -> std::result::Result<(), String> {
    let d = s.active().ok_or("no document open")?;
    if d.doc.mode == ColorMode::Indexed {
        return Err("Background from Layer is unavailable in Indexed Color mode".into());
    }
    if background_id(&d.doc).is_some() {
        return Err("the document already has a Background layer".into());
    }
    let l = d.active_layer.and_then(|id| d.doc.layer(id)).ok_or("no active layer")?;
    convertible(l)
}

/// Whether to put the background colour beneath the layer before its blend mode runs.
fn blends_with_background(layer: &Layer, mode: ColorMode) -> bool {
    let advanced = layer.advanced;
    if layer.blend == BlendMode::Normal
        || !advanced.blend_clipped
        || !advanced.transparency_shapes
        || advanced.layer_mask_hides_effects
        || advanced.vector_mask_hides_effects
        || advanced.knockout != Knockout::None
    {
        return false;
    }
    if !matches!(mode, ColorMode::Rgb | ColorMode::Grayscale | ColorMode::Cmyk | ColorMode::Lab) {
        return false;
    }
    let mut effects = layer.effects.items.iter().filter(|effect| layer.effects.enabled && effect.enabled());
    if mode != ColorMode::Rgb {
        return effects.next().is_none();
    }
    layer.fill_opacity >= 1.0
        || !effects.any(|effect| {
            matches!(effect, Effect::InnerShadow(_) | Effect::InnerGlow(_) | Effect::Satin(_) | Effect::GradientOverlay { .. } | Effect::PatternOverlay { .. })
        })
}

fn background_from_layer(s: &mut Session, p: &Value) -> Result<Value> {
    let id = match p.get("layer") {
        None | Some(Value::Null) => {
            // Without a named layer the selection is the target, and it must be one layer.
            if s.active().is_some_and(|d| d.selected_layers().len() > 1) {
                return Err(EngineError::Disabled(CMD.into(), SEVERAL_SELECTED.into()));
            }
            crate::commands::layer_param(s, p)?
        }
        Some(v) => LayerId(v.as_u64().ok_or_else(|| EngineError::BadParams { cmd: CMD.into(), msg: "`layer` must be a layer id".into() })?),
    };
    // Adding a layer mask targets it and swaps the toolbox to the mask's swatches.
    // The measured RGB/8 conversion paints the layer with the pixel background colour.
    let masked_pixels = s.tools.mask_targeted
        && !s.tools.quick_mask_on
        && s.active().is_some_and(|st| {
            st.doc.mode == ColorMode::Rgb
                && st.doc.depth == photocraft_doc::SampleType::U8
                && st.active_layer == Some(id)
                && st
                    .doc
                    .layer(id)
                    .is_some_and(|layer| matches!(layer.content, LayerContent::Raster(_)) && layer.mask.as_ref().is_some_and(|mask| mask.enabled))
        });
    let swatch = if masked_pixels { s.tools.other_colors[1] } else { s.tools.background };
    // The background colour in the document's mode, as Edit › Fill uses it: a Grayscale
    // document converts it to its grey rather than taking the composite's luma (#17308).
    let [red, green, blue, _] = crate::color_cmds::swatch_in_doc(s, swatch);
    let background = [red, green, blue];
    // The reference names the state "Convert to Background" however the command runs (#17305).
    s.edit("Convert to Background", |doc, active| {
        if background_id(doc).is_some() {
            return Err(EngineError::Other("the document already has a Background layer".into()));
        }
        let l = doc.layer(id).ok_or(EngineError::NoLayer(id))?;
        convertible(l).map_err(EngineError::Other)?;
        // Keep the one measured clipped sibling with its top-level base. Leave nested
        // targets and stacks with several clipped layers on the existing path.
        let mut above = doc.layers.iter().skip_while(|layer| layer.id != id).skip(1);
        let clipped = match (above.next(), above.next()) {
            (Some(layer), next) if !l.clipped && layer.clipped && !next.is_some_and(|layer| layer.clipped) => Some(layer.id),
            _ => None,
        };
        // Render the layer with its mask, opacity and effects. A non-Normal blend needs the
        // swatch under it during compositing, not just as a matte for the finished pixels.
        let mut only = l.clone();
        only.visible = true;
        only.clipped = false;
        let visible = l.visible;
        let fmt = doc.pixel_format();
        let blend_background = blends_with_background(&only, doc.mode);
        let rest = std::mem::replace(&mut doc.layers, vec![only].into());
        // In CMYK, keep the existing matte if the layer cannot blend directly on its inks.
        // A fill on the display compositor would separate the swatch and convert it back first.
        let matte = if blend_background && (doc.mode != ColorMode::Cmyk || photocraft_compose::cmyk::supports(doc)) {
            // As in the existing CMYK matte, white is paper with no ink.
            let color = if doc.mode == ColorMode::Cmyk && background == [1.0; 3] {
                Color { mode: ColorMode::Cmyk, c: [0.0; 4], alpha: 1.0 }
            } else {
                Color::rgb(red, green, blue)
            };
            let backdrop = Layer::new("", LayerContent::Fill(Fill::Solid(color)));
            doc.layers.insert(0, backdrop);
            None
        } else {
            Some(background)
        };
        let pixels = photocraft_compose::flatten_to_surface(doc, fmt, matte);
        doc.layers = rest;
        let mut out = Layer::raster("Background", fmt);
        out.id = id;
        out.visible = visible;
        out.locks.transparency = true;
        out.locks.position = true;
        *crate::pixels_mut(&mut out)? = pixels;
        doc.remove(id).ok_or(EngineError::NoLayer(id))?;
        doc.layers.insert(0, out);
        if let Some(clipped) = clipped {
            let layer = doc.remove(clipped).ok_or(EngineError::NoLayer(clipped))?;
            doc.layers.insert(1, layer);
        }
        *active = Some(id);
        Ok(())
    })?;
    // The Background is the one targeted layer now.
    s.select_layer(id)?;
    Ok(json!({"layer": id.0}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![CommandSpec {
        id: CMD,
        label: "Background from Layer",
        menu: &["Layer", "New"],
        shortcut: None,
        params: r##"{"layer":id?} (the active layer by default; transparent pixels take the background colour and the layer drops to the bottom as the locked Background)"##,
        enabled: can_convert,
        journal: true,
        run: background_from_layer,
    }]
}

#[cfg(test)]
#[path = "../background_from_layer_indexed_tests.rs"]
mod background_from_layer_indexed_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn doc(s: &Session) -> &Document {
        &s.active().unwrap().doc
    }

    fn order(s: &Session) -> Vec<LayerId> {
        doc(s).layers.iter().map(|l| l.id).collect()
    }

    /// A Background (the white one `file.new` makes) with A and B above it.
    fn with_background() -> (Session, [LayerId; 3]) {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 16, "height": 12})).unwrap();
        let bg = doc(&s).layers[0].id;
        let a = LayerId(s.execute("layer.new.layer", json!({"name": "A"})).unwrap()["layer"].as_u64().unwrap());
        let b = LayerId(s.execute("layer.new.layer", json!({"name": "B"})).unwrap()["layer"].as_u64().unwrap());
        (s, [bg, a, b])
    }

    #[test]
    fn opacity_fill_or_a_blend_mode_turn_the_background_into_a_layer() {
        // Like Photoshop: the Background takes none of them, so it becomes "Layer 0" first.
        for (key, value) in [("opacity", json!(0.5)), ("fill", json!(0.5)), ("blend", json!("Multiply"))] {
            let (mut s, [bg, ..]) = with_background();
            s.execute("layer.setProps", json!({"layer": bg.0, key: value})).unwrap();
            let l = doc(&s).layer(bg).unwrap();
            assert!(!doc(&s).is_background(bg) && l.name == "Layer 0", "{key}");
            assert!(l.opacity < 1.0 || l.fill_opacity < 1.0 || l.blend == photocraft_color::BlendMode::Multiply, "{key}: applied");
        }
        // Values that leave its look alone keep it the Background.
        let (mut s, [bg, ..]) = with_background();
        s.execute("layer.setProps", json!({"layer": bg.0, "opacity": 1.0, "fill": 1.0, "blend": "Normal", "visible": false})).unwrap();
        assert!(doc(&s).is_background(bg));
    }

    #[test]
    fn select_and_mask_output_to_a_layer_mask_turns_the_background_into_a_layer() {
        let (mut s, [bg, ..]) = with_background();
        s.execute("layer.select", json!({"layer": bg.0})).unwrap();
        s.execute("select.rect", json!({"x": 2, "y": 2, "width": 6, "height": 6})).unwrap();
        s.execute("select.refineEdge", json!({"output": "layerMask"})).unwrap();
        let l = doc(&s).layer(bg).unwrap();
        assert!(l.mask.is_some() && !doc(&s).is_background(bg) && l.name == "Layer 0");
    }

    #[test]
    fn the_background_stays_at_the_bottom() {
        let (mut s, [bg, a, b]) = with_background();
        // Arrange: the Background doesn't move, and nothing goes below it. (The menu greys these
        // for the Background in the shell's enable rules; here an agent asks anyway.)
        for cmd in ["layer.arrange.bringForward", "layer.arrange.bringToFront", "layer.arrange.sendBackward", "layer.arrange.sendToBack"] {
            assert!(s.execute(cmd, json!({"layer": bg.0})).is_err(), "{cmd}");
            assert_eq!(order(&s), [bg, a, b], "{cmd}");
        }
        assert!(s.execute("layer.arrange.sendBackward", json!({"layer": a.0})).is_err());
        s.execute("layer.arrange.sendToBack", json!({"layer": b.0})).unwrap();
        assert_eq!(order(&s), [bg, b, a], "Send to Back stops above the Background");
        // Dragging in the Layers panel (layer.moveTo).
        assert!(s.execute("layer.moveTo", json!({"layer": bg.0, "target": a.0, "position": "above"})).is_err());
        assert!(s.execute("layer.moveTo", json!({"layer": a.0, "target": bg.0, "position": "below"})).is_err());
        assert!(s.execute("layer.moveTo", json!({"layer": a.0, "target": bg.0, "position": "below", "copy": true})).is_err());
        assert!(s.execute("layer.moveTo", json!({"layers": [bg.0, a.0], "target": b.0, "position": "above"})).is_err());
        assert_eq!(order(&s), [bg, b, a]);
        s.execute("layer.moveTo", json!({"layer": a.0, "target": bg.0, "position": "above"})).unwrap();
        assert_eq!(order(&s), [bg, a, b], "above the Background is fine");
        // ⌥-dragging the Background copies it above; the copy is a normal layer.
        s.execute("layer.moveTo", json!({"layer": bg.0, "target": b.0, "position": "above", "copy": true})).unwrap();
        assert_eq!(doc(&s).layers.len(), 4);
        assert_eq!(doc(&s).layers[0].id, bg);
        assert!(s.undo());
        // Reverse with the Background among the selected layers.
        s.execute("layer.select", json!({"layer": bg.0})).unwrap();
        s.execute("layer.select", json!({"layer": b.0, "mode": "add"})).unwrap();
        assert!(s.execute("layer.arrange.reverse", json!({})).is_err());
        assert_eq!(order(&s), [bg, a, b]);
        // As a normal layer it moves freely again.
        s.execute("layer.new.layerFromBackground", json!({})).unwrap();
        s.execute("layer.arrange.bringToFront", json!({"layer": bg.0})).unwrap();
        assert_eq!(order(&s), [a, b, bg]);
    }
}
