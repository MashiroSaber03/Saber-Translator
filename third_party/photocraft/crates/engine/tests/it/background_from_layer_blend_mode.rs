use photocraft_doc::{BlendMode, Document, LayerId, Surface};
use photocraft_engine::Session;
use serde_json::json;

const CONVERT: &str = "layer.new.backgroundFromLayer";
const MATTE: [f32; 3] = [0.0, 200.0 / 255.0, 0.0];

fn doc(s: &Session) -> &Document {
    &s.active().unwrap().doc
}

fn active(s: &Session) -> LayerId {
    s.active().unwrap().active_layer.unwrap()
}

fn session(mode: &str, depth: u32, blend: &str) -> (Session, LayerId) {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 100, "height": 60, "background": "transparent", "mode": mode, "depth": depth})).unwrap();
    s.tools.background = [MATTE[0], MATTE[1], MATTE[2], 1.0];
    s.execute("layer.new.layer", json!({"name": "Red rectangle"})).unwrap();
    let target = active(&s);
    s.execute("select.rect", json!({"x": 30, "y": 20, "width": 40, "height": 20})).unwrap();
    s.execute("edit.fill", json!({"contents": "color", "color": "#ff0000"})).unwrap();
    s.execute("select.deselect", json!({})).unwrap();
    s.execute("layer.setProps", json!({"blend": blend, "fill": 0.4})).unwrap();
    (s, target)
}

fn add_stroke(s: &mut Session) {
    s.execute("layer.layerStyle.stroke", json!({"size": 4, "position": "outside", "color": "#000000", "blend": "Normal", "opacity": 100})).unwrap();
}

fn old_matte(s: &Session, target: LayerId) -> Surface {
    let mut isolated = doc(s).clone();
    let mut layer = isolated.layer(target).unwrap().clone();
    layer.visible = true;
    layer.clipped = false;
    isolated.layers = vec![layer].into();
    let [r, g, b, _] = photocraft_engine::color_cmds::swatch_in_doc(s, s.tools.background);
    photocraft_compose::flatten_to_surface(&isolated, isolated.pixel_format(), Some([r, g, b]))
}

#[test]
fn background_from_layer_bakes_multiply_and_screen_over_the_swatch() {
    for (mode, inside) in [("Multiply", [0, 120, 0, 255]), ("Screen", [102, 200, 0, 255])] {
        let (mut s, target) = session("rgb", 8, mode);
        add_stroke(&mut s);
        let lower = doc(&s).layers[0].id;
        s.execute("layer.select", json!({"layer": lower.0})).unwrap();
        s.execute("edit.fill", json!({"contents": "color", "color": "#0000ff"})).unwrap();
        s.execute("layer.select", json!({"layer": target.0})).unwrap();
        s.execute("layer.new.layer", json!({"name": "Upper sibling"})).unwrap();
        let upper = active(&s);
        s.execute("layer.select", json!({"layer": target.0})).unwrap();
        let original = doc(&s).layers.clone();
        let history = s.active().unwrap().history.past_len();

        assert_eq!(s.execute(CONVERT, json!({})).unwrap()["layer"], target.0);

        let background = doc(&s).background().unwrap();
        assert_eq!(background.id, target);
        assert_eq!(active(&s), target);
        assert_eq!(background.blend, BlendMode::Normal);
        assert_eq!((background.opacity, background.fill_opacity), (1.0, 1.0));
        assert!(background.locks.transparency && background.locks.position);
        assert!(background.effects.items.is_empty());
        assert_eq!(doc(&s).layers[1].id, lower);
        assert_eq!(doc(&s).layers[2].id, upper);

        let surface = background.surface().unwrap();
        let rgba8 = |x, y| surface.rgba(x, y).map(|v| (v * 255.0).round() as u8);
        assert_eq!(rgba8(50, 30), inside, "{mode} inside the rectangle");
        if mode == "Multiply" {
            assert_eq!(rgba8(28, 30), [0, 0, 0, 255], "the measured outer stroke stays black");
        }
        assert_eq!(rgba8(20, 30), [0, 200, 0, 255], "the swatch, rather than the actual lower layer, supplies the backdrop");

        assert_eq!(s.active().unwrap().history.past_len(), history + 1);
        assert!(s.undo());
        assert_eq!(doc(&s).layers, original);
        assert_eq!(active(&s), target);
    }
}

#[test]
fn background_from_normal_keeps_existing_effects_at_eight_and_sixteen_bits() {
    for depth in [8, 16] {
        let (mut s, target) = session("rgb", depth, "Normal");
        add_stroke(&mut s);
        s.execute("layer.layerStyle.colorOverlay", json!({"color": "#5070b0", "blend": "Multiply", "opacity": 50})).unwrap();
        let expected = old_matte(&s, target);
        s.execute(CONVERT, json!({})).unwrap();
        assert_eq!(doc(&s).background().unwrap().surface(), Some(&expected), "RGB/{depth} Normal paint and effects");
    }
}

#[test]
fn background_from_layer_keeps_the_matte_for_unmeasured_effects_and_switches() {
    for (mode, command, params) in [
        ("rgb", "layer.layerStyle.innerShadow", json!({"color": "#202020", "distance": 4})),
        ("rgb", "layer.layerStyle.blendingOptions", json!({"transparencyShapesLayer": false})),
        ("cmyk", "layer.layerStyle.stroke", json!({"size": 4, "position": "outside", "color": "#000000"})),
    ] {
        let (mut s, target) = session(mode, 8, "Multiply");
        s.execute(command, params).unwrap();
        let expected = old_matte(&s, target);
        s.execute(CONVERT, json!({})).unwrap();
        assert_eq!(doc(&s).background().unwrap().surface(), Some(&expected), "{mode}: {command}");
    }
}

#[test]
fn background_from_layer_blends_supported_cmyk_on_inks() {
    for (rgb, color) in [(MATTE, "#00c800"), ([1.0; 3], "#ffffff")] {
        let (mut s, _) = session("cmyk", 8, "Multiply");
        s.tools.background = [rgb[0], rgb[1], rgb[2], 1.0];
        let (mut with_fill, _) = session("cmyk", 8, "Multiply");
        let lower = doc(&with_fill).layers[0].id;
        with_fill.execute("layer.select", json!({"layer": lower.0})).unwrap();
        let space = photocraft_compose::cmyk_space(doc(&with_fill));
        let inks =
            if rgb == [1.0; 3] { [0.0; 4] } else { photocraft_color::convert::with_cmyk_space(space.as_ref(), || photocraft_color::convert::rgb_to_cmyk(rgb)) };
        with_fill.execute("layer.newFillLayer.solidColor", json!({"color": color, "cmyk": inks})).unwrap();
        let control = doc(&with_fill);
        assert!(photocraft_compose::cmyk::supports(control), "the comparison renders a real fill in the native ink path");
        let expected = photocraft_compose::flatten_to_surface(control, control.pixel_format(), None);
        s.execute(CONVERT, json!({})).unwrap();
        assert_eq!(doc(&s).background().unwrap().surface(), Some(&expected), "{color}");
    }
}

#[test]
fn background_from_layer_keeps_the_matte_for_nonseparable_cmyk() {
    let (mut s, target) = session("cmyk", 8, "Hue");
    assert!(!photocraft_compose::cmyk::supports(doc(&s)), "the Hue blend needs the display compositor");
    let expected = old_matte(&s, target);
    s.execute(CONVERT, json!({})).unwrap();
    assert_eq!(doc(&s).background().unwrap().surface(), Some(&expected));
}
