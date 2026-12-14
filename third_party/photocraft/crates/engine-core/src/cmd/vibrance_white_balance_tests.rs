//! #18838: the White balance eyedropper of a Vibrance layer, through `layer.setAdjustment`'s
//! `eyedropper` param with `"point": "whiteBalance"` (what the Properties panel's button sends).
//!
//! The reference application, Vibrance +100 at Temperature 0 / Tint 0: a click on "hazy"
//! (160,170,185) gives Temperature +14 and Tint 0, and the point then composites to grey.

use photocraft_color::{ColorMode, PixelFormat, SampleType};
use photocraft_doc::{Adjustment, Document, Layer, LayerContent, LayerId};
use photocraft_geom::Size;
use serde_json::{Value, json};

use crate::Session;

const HAZY: [f32; 3] = [160.0, 170.0, 185.0];
const MUTED: [f32; 3] = [140.0, 120.0, 100.0];

fn unit(c: [f32; 3]) -> [f32; 4] {
    [c[0] / 255.0, c[1] / 255.0, c[2] / 255.0, 1.0]
}

/// A document of `mode` and `depth`: hazy on the left half, muted on the right, a Vibrance +100 layer
/// above. Returns the document and the Vibrance layer.
fn document(mode: ColorMode, depth: SampleType) -> (Document, LayerId) {
    let mut doc = Document::new("White balance", Size::new(8, 4), mode, depth);
    let mut base = Layer::raster("Base", PixelFormat::RGBA8);
    let surface = base.surface_mut().unwrap();
    surface.fill_rect(photocraft_geom::Rect::new(0, 0, 4, 4), &unit(HAZY));
    surface.fill_rect(photocraft_geom::Rect::new(4, 0, 8, 4), &unit(MUTED));
    let vibrance = Layer::new(
        "Vibrance",
        LayerContent::Adjustment(Adjustment::Vibrance { vibrance: 100.0, saturation: 0.0, temperature: 0.0, tint: 0.0, use_legacy: true }),
    );
    let id = vibrance.id;
    doc.layers = vec![base, vibrance].into();
    (doc, id)
}

fn session_of(doc: Document) -> Session {
    let mut s = crate::session();
    s.add_document(doc, None);
    s
}

/// [`document`] in a session.
fn session_in(mode: ColorMode, depth: SampleType) -> (Session, LayerId) {
    let (doc, id) = document(mode, depth);
    (session_of(doc), id)
}

fn session() -> (Session, LayerId) {
    session_in(ColorMode::Rgb, SampleType::U8)
}

fn adjustment(s: &Session, id: LayerId) -> Adjustment {
    match &s.active().unwrap().doc.layer(id).unwrap().content {
        LayerContent::Adjustment(adj) => adj.clone(),
        other => panic!("{other:?}"),
    }
}

fn pick(s: &mut Session, id: LayerId, eyedropper: Value) -> crate::Result<Value> {
    s.execute("layer.setAdjustment", json!({"layer": id.0, "eyedropper": eyedropper}))
}

fn click(s: &mut Session, id: LayerId, x: f64) {
    pick(s, id, json!({"point": "whiteBalance", "at": [x, 1.0]})).unwrap();
}

fn entries(s: &Session) -> Vec<String> {
    s.active().unwrap().history.entries()
}

/// How far from grey `c` (0..255) comes out of `adj`, in levels.
fn chroma_after(adj: &Adjustment, c: [f32; 3]) -> f32 {
    let o = photocraft_compose::adjust::adjust_color(adj, unit(c)).map(|v| v * 255.0);
    o[0].max(o[1]).max(o[2]) - o[0].min(o[1]).min(o[2])
}

#[test]
fn a_click_on_hazy_warms_like_the_reference_and_turns_it_grey() {
    let (mut s, id) = session();
    let before = adjustment(&s, id);
    click(&mut s, id, 1.0);
    let after = adjustment(&s, id);
    let Adjustment::Vibrance { vibrance, saturation, temperature, tint, .. } = after else { panic!("{after:?}") };
    assert!((temperature - 14.0).abs() <= 2.0, "Temperature {temperature}, measured +14");
    assert!(tint.abs() <= 2.0, "Tint {tint}, measured 0");
    assert_eq!((vibrance, saturation), (100.0, 0.0), "Vibrance and Saturation stay");
    assert!(chroma_after(&after, HAZY) < 2.0, "the clicked colour composites to grey: {after:?}");
    assert!(chroma_after(&after, HAZY) < chroma_after(&before, HAZY), "greyer than before the click");
}

#[test]
fn a_warm_click_cools_and_a_second_click_on_the_first_point_comes_back() {
    let (mut s, id) = session();
    click(&mut s, id, 1.0);
    let hazy = adjustment(&s, id);
    click(&mut s, id, 6.0);
    let muted = adjustment(&s, id);
    let Adjustment::Vibrance { temperature, tint, .. } = muted else { panic!("{muted:?}") };
    // Measured from +14 / 0: Temperature -21, Tint -8.
    assert!(temperature < 0.0 && tint < 0.0, "a warm, slightly green click cools and tints toward green: {muted:?}");
    assert!(chroma_after(&muted, MUTED) < 2.0, "the muted colour composites to grey: {muted:?}");
    // The sample is the image below the layer, so the layer's own values don't change what it sees.
    click(&mut s, id, 1.0);
    assert_eq!(adjustment(&s, id), hazy, "the same pixel again gives the same values");
}

#[test]
fn every_click_is_one_modify_state_and_undo_takes_it_back() {
    let (mut s, id) = session();
    let start = entries(&s).len();
    let before = adjustment(&s, id);
    click(&mut s, id, 1.0);
    let first = adjustment(&s, id);
    click(&mut s, id, 6.0);
    let names = entries(&s);
    assert_eq!(names.len(), start + 2, "two clicks, two states: {names:?}");
    assert_eq!(names.last().map(String::as_str), Some("Modify Vibrance Layer"));
    assert!(s.undo());
    assert_eq!(adjustment(&s, id), first);
    assert!(s.undo());
    assert_eq!(adjustment(&s, id), before);
}

#[test]
fn a_given_colour_works_as_a_sampled_one() {
    let (mut s, id) = session();
    click(&mut s, id, 1.0);
    let sampled = adjustment(&s, id);
    let (mut t, id2) = session();
    pick(&mut t, id2, json!({"point": "whiteBalance", "color": unit(HAZY)[..3]})).unwrap();
    assert_eq!(adjustment(&t, id2), sampled);
}

#[test]
fn white_balance_refusals_leave_the_document_alone() {
    let (mut s, id) = session();
    let start = entries(&s).len();
    let before = adjustment(&s, id);
    for bad in [
        json!({"point": "black", "at": [1.0, 1.0]}),
        json!({"point": "whiteBalance"}),
        json!({"point": "whiteBalance", "at": [99.0, 1.0]}),
        json!({"point": "whiteBalance", "color": [0.5, 0.5]}),
    ] {
        assert!(pick(&mut s, id, bad.clone()).is_err(), "{bad} is refused");
    }
    assert_eq!(adjustment(&s, id), before);
    assert_eq!(entries(&s).len(), start, "no state for a refusal");

    // Levels and Curves have no White balance point.
    let levels = s.execute("layer.newAdjustmentLayer.levels", json!({})).unwrap()["layer"].as_u64().unwrap();
    assert!(pick(&mut s, LayerId(levels), json!({"point": "whiteBalance", "at": [1.0, 1.0]})).is_err());

    // Temperature and Tint do nothing outside 8- and 16-bit RGB, so the button refuses there.
    for (mode, depth) in [(ColorMode::Rgb, SampleType::F32), (ColorMode::Grayscale, SampleType::U8)] {
        let (mut s, id) = session_in(mode, depth);
        let before = adjustment(&s, id);
        assert!(pick(&mut s, id, json!({"point": "whiteBalance", "at": [1.0, 1.0]})).is_err(), "{mode:?} {depth:?}");
        assert_eq!(adjustment(&s, id), before);
    }
    // 16-bit RGB is measured territory: it works.
    let (mut s, id) = session_in(ColorMode::Rgb, SampleType::U16);
    click(&mut s, id, 1.0);
    assert!(matches!(adjustment(&s, id), Adjustment::Vibrance { temperature, .. } if temperature > 0.0));
}

#[test]
fn layers_above_the_vibrance_layer_do_not_change_the_sample() {
    let (mut s, id) = session();
    click(&mut s, id, 1.0);
    let alone = adjustment(&s, id);
    let (mut doc, id2) = document(ColorMode::Rgb, SampleType::U8);
    // An opaque grey layer over everything: the composite at the click is grey, the layer's input is not.
    let mut cover = Layer::raster("Cover", PixelFormat::RGBA8);
    cover.surface_mut().unwrap().fill_rect(photocraft_geom::Rect::new(0, 0, 8, 4), &[0.5, 0.5, 0.5, 1.0]);
    doc.layers.push(cover);
    let mut t = session_of(doc);
    t.execute("layer.select", json!({"layer": id2.0})).unwrap();
    click(&mut t, id2, 1.0);
    assert_eq!(adjustment(&t, id2), alone, "the sample is the Vibrance layer's input");
}

#[test]
fn a_group_around_the_vibrance_layer_does_not_mix_into_the_sample() {
    let (mut s, id) = session();
    click(&mut s, id, 1.0);
    let plain = adjustment(&s, id);
    // Muted below; inside a half-opaque masked group, hazy and the Vibrance layer: the layer receives
    // hazy, while the composite at the click mixes in muted.
    for blend in [photocraft_color::BlendMode::PassThrough, photocraft_color::BlendMode::Normal] {
        let mut doc = Document::new("Grouped", Size::new(8, 4), ColorMode::Rgb, SampleType::U8);
        let mut outside = Layer::raster("Outside", PixelFormat::RGBA8);
        outside.surface_mut().unwrap().fill_rect(photocraft_geom::Rect::new(0, 0, 8, 4), &unit(MUTED));
        let mut inside = Layer::raster("Inside", PixelFormat::RGBA8);
        inside.surface_mut().unwrap().fill_rect(photocraft_geom::Rect::new(0, 0, 8, 4), &unit(HAZY));
        let vibrance = Layer::new(
            "Vibrance",
            LayerContent::Adjustment(Adjustment::Vibrance { vibrance: 100.0, saturation: 0.0, temperature: 0.0, tint: 0.0, use_legacy: true }),
        );
        let id2 = vibrance.id;
        let mut group = Layer::group("Group", vec![inside, vibrance]);
        group.blend = blend;
        group.opacity = 0.5;
        doc.layers = vec![outside, group].into();
        let mut t = session_of(doc);
        t.execute("layer.select", json!({"layer": id2.0})).unwrap();
        click(&mut t, id2, 1.0);
        assert_eq!(adjustment(&t, id2), plain, "{blend:?}: the sample is what enters the Vibrance layer");
    }
}

#[test]
fn a_given_colour_outside_0_to_1_is_refused() {
    let (mut s, id) = session();
    let (start, before) = (entries(&s).len(), adjustment(&s, id));
    for bad in [json!([2.0, -1.0, 0.5]), json!([1.0001, 0.5, 0.5]), json!([0.5, 0.5, -0.0001])] {
        assert!(pick(&mut s, id, json!({"point": "whiteBalance", "color": bad})).is_err(), "{bad} is refused");
    }
    assert_eq!((entries(&s).len(), adjustment(&s, id)), (start, before), "no change, no state");
    // The ends of the range are colours like any other.
    pick(&mut s, id, json!({"point": "whiteBalance", "color": [0.0, 0.5, 1.0]})).unwrap();
    assert_eq!(entries(&s).len(), start + 1);
}

#[test]
fn a_pass_through_group_the_compositor_isolates_stays_isolated_in_the_sample() {
    let (mut s, id) = session();
    click(&mut s, id, 1.0);
    let plain = adjustment(&s, id);
    // Pass Through at 50% fill renders isolated: the Multiply child sits on transparency there, so the
    // Vibrance layer receives hazy, not hazy multiplied into the muted layer outside the group.
    let mut doc = Document::new("Isolated", Size::new(8, 4), ColorMode::Rgb, SampleType::U8);
    let mut outside = Layer::raster("Outside", PixelFormat::RGBA8);
    outside.surface_mut().unwrap().fill_rect(photocraft_geom::Rect::new(0, 0, 8, 4), &unit(MUTED));
    let mut inside = Layer::raster("Inside", PixelFormat::RGBA8);
    inside.surface_mut().unwrap().fill_rect(photocraft_geom::Rect::new(0, 0, 8, 4), &unit(HAZY));
    inside.blend = photocraft_color::BlendMode::Multiply;
    let vibrance = Layer::new(
        "Vibrance",
        LayerContent::Adjustment(Adjustment::Vibrance { vibrance: 100.0, saturation: 0.0, temperature: 0.0, tint: 0.0, use_legacy: true }),
    );
    let id2 = vibrance.id;
    let mut group = Layer::group("Group", vec![inside, vibrance]);
    group.blend = photocraft_color::BlendMode::PassThrough;
    group.fill_opacity = 0.5;
    doc.layers = vec![outside, group].into();
    let mut t = session_of(doc);
    t.execute("layer.select", json!({"layer": id2.0})).unwrap();
    click(&mut t, id2, 1.0);
    assert_eq!(adjustment(&t, id2), plain, "the isolated group's input, not the backdrop outside it");
}

#[test]
fn half_transparent_pixels_in_an_isolated_group_are_sampled_without_the_layers_outside() {
    let (mut s, id) = session();
    click(&mut s, id, 1.0);
    let plain = adjustment(&s, id);
    // A Normal group starts from transparency: half-transparent hazy inside is what the Vibrance layer
    // receives, while the composite mixes it with the opaque muted layer outside.
    let mut doc = Document::new("Half", Size::new(8, 4), ColorMode::Rgb, SampleType::U8);
    let mut outside = Layer::raster("Outside", PixelFormat::RGBA8);
    outside.surface_mut().unwrap().fill_rect(photocraft_geom::Rect::new(0, 0, 8, 4), &unit(MUTED));
    let mut inside = Layer::raster("Inside", PixelFormat::RGBA8);
    let [r, g, b, _] = unit(HAZY);
    inside.surface_mut().unwrap().fill_rect(photocraft_geom::Rect::new(0, 0, 8, 4), &[r, g, b, 0.5]);
    let vibrance = Layer::new(
        "Vibrance",
        LayerContent::Adjustment(Adjustment::Vibrance { vibrance: 100.0, saturation: 0.0, temperature: 0.0, tint: 0.0, use_legacy: true }),
    );
    let id2 = vibrance.id;
    let mut group = Layer::group("Group", vec![inside, vibrance]);
    group.blend = photocraft_color::BlendMode::Normal;
    doc.layers = vec![outside, group].into();
    let mut t = session_of(doc);
    t.execute("layer.select", json!({"layer": id2.0})).unwrap();
    click(&mut t, id2, 1.0);
    assert_eq!(adjustment(&t, id2), plain, "the group's own half-transparent hazy, not mixed with muted");
}

#[test]
fn an_isolated_group_clipped_to_a_base_below_is_still_sampled() {
    let (mut s, id) = session();
    click(&mut s, id, 1.0);
    let plain = adjustment(&s, id);
    // A Normal group holding hazy and the Vibrance layer, clipped to an opaque muted base.
    let mut doc = Document::new("Clipped", Size::new(8, 4), ColorMode::Rgb, SampleType::U8);
    let mut base = Layer::raster("Base", PixelFormat::RGBA8);
    base.surface_mut().unwrap().fill_rect(photocraft_geom::Rect::new(0, 0, 8, 4), &unit(MUTED));
    let mut inside = Layer::raster("Inside", PixelFormat::RGBA8);
    inside.surface_mut().unwrap().fill_rect(photocraft_geom::Rect::new(0, 0, 8, 4), &unit(HAZY));
    let vibrance = Layer::new(
        "Vibrance",
        LayerContent::Adjustment(Adjustment::Vibrance { vibrance: 100.0, saturation: 0.0, temperature: 0.0, tint: 0.0, use_legacy: true }),
    );
    let id2 = vibrance.id;
    let mut group = Layer::group("Group", vec![inside, vibrance]);
    group.blend = photocraft_color::BlendMode::Normal;
    group.clipped = true;
    doc.layers = vec![base, group].into();
    let mut t = session_of(doc);
    t.execute("layer.select", json!({"layer": id2.0})).unwrap();
    pick(&mut t, id2, json!({"point": "whiteBalance", "at": [1.0, 1.0]})).expect("the clipped group's input is sampled");
    assert_eq!(adjustment(&t, id2), plain);
}

#[test]
fn a_16_bit_layer_with_use_legacy_off_is_balanced_for_the_legacy_method_it_renders() {
    // The current method runs at 8 bits only, so a 16-bit layer renders the legacy one whatever its
    // Use Legacy says, and the White balance answer has to be the one for that.
    let balanced = |use_legacy: bool| {
        let (mut doc, id) = document(ColorMode::Rgb, SampleType::U16);
        let Some(LayerContent::Adjustment(Adjustment::Vibrance { use_legacy: stored, .. })) = doc.layer_mut(id).map(|l| &mut l.content) else { panic!() };
        *stored = use_legacy;
        let mut s = session_of(doc);
        click(&mut s, id, 1.0);
        adjustment(&s, id)
    };
    let current = balanced(false);
    let Adjustment::Vibrance { temperature, tint, use_legacy, .. } = current else { panic!("{current:?}") };
    assert!(!use_legacy, "the click keeps Use Legacy off");
    let legacy = balanced(true);
    assert!(matches!(legacy, Adjustment::Vibrance { temperature: t, tint: n, .. } if (t, n) == (temperature, tint)), "{current:?} vs {legacy:?}");
    let rect = photocraft_geom::Rect::new(0, 0, 1, 1);
    let mut buf = photocraft_compose::Buffer::filled(rect, unit(HAZY));
    photocraft_compose::adjust::apply_in(&current, &mut buf, photocraft_compose::adjust::Transfer::Srgb, Some(SampleType::U16), ColorMode::Rgb);
    let o = buf.px[0].map(|v| v * 255.0);
    assert!(o[0].max(o[1]).max(o[2]) - o[0].min(o[1]).min(o[2]) < 2.0, "the clicked colour renders grey at 16 bits: {current:?}");
}
