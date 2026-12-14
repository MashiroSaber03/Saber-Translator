//! Tests of the Adjustment Brush's new-kind entries (#18051): `colorVibrance` is the one entry
//! whose adjustment kind exists today (the Vibrance layer), so it is the only one of the four
//! dropdown entries that stops being greyed. Reference values and the greying by colour mode and
//! bit depth as measured in the reference application: a 100 px soft dab centred at (600, 450) on
//! a 1200 x 900 document.

use photocraft_doc::{Adjustment, ColorMode, LayerContent, SampleType};
use serde_json::{Value, json};

use super::adjustment_brush_cmds::{INDEXED_ALERT, enabled_in, entry_of, offered_kind, starting_adjustment};
use crate::Session;

const CMD: &str = "paint.adjustmentBrush";
const GREY_MSG: &str = "is not available in this document's color mode or bit depth";
const MISSING_MSG: &str = "is not available yet";

fn doc() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 1200, "height": 900, "background": "white"})).unwrap();
    s
}

fn dab(kind: &str) -> Value {
    json!({"kind": kind, "points": [[600, 450, 1.0]], "size": 100, "hardness": 0.0, "opacity": 1.0, "flow": 1.0})
}

fn active(s: &Session) -> &photocraft_doc::Layer {
    let st = s.active().unwrap();
    st.doc.layer(st.active_layer.unwrap()).unwrap()
}

fn layer_count(s: &Session) -> usize {
    s.active().unwrap().doc.walk().len()
}

fn past(s: &Session) -> usize {
    s.active().unwrap().history.past_len()
}

fn mask_at(s: &Session, x: i32, y: i32) -> f32 {
    active(s).mask.as_ref().expect("a layer mask").surface.sample_channel(x, y, 0) * 255.0
}

/// A document in the mode and depth the reference application greys `colorVibrance` in.
fn greyed_doc(cmd: &str) -> Session {
    mode_doc(cmd, json!({}))
}

/// A document converted with `cmd` and its params.
fn mode_doc(cmd: &str, p: Value) -> Session {
    let mut s = doc();
    if cmd == "image.mode.bitmap" || cmd == "image.mode.duotone" {
        s.execute("image.mode.grayscale", json!({})).unwrap();
    }
    s.execute(cmd, p).unwrap();
    s
}

fn mode_and_depth(s: &Session) -> (ColorMode, SampleType) {
    let st = s.active().unwrap();
    (st.doc.mode, st.doc.depth)
}

/// The dropdown offers `colorVibrance` in 8 and 16 bit RGB: its kind (today's Vibrance layer) exists.
#[test]
fn color_vibrance_is_offered_in_8_and_16_bit_rgb() {
    assert!(enabled_in("colorVibrance", ColorMode::Rgb, SampleType::U8));
    assert!(enabled_in("colorVibrance", ColorMode::Rgb, SampleType::U16));
    assert!(!enabled_in("light", ColorMode::Rgb, SampleType::U8));
    assert!(!enabled_in("clarityDehaze", ColorMode::Rgb, SampleType::U8));
    assert!(!enabled_in("grain", ColorMode::Rgb, SampleType::U8));
}

/// A stroke with the Color and vibrance entry makes a NEW adjustment layer at Vibrance +100; the
/// measured Saturation 0 comes from the kind's own default, and Temperature, Tint and Use Legacy
/// are left out because the Vibrance kind does not carry them.
#[test]
fn a_color_vibrance_stroke_makes_a_new_vibrance_layer_at_plus_100() {
    let mut s = doc();
    let bg = s.active().unwrap().active_layer.unwrap();
    let before = (layer_count(&s), past(&s));
    let before_kind = active(&s).content.kind_name().to_string();
    let r = s.execute(CMD, dab("colorVibrance")).unwrap();
    assert_eq!(r["created"], json!(true), "a new layer, not a stroke into the active one");
    assert_eq!(layer_count(&s), before.0 + 1);
    assert_eq!(past(&s), before.1 + 1);
    let l = active(&s);
    assert_eq!(l.name, "Color and vibrance 1");
    assert_ne!(l.id, bg);
    let LayerContent::Adjustment(adj) = &l.content else { panic!("an adjustment layer, got {:?}", l.content) };
    assert_eq!(*adj, Adjustment::Vibrance { vibrance: 100.0, saturation: 0.0, temperature: 0.0, tint: 0.0, use_legacy: false });
    assert_eq!(adj.label(), "Vibrance");
    // The previously active layer is untouched: the brush did not paint into it.
    let st = s.active().unwrap();
    let bg_layer = st.doc.layer(bg).unwrap();
    assert_eq!(bg_layer.content.kind_name(), before_kind);
    assert!(bg_layer.mask.is_none(), "no mask on the layer that was active");
}

/// The same starting values come from `starting_adjustment`, which the layer is built from.
#[test]
fn starting_adjustment_of_color_vibrance_is_vibrance_plus_100() {
    assert_eq!(
        starting_adjustment("colorVibrance", ColorMode::Rgb).unwrap(),
        Adjustment::Vibrance { vibrance: 100.0, saturation: 0.0, temperature: 0.0, tint: 0.0, use_legacy: false }
    );
}

/// Greyed in 32 bit RGB: the dropdown and the command agree, and nothing changes.
#[test]
fn color_vibrance_greys_in_32_bit_rgb() {
    let mut s = doc();
    s.execute("image.mode.bits32", json!({})).unwrap();
    assert_eq!(mode_and_depth(&s), (ColorMode::Rgb, SampleType::F32));
    assert!(!enabled_in("colorVibrance", ColorMode::Rgb, SampleType::F32));
    let (n, p) = (layer_count(&s), past(&s));
    let e = s.execute(CMD, dab("colorVibrance")).unwrap_err();
    assert!(e.to_string().contains(GREY_MSG), "{e}");
    assert_eq!((layer_count(&s), past(&s)), (n, p), "a refused stroke changes nothing");
    // Light, Clarity and grain keep today's behaviour; Levels still works at 32 bit.
    assert!(s.execute(CMD, dab("levels")).is_ok(), "levels still works at 32 bit");
}

/// Greyed in Grayscale: dropdown and command.
#[test]
fn color_vibrance_greys_in_grayscale() {
    let s = greyed_doc("image.mode.grayscale");
    assert_eq!(mode_and_depth(&s), (ColorMode::Grayscale, SampleType::U8));
    assert!(!enabled_in("colorVibrance", ColorMode::Grayscale, SampleType::U8));
    let mut s = s;
    let (n, p) = (layer_count(&s), past(&s));
    let e = s.execute(CMD, dab("colorVibrance")).unwrap_err();
    assert!(e.to_string().contains(GREY_MSG), "{e}");
    assert_eq!((layer_count(&s), past(&s)), (n, p));
    assert!(s.execute(CMD, dab("levels")).is_ok(), "levels still works in Grayscale");
}

/// Greyed in CMYK: dropdown and command.
#[test]
fn color_vibrance_greys_in_cmyk() {
    let s = greyed_doc("image.mode.cmyk");
    assert_eq!(mode_and_depth(&s), (ColorMode::Cmyk, SampleType::U8));
    assert!(!enabled_in("colorVibrance", ColorMode::Cmyk, SampleType::U8));
    let mut s = s;
    let (n, p) = (layer_count(&s), past(&s));
    let e = s.execute(CMD, dab("colorVibrance")).unwrap_err();
    assert!(e.to_string().contains(GREY_MSG), "{e}");
    assert_eq!((layer_count(&s), past(&s)), (n, p));
    assert!(s.execute(CMD, dab("curves")).is_ok(), "curves still works in CMYK");
}

/// Greyed in Lab: dropdown and command.
#[test]
fn color_vibrance_greys_in_lab() {
    let s = greyed_doc("image.mode.lab");
    assert_eq!(mode_and_depth(&s), (ColorMode::Lab, SampleType::U8));
    assert!(!enabled_in("colorVibrance", ColorMode::Lab, SampleType::U8));
    let mut s = s;
    let (n, p) = (layer_count(&s), past(&s));
    let e = s.execute(CMD, dab("colorVibrance")).unwrap_err();
    assert!(e.to_string().contains(GREY_MSG), "{e}");
    assert_eq!((layer_count(&s), past(&s)), (n, p));
}

/// Done-when 3: the three kinds PhotoCraft does not have yet stay greyed in every mode, and the
/// command still refuses them as "not available yet" - including the modes that grey colorVibrance.
#[test]
fn the_three_kinds_that_do_not_exist_stay_greyed_and_refused() {
    let modes = [
        (ColorMode::Rgb, SampleType::U8),
        (ColorMode::Rgb, SampleType::U16),
        (ColorMode::Rgb, SampleType::F32),
        (ColorMode::Grayscale, SampleType::U8),
        (ColorMode::Cmyk, SampleType::U8),
        (ColorMode::Lab, SampleType::U8),
    ];
    for kind in ["light", "clarityDehaze", "grain"] {
        for (mode, depth) in modes {
            assert!(!enabled_in(kind, mode, depth), "{kind} greyed in {mode:?} {depth:?}");
        }
    }
    // Light keeps today's behaviour: greyed everywhere, refused as not available, never as greyed.
    for kind in ["light", "clarityDehaze", "grain"] {
        let mut s = doc();
        s.execute("image.mode.bits32", json!({})).unwrap();
        let (n, p) = (layer_count(&s), past(&s));
        let e = s.execute(CMD, dab(kind)).unwrap_err();
        assert!(e.to_string().contains(MISSING_MSG), "{kind}: {e}");
        assert_eq!((layer_count(&s), past(&s)), (n, p), "{kind}: nothing changes");
    }
}

/// Bitmap, Duotone and Multichannel were not measured: they grey nothing extra. Measured here as
/// today's outcome, which the run shows: the stroke is accepted in all three and creates a new
/// layer (`created: true`, one more layer). Production behaviour for these modes is unchanged.
#[test]
fn unmeasured_modes_grey_nothing_extra() {
    for (cmd, params, want) in [
        ("image.mode.bitmap", json!({"method": "threshold"}), ColorMode::Bitmap),
        ("image.mode.duotone", json!({"type": "monotone"}), ColorMode::Duotone),
        ("image.mode.multichannel", json!({}), ColorMode::Multichannel),
    ] {
        let mut s = mode_doc(cmd, params);
        assert_eq!(mode_and_depth(&s).0, want, "{cmd}");
        assert!(enabled_in("colorVibrance", mode_and_depth(&s).0, mode_and_depth(&s).1), "{want:?}: colorVibrance not greyed");
        let n = layer_count(&s);
        let r = s.execute(CMD, dab("colorVibrance")).unwrap_or_else(|e| panic!("{want:?}: the stroke is not refused by the new rule: {e}"));
        assert_eq!(r["created"], json!(true), "{want:?}: the layer is new");
        assert_eq!(layer_count(&s), n + 1, "{want:?}: one more layer");
        let LayerContent::Adjustment(adj) = &active(&s).content else { panic!("{want:?}: an adjustment layer") };
        assert_eq!(*adj, Adjustment::Vibrance { vibrance: 100.0, saturation: 0.0, temperature: 0.0, tint: 0.0, use_legacy: false }, "{want:?}");
    }
}

/// Neighbor case: the options bar follows `offered_kind`, so a greyed colorVibrance falls back to
/// the first offered entry and stays itself where it is offered.
#[test]
fn offered_kind_falls_back_when_color_vibrance_is_greyed() {
    assert_eq!(offered_kind("colorVibrance", ColorMode::Rgb, SampleType::U8), "colorVibrance");
    assert_eq!(offered_kind("colorVibrance", ColorMode::Rgb, SampleType::U16), "colorVibrance");
    for (mode, depth) in
        [(ColorMode::Rgb, SampleType::F32), (ColorMode::Grayscale, SampleType::U8), (ColorMode::Cmyk, SampleType::U8), (ColorMode::Lab, SampleType::U8)]
    {
        assert_eq!(offered_kind("colorVibrance", mode, depth), "levels", "{mode:?} {depth:?}");
    }
    assert_eq!(entry_of("colorVibrance").map(|e| e.label), Some("Color and vibrance"));
}

/// Neighbor case: greying colorVibrance at 32 bit does not change which other entries 32 bit greys.
#[test]
fn thirty_two_bit_greys_the_same_other_entries_as_before() {
    for kind in ["invert", "posterize", "threshold", "gradientMap"] {
        assert!(!enabled_in(kind, ColorMode::Rgb, SampleType::F32), "{kind} still greyed at 32 bit");
        assert!(enabled_in(kind, ColorMode::Rgb, SampleType::U8), "{kind} offered at 8 bit");
    }
    for kind in ["levels", "curves", "exposure", "hueSaturation", "colorBalance", "blackWhite", "photoFilter", "channelMixer", "colorLookup", "selectiveColor"]
    {
        assert!(enabled_in(kind, ColorMode::Rgb, SampleType::F32), "{kind} still offered at 32 bit");
    }
}

/// Neighbor case: Indexed Color still refuses the whole stroke with its alert, whatever the kind.
#[test]
fn indexed_color_still_refuses_a_color_vibrance_stroke_with_the_alert() {
    let mut s = doc();
    s.execute("image.mode.indexedColor", json!({"palette": "exact", "dither": "none", "forced": "none"})).unwrap();
    let (n, p) = (layer_count(&s), past(&s));
    let e = s.execute(CMD, dab("colorVibrance")).unwrap_err().to_string();
    assert!(e.contains(INDEXED_ALERT), "{e}");
    assert_eq!((layer_count(&s), past(&s)), (n, p), "nothing changes");
}

/// Neighbor case: a Vibrance layer made by `layer.newAdjustmentLayer.vibrance` IS the brush's
/// `colorVibrance` kind, so the stroke paints its mask instead of stacking a second layer.
#[test]
fn an_active_vibrance_layer_still_gets_a_new_layer_from_the_brush() {
    let mut s = doc();
    s.execute("layer.newAdjustmentLayer.vibrance", json!({"vibrance": 20})).unwrap();
    let (id, n, p) = (active(&s).id, layer_count(&s), past(&s));
    assert_eq!(mask_at(&s, 600, 450), 255.0, "Layer > New Adjustment Layer reveals the whole layer");
    let r = s.execute(CMD, json!({"kind": "colorVibrance", "subtract": true, "points": [[600, 450, 1.0]], "size": 100, "hardness": 1.0})).unwrap();
    assert_eq!(r["created"], json!(false), "a mask stroke, not a new layer");
    assert_eq!((layer_count(&s), past(&s)), (n, p + 1), "no new layer, one more state");
    assert_eq!(active(&s).id, id, "the same layer stays active");
    let LayerContent::Adjustment(adj) = &active(&s).content else { panic!("an adjustment layer") };
    assert_eq!(
        *adj,
        Adjustment::Vibrance { vibrance: 20.0, saturation: 0.0, temperature: 0.0, tint: 0.0, use_legacy: false },
        "the active layer keeps its own values"
    );
    assert_eq!(mask_at(&s, 600, 450), 0.0, "the dab painted the mask of the ACTIVE layer");
    assert_eq!(mask_at(&s, 900, 450), 255.0, "the rest of the mask stays");
}

/// Neighbor case: the kinds that exist keep their measured starting values next to the new entry.
#[test]
fn existing_entries_keep_their_starting_values() {
    let Adjustment::Levels { .. } = starting_adjustment("levels", ColorMode::Rgb).unwrap() else { panic!("levels") };
    let Adjustment::Exposure { exposure, offset, gamma } = starting_adjustment("exposure", ColorMode::Rgb).unwrap() else { panic!("exposure") };
    assert_eq!((exposure, offset, gamma), (1.0, 0.0, 1.0));
    for kind in ["light", "clarityDehaze", "grain"] {
        assert!(starting_adjustment(kind, ColorMode::Rgb).is_err(), "{kind} still has no starting values");
    }
}
