use super::*;
use crate::presets::PresetsExt;
use serde_json::json;

fn session() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 32, "height": 32})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    s
}

fn effects(s: &Session) -> Vec<Effect> {
    let d = s.active().unwrap();
    d.doc.layer(d.active_layer.unwrap()).unwrap().effects.items.clone()
}

#[test]
fn pattern_overlay_rejects_an_unknown_scale_before_editing() {
    let mut s = session();
    let active = s.active().unwrap().active_layer.unwrap();
    let target = s.execute("layer.new.layer", json!({"name": "Pattern Target"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.select", json!({"layer": active.0})).unwrap();
    let cmd = "layer.layerStyle.patternOverlay";
    s.execute(cmd, json!({"layer": target, "pattern": "Checkerboard", "scale": 125, "enabled": false})).unwrap();
    let st = s.active().unwrap();
    let overlay = &st.doc.layer(photocraft_doc::LayerId(target)).unwrap().effects.items[0];
    assert!(matches!(overlay, Effect::PatternOverlay { scale, common, .. } if *scale == 1.25 && !common.enabled));
    assert!(effects(&s).is_empty(), "the active layer is not the target");
    let before = st.doc.clone();
    let history = st.history.past_len();

    let error = s.execute(cmd, json!({"layer": target, "pattern": "Checkerboard", "scsale": 200})).unwrap_err().to_string();
    assert!(error.contains("unknown parameter `scsale`") && error.contains("scale"), "{error}");
    let st = s.active().unwrap();
    assert_eq!(st.active_layer, Some(active));
    assert!(std::sync::Arc::ptr_eq(&st.doc, &before), "the layer style stays unchanged");
    assert_eq!(st.history.past_len(), history);
}

/// #8639: Stroke Emboss bevels the outline of the layer with its Stroke effect, shading only
/// the stroke, not the layer; without a stroke it shows nothing, as in Photoshop.
#[test]
fn stroke_emboss_shades_the_stroke_band_only() {
    let render = |stroke: bool, bevel: Option<&str>| {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 120, "height": 90, "background": "#d8d8d8"})).unwrap();
        s.execute("shape.create", json!({"kind": "rect", "rect": [30, 25, 60, 40], "fill": "#3f6fd8"})).unwrap();
        if stroke {
            s.execute("layer.layerStyle.stroke", json!({"size": 10, "position": "outside", "color": "#c0c0c0"})).unwrap();
        }
        if let Some(style) = bevel {
            s.execute("layer.layerStyle.bevelEmboss", json!({"style": style, "size": 6, "depth": 200})).unwrap();
        }
        let d = &s.active().unwrap().doc;
        photocraft_compose::render(d, d.bounds()).into_px()
    };
    let at = |px: &[[f32; 4]], x: usize, y: usize| px[y * 120 + x];
    let (plain, embossed) = (render(true, None), render(true, Some("stroke")));
    // The stroked outline is bevelled inward, inside the stroke only (the stroke covers rows
    // 15..25 above the shape and 65..75 below it; flat it is 0.753): its top edge faces the
    // light, its bottom edge away from it, and the stroke's inner part stays flat.
    for ((x, y), change) in [((60, 16), 1.0), ((60, 73), -1.0), ((60, 23), 0.0), ((60, 66), 0.0)] {
        let (e, p) = (at(&embossed, x, y)[0], at(&plain, x, y)[0]);
        let ok = if change > 0.0 {
            e > p + 0.1
        } else if change < 0.0 {
            e < p - 0.1
        } else {
            (e - p).abs() < 1e-3
        };
        assert!(ok, "({x}, {y}): {e} vs {p}");
    }
    // …while the layer's own pixels and the backdrop stay as they were (an Inner Bevel would
    // shade the rectangle's edge).
    for (x, y) in [(32, 30), (60, 45), (87, 62), (5, 5)] {
        assert_eq!(at(&embossed, x, y), at(&plain, x, y), "({x}, {y})");
    }
    assert_ne!(at(&render(true, Some("inner")), 32, 30), at(&plain, 32, 30), "the old fallback shaded the layer");
    // No stroke, nothing to emboss.
    let (a, b) = (render(false, Some("stroke")), render(false, None));
    let worst = a.iter().zip(&b).flat_map(|(p, q)| p.iter().zip(q).map(|(x, y)| (x - y).abs())).fold(0.0f32, f32::max);
    // Equal but for float rounding: an effect sends the layer through the effects compositor.
    assert!(worst < 1e-6, "{worst}");
}

#[test]
fn bevel_emboss_rejects_an_unknown_key_before_editing() {
    let mut s = session();
    let active = s.active().unwrap();
    let target = active.active_layer.unwrap().0;
    let before = active.doc.clone();
    let command = "layer.layerStyle.bevelEmboss";
    let err = s.execute(command, json!({"layer": target, "size": 7, "deph": 200})).unwrap_err();
    assert!(err.to_string().contains("unknown parameter `deph`"), "{err}");
    assert!(std::sync::Arc::ptr_eq(&s.active().unwrap().doc, &before));

    s.execute(command, json!({"layer": target, "size": 7, "depth": 200, "enabled": false, "useGlobalLight": false})).unwrap();
    let list = effects(&s);
    let Effect::BevelEmboss(bevel) = &list[0] else { panic!("{list:?}") };
    assert_eq!((bevel.size, bevel.depth), (7.0, 2.0));
    assert!(!bevel.enabled && !bevel.use_global_light);
}

#[test]
fn bevel_command_sets_technique_contour_and_texture() {
    let mut s = session();
    s.execute("layer.layerStyle.bevelEmboss", json!({"style": "pillow", "technique": "chiselHard", "contour": true, "contourRange": 70, "texture": "Bubbles", "textureDepth": -200, "textureInvert": true})).unwrap();
    let fx = effects(&s);
    let Effect::BevelEmboss(b) = &fx[0] else { panic!("{fx:?}") };
    assert_eq!((b.style, b.technique), (photocraft_doc::BevelStyle::PillowEmboss, BevelTechnique::ChiselHard));
    assert!((b.contour.as_ref().unwrap().range - 0.7).abs() < 1e-6);
    let t = b.texture.as_ref().unwrap();
    assert_eq!((t.name.as_str(), t.depth, t.invert), ("Bubbles", -2.0, true));
}

/// #6698 review: a glow's Range runs 1..100 %, as its slider and Photoshop's do. A 0 is
/// held at the 1 % floor, and 100 is kept.
#[test]
fn glow_range_is_held_to_one_through_one_hundred() {
    for kind in ["outerGlow", "innerGlow"] {
        for (sent, kept) in [(0.0, 0.01), (-5.0, 0.01), (1.0, 0.01), (50.0, 0.5), (100.0, 1.0), (250.0, 1.0)] {
            let mut s = session();
            s.execute(&format!("layer.layerStyle.{kind}"), json!({"range": sent})).unwrap();
            let range = match &effects(&s)[0] {
                Effect::OuterGlow(g) | Effect::InnerGlow(g) => g.range,
                other => panic!("{other:?}"),
            };
            assert!((range - kept).abs() < 1e-6, "{kind} range {sent} kept as {range}, not {kept}");
        }
    }
    let doc = |id: &str| specs().into_iter().find(|c| c.id == id).map(|c| c.params).unwrap_or_default();
    assert!(doc("layer.layerStyle.outerGlow").contains(r#""range":1..100=50"#));
    assert!(doc("layer.layerStyle.innerGlow").contains(r#""range":1..100=50"#));
}

#[test]
fn bevel_gloss_anti_alias_is_a_param() {
    let mut s = session();
    s.execute("layer.layerStyle.bevelEmboss", json!({"glossContour": "Ring - Double", "glossAntiAlias": true})).unwrap();
    let Effect::BevelEmboss(b) = &effects(&s)[0] else { panic!() };
    assert!(b.gloss_anti_alias);
    s.execute("layer.layerStyle.bevelEmboss", json!({"glossAntiAlias": false})).unwrap();
    let Effect::BevelEmboss(b) = &effects(&s)[0] else { panic!() };
    assert!(!b.gloss_anti_alias);
}

#[test]
fn stroke_overprint_is_a_param() {
    let mut s = session();
    s.execute("layer.layerStyle.stroke", json!({"size": 4, "overprint": true})).unwrap();
    let Effect::Stroke(st) = &effects(&s)[0] else { panic!() };
    assert!(st.overprint);
    s.execute("layer.layerStyle.stroke", json!({"overprint": false})).unwrap();
    let Effect::Stroke(st) = &effects(&s)[0] else { panic!() };
    assert!(!st.overprint);
}

#[test]
fn bevel_shading_fields_are_independent_and_preserved_on_partial_edits() {
    let mut s = session();
    s.execute(
        "layer.layerStyle.bevelEmboss",
        json!({
            "highlightBlend": "Normal", "highlightColor": "#ff0000", "highlightOpacity": 35,
            "shadowBlend": "Color Burn", "shadowColor": "#0000ff", "shadowOpacity": 60
        }),
    )
    .unwrap();
    let fx = effects(&s);
    let Effect::BevelEmboss(bevel) = &fx[0] else { panic!("{fx:?}") };
    assert_eq!(bevel.highlight.blend, BlendMode::Normal);
    assert_eq!(bevel.highlight_color, Color::rgb(1.0, 0.0, 0.0));
    assert!((bevel.highlight.opacity - 0.35).abs() < 0.001);
    assert_eq!(bevel.shadow.blend, BlendMode::ColorBurn);
    assert_eq!(bevel.shadow_color, Color::rgb(0.0, 0.0, 1.0));
    assert!((bevel.shadow.opacity - 0.60).abs() < 0.001);

    let mut changed = fx[0].clone();
    overlay_effect(&mut changed, &json!({"size": 12}));
    let Effect::BevelEmboss(partial) = &changed else { panic!("expected bevel") };
    assert_eq!(partial.highlight, bevel.highlight);
    assert_eq!(partial.highlight_color, bevel.highlight_color);
    assert_eq!(partial.shadow, bevel.shadow);
    assert_eq!(partial.shadow_color, bevel.shadow_color);

    overlay_effect(&mut changed, &json!({"highlightOpacity": 120, "shadowOpacity": -30}));
    let Effect::BevelEmboss(limits) = &changed else { panic!("expected bevel") };
    assert_eq!((limits.highlight.opacity, limits.shadow.opacity), (1.0, 0.0));
}

#[test]
fn every_style_command_adds_its_effect() {
    for kind in ["dropShadow", "innerShadow", "outerGlow", "innerGlow", "stroke", "colorOverlay", "gradientOverlay", "bevelEmboss", "satin"] {
        let mut s = session();
        s.execute(&format!("layer.layerStyle.{kind}"), json!({})).unwrap();
        let fx = effects(&s);
        assert_eq!(fx.len(), 1, "{kind}");
        assert!(fx[0].enabled());
    }
}

#[test]
fn params_are_applied_and_replace_or_add() {
    let mut s = session();
    s.execute("layer.layerStyle.stroke", json!({"size": 7, "position": "inside", "color": "#00ff00", "opacity": 50})).unwrap();
    match &effects(&s)[0] {
        Effect::Stroke(st) => {
            assert_eq!(st.size, 7.0);
            assert_eq!(st.position, StrokePosition::Inside);
            assert_eq!(st.common.opacity, 0.5);
            assert_eq!(st.paint, FxPaint::Color(Color::rgb(0.0, 1.0, 0.0)));
        }
        other => panic!("{other:?}"),
    }
    s.execute("layer.layerStyle.stroke", json!({"size": 2})).unwrap();
    assert_eq!(effects(&s).len(), 1, "replaces");
    s.execute("layer.layerStyle.stroke", json!({"size": 4, "add": true})).unwrap();
    assert_eq!(effects(&s).len(), 2, "adds a second instance");
    s.execute("layer.layerStyle.dropShadow", json!({"blend": "normal", "distance": 12})).unwrap();
    assert!(matches!(&effects(&s)[2], Effect::DropShadow(sh) if sh.common.blend == BlendMode::Normal && sh.distance == 12.0));
}

/// The gradient overlay and the gradient stroke keep their scale in Photoshop's 10-150 %.
#[test]
fn gradient_overlay_and_stroke_scale_stay_in_range() {
    let scale = |s: &Session| match &effects(s)[0] {
        Effect::GradientOverlay { gradient, .. } => gradient.scale,
        Effect::Stroke(st) => match &st.paint {
            FxPaint::Gradient(g) => g.scale,
            other => panic!("{other:?}"),
        },
        other => panic!("{other:?}"),
    };
    for (cmd, p, want) in [
        ("gradientOverlay", json!({"scale": 1000}), 1.5),
        ("gradientOverlay", json!({"scale": 1}), 0.1),
        ("gradientOverlay", json!({"scale": 80}), 0.8),
        ("stroke", json!({"from": "#000000", "to": "#ffffff", "scale": -50}), 0.1),
        ("stroke", json!({"from": "#000000", "to": "#ffffff", "scale": 0}), 0.1),
        ("stroke", json!({"from": "#000000", "to": "#ffffff", "scale": 400}), 1.5),
    ] {
        let mut s = session();
        s.execute(&format!("layer.layerStyle.{cmd}"), p.clone()).unwrap();
        assert!((scale(&s) - want).abs() < 1e-6, "{cmd} {p}: {}", scale(&s));
    }
    // Beyond f32 range is refused before any edit (commands.rs), not clamped.
    let err = session().execute("layer.layerStyle.gradientOverlay", json!({"scale": 1e39})).unwrap_err();
    assert!(format!("{err:?}").contains("finite 32-bit"), "{err:?}");
}

#[test]
fn clear_and_undo() {
    let mut s = session();
    s.execute("layer.layerStyle.colorOverlay", json!({"color": "#ff0000"})).unwrap();
    s.execute("layer.layerStyle.clear", json!({})).unwrap();
    assert!(effects(&s).is_empty());
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(effects(&s).len(), 1);
}

/// #3102: an effect row dropped on the Delete button deletes only that effect, in one step.
#[test]
fn clear_one_effect_by_index() {
    let mut s = session();
    s.execute("layer.layerStyle.dropShadow", json!({})).unwrap();
    s.execute("layer.layerStyle.colorOverlay", json!({"color": "#ff0000"})).unwrap();
    let layer = s.active().unwrap().active_layer.unwrap().0;
    s.execute("layer.layerStyle.clear", json!({"layer": layer, "effect": 0})).unwrap();
    assert!(matches!(effects(&s)[..], [Effect::ColorOverlay { .. }]));
    for bad in [json!({"effect": 5}), json!({"effect": -1}), json!({"effect": "x"}), json!({"effect": 0, "layer": u64::MAX})] {
        assert!(s.execute("layer.layerStyle.clear", bad).is_err());
    }
    assert_eq!(effects(&s).len(), 1, "bad params change nothing");
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(effects(&s).len(), 2);
}

#[test]
fn color_overlay_rejects_unknown_keys_before_edit_and_keeps_targeted_add() {
    let mut s = session();
    let target = s.active().unwrap().active_layer.unwrap();
    s.execute("layer.layerStyle.colorOverlay", json!({"color": "#ff0000"})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    let state = s.active().unwrap();
    let (doc, history, active) = (state.doc.clone(), state.history.past_len(), state.active_layer.unwrap());

    let err = s.execute("layer.layerStyle.colorOverlay", json!({"layer": target.0, "opactiy": 25, "add": true})).unwrap_err().to_string();
    assert!(err.contains("unknown parameter `opactiy`"), "{err}");
    let state = s.active().unwrap();
    assert!(std::sync::Arc::ptr_eq(&state.doc, &doc));
    assert_eq!(state.history.past_len(), history);

    let params = json!({
        "layer": target.0,
        "color": [0.0, 1.0, 0.0],
        "opacity": 25,
        "blend": "Multiply",
        "enabled": false,
        "add": true,
    });
    let r = s.execute("layer.layerStyle.colorOverlay", params).unwrap();
    assert_eq!(r["layer"], json!(target.0));
    let after = &s.active().unwrap().doc;
    let [first, Effect::ColorOverlay { common, color }] = after.layer(target).unwrap().effects.items.as_slice() else {
        panic!("expected the original and added Color Overlay");
    };
    assert_eq!(first, &doc.layer(target).unwrap().effects.items[0]);
    assert_eq!((common.enabled, common.opacity, common.blend), (false, 0.25, BlendMode::Multiply));
    assert_eq!(color.to_rgb(), [0.0, 1.0, 0.0]);
    assert!(after.layer(active).unwrap().effects.items.is_empty());
}

#[test]
fn color_overlay_renders() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 8, "height": 8})).unwrap();
    s.execute("layer.layerStyle.colorOverlay", json!({"color": "#ff0000"})).unwrap();
    let px: Vec<f32> = serde_json::from_value(s.execute("document.pixel", json!({"x": 3, "y": 3})).unwrap()).unwrap();
    assert!(px[0] > 0.99 && px[1] < 0.01, "{px:?}");
}

#[test]
fn gradient_styles_parse() {
    assert_eq!(gradient_style("Radial"), GradientStyle::Radial);
    assert_eq!(gradient_style("diamond"), GradientStyle::Diamond);
    assert_eq!(gradient_style("?"), GradientStyle::Linear);
}

fn snapshot(fx: &Effect) -> Value {
    serde_json::to_value(fx).unwrap()
}

#[test]
fn every_kind_has_factory_defaults() {
    for kind in ["dropShadow", "innerShadow", "outerGlow", "innerGlow", "stroke", "colorOverlay", "gradientOverlay", "patternOverlay", "satin", "bevelEmboss"] {
        assert!(effect_defaults(kind).as_object().is_some_and(|o| !o.is_empty()), "{kind}");
        assert!(effect_from_params(kind, &json!({})).is_some(), "{kind}");
    }
    assert!(effect_from_params("nope", &json!({})).is_none());
}

#[test]
fn replace_builds_edits_and_preserves_instances() {
    let mut s = session();
    // Two strokes: the first edits a snapshot (params overlay), the second is fresh.
    let first = Effect::Stroke(StrokeFx {
        common: photocraft_doc::FxCommon::new(BlendMode::Normal, 1.0),
        size: 7.0,
        position: StrokePosition::Outside,
        paint: FxPaint::Gradient(Gradient { stops: vec![(0.0, Color::rgb(0.0, 0.0, 1.0)), (1.0, Color::WHITE)], ..Gradient::default() }),
        overprint: false,
    });
    let r = s
        .execute(
            "layer.layerStyle.replace",
            json!({"effects": [
                {"kind": "stroke", "fx": snapshot(&first), "params": {"opacity": 50}},
                {"kind": "stroke", "params": {"size": 2, "color": "#ffffff"}},
            ]}),
        )
        .unwrap();
    assert_eq!(r["effects"], 2);
    let fx = effects(&s);
    assert_eq!(fx.len(), 2, "order preserved");
    match (&fx[0], &fx[1]) {
        (Effect::Stroke(a), Effect::Stroke(b)) => {
            assert_eq!(a.common.opacity, 0.5);
            // The overlay must not clobber the gradient paint it doesn't model.
            assert!(matches!(&a.paint, FxPaint::Gradient(g) if g.stops.len() == 2 && g.stops[0].1 == Color::rgb(0.0, 0.0, 1.0)));
            assert_eq!(b.size, 2.0);
            assert_eq!(b.paint, FxPaint::Color(Color::rgb(1.0, 1.0, 1.0)));
        }
        other => panic!("{other:?}"),
    }
    // Replacing with an empty list clears the layer.
    s.execute("layer.layerStyle.replace", json!({"effects": []})).unwrap();
    assert!(effects(&s).is_empty());
}

#[test]
fn replace_rejects_bad_entries_gracefully() {
    let mut s = session();
    let stroke = Effect::Stroke(StrokeFx {
        common: photocraft_doc::FxCommon::new(BlendMode::Normal, 1.0),
        size: 3.0,
        position: StrokePosition::Outside,
        paint: FxPaint::Color(Color::BLACK),
        overprint: false,
    });
    for p in [
        json!({}),
        json!({"effects": "nope"}),
        json!({"effects": [{"params": {}}]}),
        json!({"effects": [{"kind": "nope"}]}),
        json!({"effects": [{"kind": "stroke", "fx": {"Bogus": {}}}]}),
        json!({"effects": [{"kind": "stroke", "fx": 3}]}),
        json!({"effects": [{"kind": "dropShadow", "fx": snapshot(&stroke)}]}),
        json!({"effects": [{"kind": "stroke", "fx": snapshot(&stroke), "params": "nope"}]}),
    ] {
        assert!(s.execute("layer.layerStyle.replace", p).is_err());
    }
    // A long list is refused, not run.
    let many: Vec<_> = (0..257).map(|_| json!({"kind": "stroke"})).collect();
    assert!(s.execute("layer.layerStyle.replace", json!({"effects": many})).is_err());
    assert!(effects(&s).is_empty(), "nothing was applied");
}

#[test]
fn contour_and_noise_params_edit_existing_effects() {
    let mut s = session();
    s.execute("layer.layerStyle.dropShadow", json!({})).unwrap();
    let before = effects(&s);
    let Effect::DropShadow(_) = &before[0] else { panic!("{before:?}") };
    let fx0 = snapshot(&before[0]);
    // Unknown contour names are carried, not clobbered to Linear.
    s.execute("layer.layerStyle.replace", json!({"effects": [{"kind": "dropShadow", "fx": fx0, "params": {"contour": "Cone", "noise": 30}}]})).unwrap();
    let fx = effects(&s);
    let Effect::DropShadow(sh) = &fx[0] else { panic!("{fx:?}") };
    assert_eq!(sh.contour, builtin_contour("Cone").unwrap(), "known preset applies");
    assert!((sh.noise - 0.3).abs() < 1e-6, "noise in percent");
    // An imported contour with an unknown name survives the same round trip.
    let imported = Contour::Custom {
        name: "Photoshop contour".into(),
        points: vec![photocraft_doc::adjust::CurvePoint { input: 0.0, output: 1.0 }, photocraft_doc::adjust::CurvePoint { input: 1.0, output: 0.0 }],
        corners: vec![],
    };
    let mut carried = before[0].clone();
    if let Effect::DropShadow(c) = &mut carried {
        c.contour = imported.clone();
    }
    overlay_effect(&mut carried, &json!({"contour": "Photoshop contour"}));
    let Effect::DropShadow(after) = &carried else { panic!() };
    assert_eq!(after.contour, imported);
    // Linear applies by name.
    let mut back = carried;
    overlay_effect(&mut back, &json!({"contour": "Linear"}));
    let Effect::DropShadow(lin) = &back else { panic!() };
    assert_eq!(lin.contour, Contour::Linear);
}

#[test]
fn contour_presets_match_photoshop() {
    // Photoshop 27.11, measured through Satin: Cone and Cone − Inverted Satins are identical,
    // and Gaussian reads 0.36 at 0.5 through Satin but 0.64 as the preset curve (glows, gloss).
    let lut = |name: &str| {
        let Some(Contour::Custom { points, corners, .. }) = builtin_contour(name) else { panic!("{name}") };
        photocraft_compose::adjust::contour_curve_lut(&points, &corners)
    };
    let satin = |name: &str| photocraft_compose::effects::satin_lut(&builtin_contour(name).unwrap()).unwrap();
    let at = |l: &[f32], x: f32| l[(x * (l.len() - 1) as f32).round() as usize];
    let (cone, inverted) = (satin("Cone"), satin("Cone - Inverted"));
    for x in [0.1, 0.25, 0.5, 0.8] {
        assert!((at(&cone, x) - at(&inverted, x)).abs() < 0.03, "{x}: {} vs {}", at(&cone, x), at(&inverted, x));
    }
    assert!((at(&satin("Gaussian"), 0.5) - 0.36).abs() < 0.04, "{}", at(&satin("Gaussian"), 0.5));
    assert!((at(&lut("Gaussian"), 0.5) - 0.64).abs() < 0.03, "{}", at(&lut("Gaussian"), 0.5));
    assert!((at(&lut("Cove - Deep"), 0.0) - 0.26).abs() < 0.02, "Cove - Deep starts above zero");
}

/// #5177: a Gradient Overlay (and a gradient stroke) takes any number of colour stops and
/// transparency stops, replacing From/To; bad lists are refused, not silently dropped.
#[test]
fn gradient_overlay_takes_explicit_stops() {
    let mut s = session();
    let stops = json!([[0.0, "#ff0000"], [0.5, "#00ff00"], [1.0, "#0000ff"]]);
    s.execute("layer.layerStyle.gradientOverlay", json!({"stops": stops, "opacityStops": [[0, 100], [1, 50]]})).unwrap();
    let Effect::GradientOverlay { gradient, .. } = &effects(&s)[0] else { panic!() };
    assert_eq!(gradient.stops.len(), 3);
    assert_eq!(gradient.stops[1], (0.5, photocraft_color::Color::rgb(0.0, 1.0, 0.0)));
    assert_eq!(gradient.opacity_stops, vec![(0.0, 1.0), (1.0, 0.5)]);
    // Editing the same overlay: new stops replace the list (sorted), unsorted input is sorted,
    // and a geometry-only edit keeps the three stops.
    s.execute("layer.layerStyle.gradientOverlay", json!({"stops": [[1.0, "#ffffff"], [0.25, [0.0, 0.0, 0.0]]], "opacityStops": []})).unwrap();
    let Effect::GradientOverlay { gradient, .. } = &effects(&s)[0] else { panic!() };
    assert_eq!(gradient.stops.iter().map(|s| s.0).collect::<Vec<_>>(), vec![0.25, 1.0]);
    assert!(gradient.opacity_stops.is_empty(), "[] means opaque");
    s.execute("layer.layerStyle.gradientOverlay", json!({"stops": stops})).unwrap();
    // The dialog's path: the snapshot plus a geometry edit keeps the three stops.
    let fx = serde_json::to_value(&effects(&s)[0]).unwrap();
    s.execute("layer.layerStyle.replace", json!({"effects": [{"kind": "gradientOverlay", "fx": fx, "params": {"angle": 45}}]})).unwrap();
    let Effect::GradientOverlay { gradient, .. } = &effects(&s)[0] else { panic!() };
    assert_eq!((gradient.stops.len(), gradient.angle), (3, 45.0));
    let e = s.execute("layer.layerStyle.replace", json!({"effects": [{"kind": "gradientOverlay", "params": {"stops": [[0, "#ff0000"]]}}]})).unwrap_err();
    assert!(matches!(e, EngineError::BadParams { .. }), "{e}");
    // A gradient stroke takes stops too.
    s.execute("layer.layerStyle.stroke", json!({"size": 4, "stops": [[0, "#ff0000"], [0.5, "#00ff00"], [1, "#0000ff"]]})).unwrap();
    assert!(effects(&s).iter().any(|e| matches!(e, Effect::Stroke(st) if matches!(&st.paint, FxPaint::Gradient(g) if g.stops.len() == 3))));
    // Malformed lists are errors and change nothing.
    for bad in [
        json!({"stops": "red"}),
        json!({"stops": [[0, "#ff0000"]]}),
        json!({"stops": [[0, "#ff0000"], ["x", "#0000ff"]]}),
        json!({"stops": [[0, "#ff0000"], [1, 7]]}),
        json!({"stops": [[0, "#ff0000"], [f64::NAN, "#0000ff"]]}),
        json!({"stops": vec![json!([0, "#ff0000"]); 257]}),
        json!({"opacityStops": [[0, 100]]}),
        json!({"opacityStops": [[0, "x"], [1, 1]]}),
    ] {
        let e = s.execute("layer.layerStyle.gradientOverlay", bad.clone()).unwrap_err();
        assert!(matches!(e, EngineError::BadParams { .. }), "{bad}: {e}");
    }
    let Effect::GradientOverlay { gradient, .. } = &effects(&s)[0] else { panic!() };
    assert_eq!(gradient.stops.len(), 3, "a refused edit keeps the gradient");
    // Positions outside 0..1 are clamped.
    s.execute("layer.layerStyle.gradientOverlay", json!({"stops": [[-1, "#000000"], [2, "#ffffff"]]})).unwrap();
    let Effect::GradientOverlay { gradient, .. } = &effects(&s)[0] else { panic!() };
    assert_eq!(gradient.stops.iter().map(|s| s.0).collect::<Vec<_>>(), vec![0.0, 1.0]);
}

#[test]
fn gradient_overlay_method_matches_photoshop() {
    // Photoshop 27.11, Classic Gradient Overlay #000000 → #ffffff (Smoothness 100 %): 0.037 at
    // t = 1/16 and 0.5 in the middle; straight stops would give 0.0625.
    let mut s = session();
    s.execute("layer.layerStyle.gradientOverlay", json!({"from": "#000000", "to": "#ffffff", "method": "classic"})).unwrap();
    let Effect::GradientOverlay { gradient, .. } = &effects(&s)[0] else { panic!() };
    let at = |t: f32| {
        let w = gradient.stops.windows(2).find(|w| t >= w[0].0 && t <= w[1].0).unwrap();
        let u = (t - w[0].0) / (w[1].0 - w[0].0).max(1e-6);
        w[0].1.to_rgb()[0] + (w[1].1.to_rgb()[0] - w[0].1.to_rgb()[0]) * u
    };
    assert!((at(1.0 / 16.0) - 0.037).abs() < 0.004, "{}", at(1.0 / 16.0));
    assert!((at(0.5) - 0.5).abs() < 0.004, "{}", at(0.5));
    // Without a method the two stops stay as they are.
    s.execute("layer.layerStyle.gradientOverlay", json!({"from": "#000000", "to": "#ffffff", "add": true})).unwrap();
    let plain = effects(&s).iter().filter(|e| matches!(e, Effect::GradientOverlay { gradient, .. } if gradient.stops.len() == 2)).count();
    assert_eq!(plain, 1, "the added overlay keeps its two stops");
}

#[test]
fn drop_shadow_rejects_an_unknown_key_before_editing() {
    let mut s = session();
    let active = s.active().unwrap();
    let layer = active.active_layer.unwrap();
    let before = active.doc.clone();
    let history = active.history.past_len();
    let error = s.execute("layer.layerStyle.dropShadow", json!({"layer": layer.0, "distnace": 14})).unwrap_err().to_string();
    assert!(error.contains("unknown parameter `distnace`"), "{error}");
    let active = s.active().unwrap();
    assert_eq!(active.doc, before);
    assert_eq!(active.history.past_len(), history);

    s.execute("layer.layerStyle.dropShadow", json!({"layer": layer.0, "distance": 14, "enabled": false})).unwrap();
    let Effect::DropShadow(shadow) = &effects(&s)[0] else { panic!("expected a Drop Shadow") };
    assert_eq!(shadow.distance, 14.0);
    assert!(!shadow.common.enabled);
}

#[test]
fn contour_presets_and_custom_curves_apply_in_one_undo_step() {
    let mut s = session();
    // Picking Cone: the preset's own curve, its points corners, in one undo step.
    s.execute("layer.layerStyle.dropShadow", json!({"contour": "Cone", "antiAlias": true})).unwrap();
    let Effect::DropShadow(sh) = &effects(&s)[0] else { panic!() };
    assert_eq!(sh.contour, builtin_contour("Cone").unwrap());
    assert!(sh.contour.is_corner(1) && sh.anti_alias);
    let Contour::Custom { points, corners, .. } = &sh.contour else { panic!() };
    let lut = photocraft_compose::adjust::contour_curve_lut(points, corners);
    let at = |x: f32| lut[(x * (lut.len() - 1) as f32).round() as usize];
    // Photoshop's measured Cone: 0 at both ends, a 0.99 peak at 0.5, symmetric.
    assert!(at(0.0).abs() < 1e-3 && at(1.0).abs() < 1e-3 && at(0.5) > 0.98, "a Λ: {} {} {}", at(0.0), at(0.5), at(1.0));
    assert!((at(0.25) - at(0.75)).abs() < 0.03, "symmetric: {} vs {}", at(0.25), at(0.75));
    assert_eq!(contour_param(&sh.contour), json!("Cone"));
    s.execute("edit.undo", json!({})).unwrap();
    assert!(effects(&s).is_empty(), "one undo removes it");

    // An edited curve (the Contour Editor's param) round trips exactly, in every effect.
    let curve = json!({"name": "Mine", "points": [[0.0, 0.2], [0.4, 0.9], [1.0, 0.1]], "corners": [false, true, false]});
    for kind in ["dropShadow", "innerShadow", "outerGlow", "innerGlow", "satin"] {
        let mut fx = fresh_effect(kind).unwrap();
        overlay_effect(&mut fx, &json!({"contour": curve}));
        let v = values(&fx, "contour");
        assert_eq!(v, curve, "{kind}");
    }
    let mut bevel = fresh_effect("bevelEmboss").unwrap();
    overlay_effect(&mut bevel, &json!({"contour": true, "contourName": curve, "glossContour": "Ring"}));
    let Effect::BevelEmboss(b) = &bevel else { panic!() };
    assert_eq!(contour_param(&b.contour.as_ref().unwrap().contour), curve);
    assert_eq!(b.gloss_contour, builtin_contour("Ring").unwrap());
    // Malformed curves leave the contour alone.
    for bad in [json!({"points": [[0.5, 0.5]]}), json!({"points": [[0.0, "x"], [1.0, 1.0]]}), json!({"points": "no"}), json!(7)] {
        let mut fx = fresh_effect("dropShadow").unwrap();
        overlay_effect(&mut fx, &json!({"contour": bad}));
        assert_eq!(values(&fx, "contour"), json!("Linear"));
    }

    // `.shc` round trip of a curve with a corner.
    let mine = contour_from_param(&curve).unwrap();
    let back = contours_from_shc(&contour_to_shc(&mine).unwrap()).unwrap();
    let back = contour_from_param(&back[0]).unwrap();
    let Contour::Custom { points, corners, .. } = &back else { panic!() };
    assert_eq!(corners, &vec![false, true, false]);
    assert!((points[1].input - 0.4).abs() < 0.003 && (points[1].output - 0.9).abs() < 0.003, "{points:?}");
}

fn values(fx: &Effect, key: &str) -> Value {
    let c = match fx {
        Effect::DropShadow(s) | Effect::InnerShadow(s) => &s.contour,
        Effect::OuterGlow(g) | Effect::InnerGlow(g) => &g.contour,
        Effect::Satin(s) => &s.contour,
        _ => panic!("{key}: no contour"),
    };
    contour_param(c)
}

#[test]
fn make_default_then_reset_restores_it() {
    let mut s = session();
    // Factory default first: Reset without a saved default gives the factory set.
    let r = s.execute("layer.layerStyle.defaultFor", json!({"kind": "stroke"})).unwrap();
    assert_eq!(r["user"], json!(false));
    assert_eq!(r["params"]["size"], json!(1));
    s.execute(
        "layer.layerStyle.makeDefault",
        json!({"kind": "stroke", "params": {"size": 9, "position": "inside", "blend": "Normal", "opacity": 100, "color": "#000000"}}),
    )
    .unwrap();
    let r = s.execute("layer.layerStyle.defaultFor", json!({"kind": "stroke"})).unwrap();
    assert_eq!(r["user"], json!(true));
    assert_eq!(r["params"]["size"], json!(9));
    // Bad kinds and params are graceful errors.
    assert!(s.execute("layer.layerStyle.makeDefault", json!({"kind": "nope", "params": {}})).is_err());
    assert!(s.execute("layer.layerStyle.makeDefault", json!({"kind": "stroke", "params": "x"})).is_err());
    assert!(s.execute("layer.layerStyle.defaultFor", json!({"kind": "nope"})).is_err());
}

/// #7765: a stroke built without params was red, while the dialog's factory default was
/// black. Both now give Photoshop's Reset to Default: 1 px, inside, Normal, 100 %, black.
#[test]
fn fresh_effects_match_the_dialog_factory_defaults() {
    for kind in ["dropShadow", "innerShadow", "outerGlow", "innerGlow", "stroke", "colorOverlay", "gradientOverlay", "patternOverlay", "satin", "bevelEmboss"] {
        let bare = effect_from_params(kind, &json!({})).unwrap();
        let dialog = effect_from_params(kind, &effect_defaults(kind)).unwrap();
        assert_eq!(bare, dialog, "{kind}");
    }
    let Some(Effect::Stroke(st)) = effect_from_params("stroke", &json!({})) else { panic!("no stroke") };
    assert_eq!((st.size, st.position, st.common.blend, st.common.opacity), (1.0, StrokePosition::Inside, BlendMode::Normal, 1.0));
    assert_eq!(st.paint, FxPaint::Color(Color::BLACK));
}

#[test]
fn layer_style_defaults_persist_with_presets() {
    let mut s = session();
    s.execute("layer.layerStyle.makeDefault", json!({"kind": "stroke", "params": {"size": 9}})).unwrap();
    let blob = s.presets().to_json(&s);
    let mut t = crate::session();
    t.load_presets_json(blob);
    let r = t.execute("layer.layerStyle.defaultFor", json!({"kind": "stroke"})).unwrap();
    assert_eq!(r["user"], json!(true));
    assert_eq!(r["params"]["size"], json!(9));
}

#[test]
fn unchanged_dense_imported_stops_roundtrip_without_edit_limit_regression() {
    let mut s = session();
    let gradient = Gradient { stops: (0..300).map(|i| (i as f32 / 299.0, Color::rgb(i as f32 / 777.0, 0.123456, 0.9))).collect(), ..Gradient::default() };
    let fx = Effect::GradientOverlay { common: FxCommon::new(BlendMode::Normal, 1.0), gradient: gradient.clone(), dither: false, interpolation: None };
    let stops: Vec<_> = gradient.stops.iter().map(|(t, c)| json!([t, c])).collect();
    s.execute("layer.layerStyle.replace", json!({"effects":[{"kind":"gradientOverlay","fx":fx,"params":{"stops":stops}}]})).unwrap();
    let doc = s.active().unwrap();
    let saved = &doc.doc.layer(doc.active_layer.unwrap()).unwrap().effects.items[0];
    assert_eq!(saved, &fx);
    let mut edited = stops;
    edited[1] = json!([0.01, "#ffffff"]);
    assert!(s.execute("layer.layerStyle.replace", json!({"effects":[{"kind":"gradientOverlay","fx":fx,"params":{"stops":edited}}]})).is_err());
}

/// A gradient stroke takes `shapeburst`, still takes the other styles, and an unknown style
/// is refused instead of drawing Linear (#14999).
#[test]
fn stroke_gradient_style_takes_shape_burst_and_refuses_unknown_names() {
    let mut s = session();
    s.execute("layer.layerStyle.stroke", json!({"size": 8, "from": "#000000", "to": "#ffffff", "style": "shapeburst"})).unwrap();
    let style = |s: &Session| match &effects(s)[0] {
        Effect::Stroke(StrokeFx { paint: FxPaint::Gradient(g), .. }) => g.style,
        other => panic!("not a gradient stroke: {other:?}"),
    };
    assert_eq!(style(&s), GradientStyle::ShapeBurst);
    s.execute("layer.layerStyle.stroke", json!({"size": 8, "from": "#000000", "to": "#ffffff", "style": "Diamond"})).unwrap();
    assert_eq!(style(&s), GradientStyle::Diamond);
    let before = effects(&s);
    let err = s.execute("layer.layerStyle.stroke", json!({"size": 3, "from": "#000000", "to": "#ffffff", "style": "shape-burst"})).unwrap_err();
    assert!(err.to_string().contains("style"), "{err}");
    assert_eq!(effects(&s), before, "a refused command changes nothing");
    // The gradient overlay keeps reading an unknown name as Linear.
    s.execute("layer.layerStyle.gradientOverlay", json!({"style": "shapeburst"})).unwrap();
}
