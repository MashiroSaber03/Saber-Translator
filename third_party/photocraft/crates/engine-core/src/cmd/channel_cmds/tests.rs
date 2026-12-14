use super::*;
use crate::color_cmds::ColorExt;
use photocraft_color::SampleType;

fn session_depth(depth: u32) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 40, "height": 20, "depth": depth})).unwrap();
    s
}

fn session() -> Session {
    session_depth(8)
}

fn doc(s: &Session) -> &Document {
    &s.active().unwrap().doc
}

fn chan(s: &Session, i: usize, x: i32, y: i32) -> f32 {
    doc(s).channels[i].surface.sample_channel(x, y, 0)
}

fn sel_at(s: &Session, x: i32, y: i32) -> f32 {
    doc(s).selection.as_ref().map_or(0.0, |m| m.sample_channel(x, y, 0))
}

fn px(s: &Session, x: i32, y: i32) -> Vec<f32> {
    let d = s.active().unwrap();
    d.doc.layer(d.active_layer.unwrap()).unwrap().surface().unwrap().pixel(x, y)
}

fn rect(s: &mut Session, x: i32, y: i32, w: u32, h: u32, mode: &str) {
    s.execute("select.rect", json!({"x": x, "y": y, "width": w, "height": h, "mode": mode})).unwrap();
}

#[test]
fn specs_are_documented_and_registered() {
    crate::install().unwrap();
    for sp in specs() {
        assert!(crate::commands::find(sp.id).is_some(), "{} not registered", sp.id);
        assert!(sp.params.starts_with('{'), "{}", sp.id);
    }
}

#[test]
fn save_selection_new_and_operations() {
    for depth in [8, 16, 32] {
        let mut s = session_depth(depth);
        assert!(s.execute("select.saveSelection", json!({})).is_err(), "needs a selection");
        rect(&mut s, 0, 0, 10, 20, "replace");
        let r = s.execute("select.saveSelection", json!({})).unwrap();
        assert_eq!(r["channel"], 0);
        assert_eq!(r["name"], "Alpha 1");
        let d = doc(&s);
        assert_eq!(d.channels[0].surface.format(), channel_format(d));
        assert_eq!(d.channels[0].surface.format().sample, SampleType::ALL[[8, 16, 32].iter().position(|v| *v == depth).unwrap()]);
        assert_eq!(chan(&s, 0, 5, 5), 1.0);
        assert_eq!(chan(&s, 0, 15, 5), 0.0);

        // add / subtract / intersect / replace into the existing channel
        rect(&mut s, 5, 0, 10, 20, "replace");
        s.execute("select.saveSelection", json!({"channel": 0, "operation": "add"})).unwrap();
        assert_eq!((chan(&s, 0, 2, 5), chan(&s, 0, 12, 5), chan(&s, 0, 20, 5)), (1.0, 1.0, 0.0));
        rect(&mut s, 0, 0, 3, 20, "replace");
        s.execute("select.saveSelection", json!({"channel": 0, "operation": "subtract"})).unwrap();
        assert_eq!((chan(&s, 0, 1, 5), chan(&s, 0, 5, 5)), (0.0, 1.0));
        rect(&mut s, 10, 0, 30, 20, "replace");
        s.execute("select.saveSelection", json!({"channel": "Alpha 1", "operation": "intersect"})).unwrap();
        assert_eq!((chan(&s, 0, 5, 5), chan(&s, 0, 12, 5)), (0.0, 1.0));
        s.execute("select.saveSelection", json!({"channel": 0, "operation": "replace", "name": "Mine"})).unwrap();
        assert_eq!((chan(&s, 0, 5, 5), chan(&s, 0, 30, 5)), (0.0, 1.0));
        assert_eq!(doc(&s).channels[0].name, "Mine");
        assert!(s.execute("select.saveSelection", json!({"operation": "bogus"})).is_err());
        assert!(s.execute("select.saveSelection", json!({"channel": 7, "operation": "add"})).is_err());
    }
}

#[test]
fn load_selection_operations_and_invert() {
    let mut s = session();
    rect(&mut s, 0, 0, 20, 20, "replace");
    s.execute("select.saveSelection", json!({})).unwrap();
    s.execute("select.deselect", json!({})).unwrap();
    s.execute("select.loadSelection", json!({"channel": 0})).unwrap();
    assert_eq!((sel_at(&s, 5, 5), sel_at(&s, 25, 5)), (1.0, 0.0));
    s.execute("select.loadSelection", json!({"channel": 0, "invert": true})).unwrap();
    assert_eq!((sel_at(&s, 5, 5), sel_at(&s, 25, 5)), (0.0, 1.0));
    rect(&mut s, 10, 0, 20, 20, "replace");
    s.execute("select.loadSelection", json!({"channel": 0, "operation": "add"})).unwrap();
    assert_eq!((sel_at(&s, 5, 5), sel_at(&s, 25, 5), sel_at(&s, 35, 5)), (1.0, 1.0, 0.0));
    rect(&mut s, 10, 0, 20, 20, "replace");
    s.execute("select.loadSelection", json!({"channel": 0, "operation": "subtract"})).unwrap();
    assert_eq!((sel_at(&s, 15, 5), sel_at(&s, 25, 5)), (0.0, 1.0));
    rect(&mut s, 10, 0, 20, 20, "replace");
    s.execute("select.loadSelection", json!({"channel": "Alpha 1", "operation": "intersect"})).unwrap();
    assert_eq!((sel_at(&s, 15, 5), sel_at(&s, 25, 5)), (1.0, 0.0));
    assert!(s.execute("select.loadSelection", json!({})).is_err());
    assert!(s.execute("select.loadSelection", json!({"channel": 0, "operation": "xor"})).is_err());
    // undo restores the previous selection
    s.undo();
    assert_eq!(sel_at(&s, 25, 5), 1.0);
}

/// Paints the 40 × 20 background with neutral greys, `grey(x)` in column `x` (`edit.fill` is
/// engine-paint's, not in this crate's session).
fn paint_greys(s: &mut Session, grey: impl Fn(usize) -> f32) {
    let d = s.active_mut().unwrap();
    let id = d.active_layer.unwrap();
    let surf = std::sync::Arc::make_mut(d.doc_mut()).layer_mut(id).unwrap().surface_mut().unwrap();
    let n = surf.format().channels();
    let mut px = vec![1.0; 40 * 20 * n];
    for (i, p) in px.chunks_exact_mut(n).enumerate() {
        p[..3].fill(grey(i % 40));
    }
    surf.write_region(Rect::new(0, 0, 40, 20), &px);
}

#[test]
fn intersecting_the_composite_luminosity_with_itself_narrows_it_toward_the_whites() {
    // Luminosity masks: ⌘-click the composite, then ⌘⇧⌥-click it again and again. Each step multiplies the
    // selection by the luminosity, so it narrows to brighter tones while white stays fully selected; Select All
    // minus the lights minus the darks leaves the midtones. Min / max combining left the first unchanged and the
    // second empty.
    for depth in [8, 16] {
        let mut s = session_depth(depth);
        // Neutral greys from black (x 0) to white (x 39).
        paint_greys(&mut s, |x| x as f32 / 39.0);
        let load = |s: &mut Session, operation: &str, invert: bool| {
            s.execute("select.loadSelection", json!({"channel": "composite", "operation": operation, "invert": invert})).unwrap();
            (0..40).map(|x| sel_at(s, x, 5)).collect::<Vec<f32>>()
        };
        let lights = load(&mut s, "new", false);
        let lights2 = load(&mut s, "intersect", false);
        let lights3 = load(&mut s, "intersect", false);
        let step = 1.0 / 255.0 + 1e-6;
        for x in 1..39 {
            assert!(lights2[x] < lights[x] && lights3[x] <= lights2[x], "depth {depth}, x {x}: each step selects every grey less");
            assert!((lights2[x] - lights[x] * lights[x]).abs() <= step, "depth {depth}, x {x}: the step multiplies by the luminosity");
        }
        assert!(lights3[20] < lights2[20], "depth {depth}: a middle grey keeps narrowing");
        assert!([&lights, &lights2, &lights3].iter().all(|l| l[39] == 1.0 && l[0] == 0.0), "depth {depth}: white stays selected, black never is");
        s.execute("select.all", json!({})).unwrap();
        let darks = load(&mut s, "subtract", false);
        assert!(darks[0] == 1.0 && darks[39] == 0.0 && darks[20] > 0.4, "depth {depth}: Select All minus the lights is the darks");
        let mids = load(&mut s, "subtract", true);
        assert!(mids[0] == 0.0 && mids[39] == 0.0, "depth {depth}: the midtones hold neither black nor white");
        assert!(mids[20] > 0.2 && mids[20] > mids[5] && mids[20] > mids[34], "depth {depth}: they peak at the middle grey");
    }
}

#[test]
fn the_composite_loads_its_luminosity_in_the_working_gray() {
    // ⌘-click on the composite converts it into Color Settings › Gray, as Photoshop does: a dot gain gray selects a
    // middle grey clearly less than Gray Gamma 2.2 (about half), so the 50 % ants move with the setting. Inverting
    // inverts that gray, not each colour plane before the conversion.
    let load = |gray: &str, invert: bool| {
        let mut s = session();
        s.execute("edit.colorSettings", json!({"workingGray": gray})).unwrap();
        paint_greys(&mut s, |_| 128.0 / 255.0);
        s.execute("select.loadSelection", json!({"channel": "composite", "invert": invert})).unwrap();
        sel_at(&s, 5, 5)
    };
    let (gamma, dot_gain) = (load("gray-gamma-2.2", false), load("dot-gain-20-compat", false));
    assert!((gamma - 0.5).abs() < 0.03, "Gray Gamma 2.2: a middle grey is about half selected ({gamma})");
    assert!(dot_gain < gamma - 0.05, "a dot gain gray selects it less ({dot_gain} vs {gamma})");
    let inverted = load("dot-gain-20-compat", true);
    assert!((inverted - (1.0 - dot_gain)).abs() <= 1.0 / 255.0 + 1e-6, "inverted: {inverted} vs 1 - {dot_gain}");
}

#[test]
fn channel_management_and_view_state() {
    let mut s = session();
    let r = s.execute("channel.new", json!({"fill": "white", "name": "W"})).unwrap();
    assert_eq!(r["channel"], 0);
    assert_eq!(chan(&s, 0, 3, 3), 1.0);
    // A new channel is targeted and shown alone.
    let st = s.active().unwrap();
    assert_eq!(st.channel_view.target, ChannelTarget::Alpha(0));
    assert!(st.channel_view.alpha_shown(0) && st.channel_view.visible_colors(3) == 0);
    s.execute("channel.new", json!({})).unwrap();
    assert_eq!(doc(&s).channels[1].name, "Alpha 1");
    s.execute("channel.duplicate", json!({"channel": 0})).unwrap();
    assert_eq!(doc(&s).channels[2].name, "W copy");
    s.execute("channel.duplicate", json!({"channel": "red", "invert": true})).unwrap();
    assert_eq!(doc(&s).channels[3].name, "Red copy");
    assert_eq!(chan(&s, 3, 1, 1), 0.0, "white image, inverted");
    s.execute("channel.rename", json!({"channel": 1, "name": "Renamed"})).unwrap();
    assert!(s.execute("channel.rename", json!({"channel": 1, "name": " "})).is_err());
    s.execute("channel.move", json!({"channel": "Renamed", "to": 0})).unwrap();
    let names: Vec<_> = doc(&s).channels.iter().map(|c| c.name.clone()).collect();
    assert_eq!(names, ["Renamed", "W", "W copy", "Red copy"]);
    s.execute("channel.target", json!({"channel": 1})).unwrap();
    s.execute("channel.delete", json!({"channel": 0})).unwrap();
    assert_eq!(s.active().unwrap().channel_view.target, ChannelTarget::Alpha(0), "target follows its channel");
    s.execute("channel.delete", json!({})).unwrap();
    assert_eq!(s.active().unwrap().channel_view.target, ChannelTarget::Composite);
    assert_eq!(doc(&s).channels.len(), 2);
    // Visibility toggles (eye) for colour, composite, alpha.
    s.execute("channel.setVisible", json!({"channel": "blue", "visible": false})).unwrap();
    assert!(!s.active().unwrap().channel_view.color_visible(2));
    s.execute("channel.setVisible", json!({"channel": "composite"})).unwrap();
    assert_eq!(s.active().unwrap().channel_view.visible_colors(3), 3);
    s.execute("channel.setVisible", json!({"channel": 1})).unwrap();
    assert!(s.active().unwrap().channel_view.alpha_shown(1));
    assert!(!s.active().unwrap().channel_view.is_plain(doc(&s)));
    // Viewing state doesn't dirty or add history.
    let hist = s.active().unwrap().history.entries().len();
    s.execute("channel.target", json!({"channel": "green"})).unwrap();
    assert_eq!(s.active().unwrap().history.entries().len(), hist);
    let j = s.execute("channel.list", json!({})).unwrap();
    assert_eq!(j["target"]["kind"], "color");
    assert_eq!(j["alpha"].as_array().unwrap().len(), 2);
    // Undo of the delete brings the channel back; the view stays valid.
    s.undo();
    assert_eq!(doc(&s).channels.len(), 3);
}

#[test]
fn deleting_an_earlier_channel_keeps_the_last_channel_targeted() {
    for depth in [8, 16, 32] {
        let mut s = session_depth(depth);
        s.execute("channel.new", json!({"name": "Remove", "fill": "black"})).unwrap();
        s.execute("channel.new", json!({"name": "Keep", "fill": "white"})).unwrap();
        let layer_before = px(&s, 5, 5);
        s.execute("channel.delete", json!({"channel": "Remove"})).unwrap();
        assert_eq!(doc(&s).channels[0].name, "Keep");
        let view = &s.active().unwrap().channel_view;
        assert_eq!(view.target, ChannelTarget::Alpha(0), "the surviving target follows its new index");
        assert!(view.alpha_shown(0));
        assert_eq!(view.visible_colors(3), 0, "keep the channel-only view");

        s.execute("image.adjustments.invert", json!({})).unwrap();
        assert_eq!(chan(&s, 0, 5, 5), 0.0, "implicit pixel edits still target Keep");
        assert_eq!(px(&s, 5, 5), layer_before, "the layer must not be edited instead");
        assert!(s.undo());
        assert_eq!(chan(&s, 0, 5, 5), 1.0);
        assert_eq!(px(&s, 5, 5), layer_before);
        assert!(s.redo());
        assert_eq!(chan(&s, 0, 5, 5), 0.0);
        assert_eq!(px(&s, 5, 5), layer_before);
    }
}

#[test]
fn deleting_a_channel_remaps_all_surviving_eyes_and_targets() {
    for target_index in 0..3 {
        let mut s = session();
        for name in ["First", "Middle", "Last"] {
            s.execute("channel.new", json!({"name": name})).unwrap();
        }
        s.execute("channel.target", json!({"channel": target_index})).unwrap();
        for (channel, visible) in [false, false, true].into_iter().enumerate() {
            s.execute("channel.setVisible", json!({"channel": channel, "visible": visible})).unwrap();
        }
        s.execute("channel.delete", json!({"channel": "Middle"})).unwrap();
        let view = &s.active().unwrap().channel_view;
        let expected = match target_index {
            0 => ChannelTarget::Alpha(0),
            1 => ChannelTarget::Composite,
            _ => ChannelTarget::Alpha(1),
        };
        assert_eq!(view.target, expected, "old target {target_index}");
        assert!(!view.alpha_shown(0));
        assert!(view.alpha_shown(1), "Last keeps its eye when Middle is removed");
    }
}

#[test]
fn targeting_the_composite_hides_the_alpha_overlay() {
    for (cmd, params) in [("channel.target", json!({"channel": "composite"})), ("channel.target.composite", json!({}))] {
        let mut s = session();
        s.execute("channel.new", json!({})).unwrap();
        assert!(s.active().unwrap().channel_view.alpha_shown(0));
        s.execute(cmd, params).unwrap();
        let st = s.active().unwrap();
        assert_eq!(st.channel_view.visible_colors(3), 3, "{cmd}");
        assert!(!st.channel_view.alpha_shown(0), "{cmd}: the alpha eye turns off");
        assert!(st.channel_view.is_plain(&st.doc), "{cmd}: no overlay left on the image (#4538)");
    }
}

#[test]
fn every_colour_channel_can_hide_while_alpha_stays() {
    let mut s = session();
    s.execute("channel.new", json!({"fill": "white", "name": "Alpha"})).unwrap();
    // A new channel is shown alone. Bring RGB back (the overlay), then turn the RGB eye off.
    s.execute("channel.setVisible", json!({"channel": "composite", "visible": true})).unwrap();
    assert!(s.active().unwrap().channel_view.alpha_shown(0));
    assert_eq!(s.active().unwrap().channel_view.visible_colors(3), 3);
    s.execute("channel.setVisible", json!({"channel": "composite", "visible": false})).unwrap();
    let st = s.active().unwrap();
    assert_eq!(st.channel_view.visible_colors(3), 0, "the RGB eye can turn R, G and B off together");
    assert!(st.channel_view.alpha_shown(0), "Alpha stays on");
    s.execute("channel.setVisible", json!({"channel": "composite", "visible": true})).unwrap();
    for name in ["red", "green", "blue"] {
        s.execute("channel.setVisible", json!({"channel": name, "visible": false})).unwrap();
    }
    let st = s.active().unwrap();
    assert_eq!(st.channel_view.visible_colors(3), 0, "R, G and B can each be turned off");
    assert!(st.channel_view.alpha_shown(0));
}

#[test]
fn shortcut_slots_target_channels() {
    let mut s = session();
    s.execute("channel.new", json!({})).unwrap();
    s.execute("channel.target.slot3", json!({})).unwrap();
    assert_eq!(s.active().unwrap().channel_view.target, ChannelTarget::Color(0));
    s.execute("channel.target.slot6", json!({})).unwrap();
    assert_eq!(s.active().unwrap().channel_view.target, ChannelTarget::Alpha(0));
    assert!(!s.is_enabled("channel.target.slot7"));
    // The reason names the shortcut in the platform's notation (⌘7 on the Mac, Ctrl+7 elsewhere).
    let err = s.execute("channel.target.slot7", json!({})).unwrap_err().to_string();
    assert!(err.contains(if cfg!(target_os = "macos") { "no channel for ⌘7" } else { "no channel for Ctrl+7" }), "{err}");
    s.execute("channel.target.composite", json!({})).unwrap();
    assert_eq!(s.active().unwrap().channel_view.target, ChannelTarget::Composite);
    // Grayscale: ⌘3 is the first alpha channel.
    let mut g = crate::session();
    g.execute("file.new", json!({"width": 4, "height": 4, "mode": "gray"})).unwrap();
    g.execute("channel.new", json!({})).unwrap();
    g.execute("channel.target.slot3", json!({})).unwrap();
    assert_eq!(g.active().unwrap().channel_view.target, ChannelTarget::Alpha(0));
}

/// Layer Mask Display Options: `channel.options` on `"mask"` sets the rubylith's colour and
/// opacity for every mask. They're a preference (kept across restarts, as in Photoshop), not an
/// undo step, and come back in the result.
#[test]
fn layer_mask_display_options() {
    let mut s = session();
    let o = || crate::prefs::LayerMaskOverlay::default();
    assert_eq!(s.prefs().layer_mask_overlay, o());
    assert_eq!((o().rgb(), o().alpha()), ([1.0, 0.0, 0.0], 0.5));
    let hist = s.active().unwrap().history.entries().len();
    let r = s.execute("channel.options", json!({"channel": "mask", "color": "#00ff00", "opacity": 30})).unwrap();
    assert_eq!(r["layerMaskOverlay"], json!({"color": "#00ff00", "opacity": 30.0}));
    assert_eq!(s.execute("prefs.get", json!({"path": "layerMaskOverlay"})).unwrap(), json!({"color": "#00ff00", "opacity": 30.0}));
    assert_eq!(s.active().unwrap().history.entries().len(), hist, "not an undo step");
    // Just one of them leaves the other; no fields reads them back; out of range clamps.
    s.execute("channel.options", json!({"channel": "mask", "opacity": 250})).unwrap();
    let r = s.execute("channel.options", json!({"channel": "layerMask"})).unwrap();
    assert_eq!(r["layerMaskOverlay"], json!({"color": "#00ff00", "opacity": 100.0}));
    // A layer mask has no name, Color Indicates or solidity here.
    for bad in [json!({"name": "x"}), json!({"indicates": "selected"}), json!({"indicates": "spot"}), json!({"solidity": 20})] {
        let mut p = bad.clone();
        p["channel"] = json!("mask");
        assert!(s.execute("channel.options", p).is_err(), "{bad}");
    }
    assert_eq!(s.prefs().layer_mask_overlay.opacity, 100.0, "a refused call changes nothing");
    // prefs.set validates them like other preferences; prefs.reset restores red at 50 %.
    assert!(s.execute("prefs.set", json!({"path": "layerMaskOverlay.color", "value": "green"})).is_err());
    assert!(s.execute("prefs.set", json!({"path": "layerMaskOverlay.opacity", "value": 101})).is_err());
    s.execute("prefs.reset", json!({"path": "layerMaskOverlay"})).unwrap();
    assert_eq!(s.prefs().layer_mask_overlay, o());
    // A hand-edited settings file can't break the view.
    let odd = crate::prefs::LayerMaskOverlay { color: "nope".into(), opacity: f32::NAN };
    assert_eq!((odd.rgb(), odd.alpha()), ([1.0, 0.0, 0.0], 0.5));
}

#[test]
fn quick_mask_round_trip_keeps_select_all() {
    // #2743 case 2: a full selection comes back full, in either mode.
    for depth in [8, 16] {
        for indicates in ["masked", "selected"] {
            let mut s = session_depth(depth);
            s.execute("channel.options", json!({"channel": "quickMask", "indicates": indicates})).unwrap();
            s.execute("select.all", json!({})).unwrap();
            s.execute("select.editInQuickMaskMode", json!({})).unwrap();
            s.execute("select.editInQuickMaskMode", json!({})).unwrap();
            assert!(doc(&s).selection.is_some(), "depth {depth} {indicates}: Select All survives");
            assert_eq!((sel_at(&s, 0, 0), sel_at(&s, 39, 19)), (1.0, 1.0), "depth {depth} {indicates}");
            // Switching the mode in between doesn't change what is selected.
            s.execute("select.editInQuickMaskMode", json!({})).unwrap();
            let other = if indicates == "masked" { "selected" } else { "masked" };
            s.execute("channel.options", json!({"channel": "quickMask", "indicates": other})).unwrap();
            s.execute("select.editInQuickMaskMode", json!({})).unwrap();
            assert_eq!((sel_at(&s, 0, 0), sel_at(&s, 39, 19)), (1.0, 1.0), "depth {depth} {indicates}→{other}");
        }
    }
    // A no-selection entry followed by Select All entry: the second one isn't "no selection".
    let mut s = session();
    s.execute("select.editInQuickMaskMode", json!({})).unwrap();
    s.execute("select.editInQuickMaskMode", json!({})).unwrap();
    s.execute("select.all", json!({})).unwrap();
    s.execute("select.editInQuickMaskMode", json!({})).unwrap();
    s.execute("select.editInQuickMaskMode", json!({})).unwrap();
    assert_eq!(sel_at(&s, 20, 10), 1.0);
}

#[test]
fn quick_mask_odd_states_dont_panic() {
    let mut s = crate::session();
    assert!(s.execute("select.editInQuickMaskMode", json!({})).is_err(), "no document");
    let _ = s.execute("channel.options", json!({"channel": "quickMask", "indicates": "selected"}));
    let mut s = session();
    s.execute("select.editInQuickMaskMode", json!({})).unwrap();
    s.execute("select.all", json!({})).unwrap();
    s.execute("select.deselect", json!({})).unwrap();
    s.execute("channel.options", json!({"channel": "quickMask", "indicates": "selected"})).unwrap();
    s.undo();
    s.undo();
    s.execute("select.editInQuickMaskMode", json!({})).unwrap();
}

#[test]
fn channel_options_and_spot_channels() {
    let mut s = session();
    rect(&mut s, 0, 0, 10, 10, "replace");
    s.execute("channel.new", json!({"fill": "selection"})).unwrap();
    s.execute("channel.options", json!({"channel": 0, "name": "Opt", "color": "#00ff00", "opacity": 25, "indicates": "selected"})).unwrap();
    let c = &doc(&s).channels[0];
    assert_eq!((c.name.as_str(), c.color, c.indicates), ("Opt", Color::rgb(0.0, 1.0, 0.0), ColorIndicates::SelectedAreas));
    assert!((c.opacity - 0.25).abs() < 1e-6);
    assert_eq!(c.overlay_coverage(1.0), 1.0);
    s.execute("channel.options", json!({"channel": 0, "indicates": "spot", "solidity": 40})).unwrap();
    assert_eq!(doc(&s).channels[0].spot.map(|x| x.1), Some(0.4));
    let r = s.execute("channel.newSpot", json!({"color": "#ff00ff", "solidity": 100})).unwrap();
    let i = r["channel"].as_u64().unwrap() as usize;
    assert_eq!(doc(&s).channels[i].name, "Spot Color 1");
    assert_eq!(chan(&s, i, 5, 5), 1.0, "from the selection");
    // Merge spot: flattens and prints the ink (solid magenta) into the image.
    s.execute("channel.mergeSpot", json!({"channel": i})).unwrap();
    let d = doc(&s);
    assert_eq!(d.layers.len(), 1);
    assert_eq!(d.channels.len(), 1);
    let p = px(&s, 5, 5);
    assert!((p[0] - 1.0).abs() < 0.01 && p[1] < 0.01 && (p[2] - 1.0).abs() < 0.01, "{p:?}");
    assert_eq!(px(&s, 20, 15)[..3], [1.0, 1.0, 1.0]);
}

#[test]
fn apply_image_of_a_cmyk_composite_onto_rgb_keeps_black() {
    // #5787: Black alone (no C, M or Y) applied from a CMYK document onto RGB stays black, and
    // the CMYK white stays white (the merged image goes through RGB, so a few levels of drift).
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 40, "height": 20, "mode": "cmyk", "background": "white"})).unwrap();
    {
        let d = s.active_mut().unwrap();
        let id = d.active_layer.unwrap();
        let surf = std::sync::Arc::make_mut(d.doc_mut()).layer_mut(id).unwrap().surface_mut().unwrap();
        let n = surf.format().channels();
        let mut k = vec![0.0; 20 * 20 * n];
        k.chunks_exact_mut(n).for_each(|p| p[3] = 1.0);
        surf.write_region(Rect::new(0, 0, 20, 20), &k);
    }
    s.execute("file.new", json!({"width": 40, "height": 20, "background": "white"})).unwrap();
    s.execute("image.applyImage", json!({"source": {"document": 0}, "blending": "normal"})).unwrap();
    let (black, white) = (px(&s, 5, 5), px(&s, 30, 5));
    assert!(black[..3].iter().all(|&v| v < 0.05), "{black:?}");
    assert!(white[..3].iter().all(|&v| v > 0.95), "{white:?}");
}

#[test]
fn apply_image_of_a_cmyk_composite_onto_an_alpha_channel_takes_its_luminosity() {
    // #5787: a CMYK composite reaches a channel as its luminosity, as Calculations reads it, so
    // Black alone stays dark and white stays white.
    for depth in [8, 16] {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 40, "height": 20, "mode": "cmyk", "depth": depth, "background": "white"})).unwrap();
        {
            let d = s.active_mut().unwrap();
            let id = d.active_layer.unwrap();
            let surf = std::sync::Arc::make_mut(d.doc_mut()).layer_mut(id).unwrap().surface_mut().unwrap();
            let n = surf.format().channels();
            let mut k = vec![1.0; 20 * 20 * n];
            k.chunks_exact_mut(n).for_each(|p| p[..3].fill(0.0));
            surf.write_region(Rect::new(0, 0, 20, 20), &k);
        }
        let a = s.execute("channel.new", json!({})).unwrap()["channel"].as_u64().unwrap() as usize;
        s.execute("image.applyImage", json!({"blending": "normal", "target": {"channel": a}})).unwrap();
        let b = s.execute("image.calculations", json!({"source1": {}, "source2": {}, "blending": "normal"})).unwrap()["channel"].as_u64().unwrap() as usize;
        let (black, white) = (chan(&s, a, 5, 5), chan(&s, a, 30, 5));
        assert!(black < 0.25 && (white - 1.0).abs() < 1e-3, "depth {depth}: black {black}, white {white}");
        assert!((black - chan(&s, b, 5, 5)).abs() < 1e-3, "depth {depth}: as Calculations reads it");
        // A targeted layer mask is a grayscale target too: it takes the same luminosity.
        s.execute("layer.new.layer", json!({})).unwrap();
        s.execute("layer.layerMask.revealAll", json!({})).unwrap();
        s.execute("channel.target", json!({"channel": "mask"})).unwrap();
        s.execute("image.applyImage", json!({"blending": "normal"})).unwrap();
        let d = s.active().unwrap();
        let m = &d.doc.layer(d.active_layer.unwrap()).unwrap().mask.as_ref().unwrap().surface;
        let (mb, mw) = (m.sample_channel(5, 5, 0), m.sample_channel(30, 5, 0));
        assert!((mb - black).abs() < 1e-3 && (mw - 1.0).abs() < 1e-3, "depth {depth}: mask black {mb}, white {mw}");
    }
}

#[test]
fn calculations_results() {
    let mut s = session();
    rect(&mut s, 0, 0, 20, 20, "replace");
    s.execute("select.saveSelection", json!({})).unwrap();
    rect(&mut s, 10, 0, 20, 20, "replace");
    s.execute("select.saveSelection", json!({})).unwrap();
    s.execute("select.deselect", json!({})).unwrap();
    // Multiply = intersection of the two masks.
    let r = s.execute("image.calculations", json!({"source1": {"channel": 0}, "source2": {"channel": 1}, "blending": "multiply", "name": "X"})).unwrap();
    let i = r["channel"].as_u64().unwrap() as usize;
    assert_eq!(doc(&s).channels[i].name, "X");
    assert_eq!((chan(&s, i, 5, 5), chan(&s, i, 15, 5), chan(&s, i, 25, 5)), (0.0, 1.0, 0.0));
    // Screen = union, at 50% opacity; source 1 inverted.
    s.execute(
        "image.calculations",
        json!({"source1": {"channel": 0, "invert": true}, "source2": {"channel": 1}, "blending": "difference", "result": "selection"}),
    )
    .unwrap();
    // |s2 - (1 - s1)|: x=5: |0-0|=0, x=15: |1-0|=1, x=35: |0-1|=1
    assert_eq!((sel_at(&s, 5, 5), sel_at(&s, 15, 5), sel_at(&s, 35, 5)), (0.0, 1.0, 1.0));
    let r = s
        .execute(
            "image.calculations",
            json!({"source1": {"channel": "composite"}, "source2": {"channel": 1}, "blending": "normal", "opacity": 50, "result": "newDocument"}),
        )
        .unwrap();
    assert_eq!(r["document"], 1);
    let d = doc(&s);
    assert_eq!(d.mode, ColorMode::Grayscale);
    let v = d.layers[0].surface().unwrap().pixel(5, 5)[0];
    assert!((v - 0.5).abs() < 0.01, "{v}");
    s.set_active(0);
    assert!(s.execute("image.calculations", json!({"source1": {"channel": 0}, "source2": {"channel": 1}, "result": "x"})).is_err());
}

#[test]
fn duplicate_to_other_document() {
    let mut s = session();
    rect(&mut s, 0, 0, 5, 5, "replace");
    s.execute("select.saveSelection", json!({"name": "S"})).unwrap();
    s.execute("file.new", json!({"width": 40, "height": 20, "depth": 16})).unwrap();
    s.set_active(0);
    s.execute("channel.duplicate", json!({"channel": "S", "document": 1, "name": "S2"})).unwrap();
    let d1 = &s.documents()[1].doc;
    assert_eq!(d1.channels[0].name, "S2");
    assert_eq!(d1.channels[0].surface.format().sample, SampleType::U16);
    assert_eq!(d1.channels[0].surface.sample_channel(2, 2, 0), 1.0);
    let r = s.execute("channel.duplicate", json!({"channel": 0, "document": "new"})).unwrap();
    assert_eq!(s.documents()[r["document"].as_u64().unwrap() as usize].doc.mode, ColorMode::Grayscale);
}

#[test]
fn image_size_and_rotate_carry_channels_and_quick_mask() {
    let mut s = session();
    rect(&mut s, 0, 0, 10, 20, "replace");
    s.execute("select.saveSelection", json!({})).unwrap();
    s.execute("select.editInQuickMaskMode", json!({})).unwrap();
    s.execute("image.imageRotation.180", json!({})).unwrap();
    s.execute("image.mode.bits16", json!({})).unwrap();
    let d = doc(&s);
    assert_eq!(d.channels[0].surface.format().sample, SampleType::U16);
    assert_eq!(d.quick_mask.as_ref().unwrap().surface.format().sample, SampleType::U16);
}

#[test]
fn apply_image_rejects_an_unknown_key_and_preserves_both_source_forms() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 40, "height": 20, "background": "white"})).unwrap();
    s.edit("Paint source", |doc, active| {
        let surface = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
        let red = photocraft_raster::from_rgba(&surface.format(), [1.0, 0.0, 0.0, 1.0]);
        surface.fill_rect(photocraft_geom::Rect::new(0, 0, 20, 20), &red);
        Ok(())
    })
    .unwrap();
    s.execute("file.new", json!({"width": 40, "height": 20, "background": "black"})).unwrap();

    let cmd = "image.applyImage";
    let before = s.active().unwrap().doc.clone();
    let history = s.active().unwrap().history.past_len();
    let err = s.execute(cmd, json!({"sourceDocument": 0, "blending": "normal", "opactiy": 0})).unwrap_err();
    assert!(err.to_string().contains("unknown parameter `opactiy`"));
    assert!(std::sync::Arc::ptr_eq(&before, &s.active().unwrap().doc));
    assert_eq!(s.active().unwrap().history.past_len(), history);

    let nested = json!({
        "source": {"document": 0, "layer": "merged", "channel": "composite", "invert": false},
        "mask": {"document": 0, "layer": "merged", "channel": "green", "invert": false},
        "blending": "normal"
    });
    let flat = json!({
        "sourceDocument": 0, "sourceLayer": "merged", "sourceChannel": "composite", "sourceInvert": false,
        "maskDocument": 0, "maskLayer": "merged", "maskChannel": "green", "maskInvert": false,
        "blending": "normal"
    });
    s.execute(cmd, nested).unwrap();
    let masked = px(&s, 10, 10);
    let revealed = px(&s, 30, 10);
    assert_eq!(&masked[..3], &[0.0, 0.0, 0.0]);
    assert_eq!(&revealed[..3], &[1.0, 1.0, 1.0]);
    s.undo();
    s.execute(cmd, flat).unwrap();
    assert_eq!((px(&s, 10, 10), px(&s, 30, 10)), (masked, revealed));
}

#[test]
fn apply_image_and_calculations_fail_gracefully_never_panic() {
    // Rule 9: adversarial params must return Err, not panic (guards the empty-source `src[0]` /
    // `.remove(0)` paths in apply_image/calculations).
    let mut s = session();
    for p in [
        json!({}),
        json!({"source": {"channel": 999}}),
        json!({"source": {"channel": "nope"}}),
        json!({"source": {"document": 999}}),
        json!({"blending": "bogus", "opacity": -50}),
    ] {
        // Must return a Result (Ok or Err) without panicking.
        let _ = s.execute("image.applyImage", p.clone());
        let _ = s.execute("image.calculations", p);
    }
    // A well-formed self-apply still works.
    assert!(s.execute("image.applyImage", json!({"source": {"channel": "composite"}})).is_ok());
}

#[test]
fn channel_target_layer_mask_and_vector_mask() {
    let mut s = session();
    // Initially the layer has no mask: targeting mask or vectorMask fails.
    let err_mask = s.execute("channel.target", json!({"channel": "mask"})).unwrap_err().to_string();
    assert!(err_mask.contains("no layer mask"), "{err_mask}");
    let err_vec = s.execute("channel.target", json!({"channel": "vectorMask"})).unwrap_err().to_string();
    assert!(err_vec.contains("no vector mask"), "{err_vec}");

    // Add a layer mask.
    s.execute("layer.layerMask.revealAll", json!({})).unwrap();
    // Target the mask explicitly via channel.target.
    let j = s.execute("channel.target", json!({"channel": "mask"})).unwrap();
    assert_eq!(j["target"]["kind"], "layerMask");
    assert_eq!(s.active().unwrap().channel_view.target, ChannelTarget::LayerMask);
    assert!(s.tools.mask_targeted);

    // Commands that follow target (invert, paint) edit the mask without explicit target.
    s.execute("image.adjustments.invert", json!({})).unwrap();
    let l_id = s.active().unwrap().active_layer.unwrap();
    let mask_sf = &s.active().unwrap().doc.layer(l_id).unwrap().mask.as_ref().unwrap().surface;
    assert_eq!(mask_sf.pixel(10, 10)[0], 0.0, "inverted mask is black");

    // Target composite again.
    let j2 = s.execute("channel.target", json!({"channel": "composite"})).unwrap();
    assert_eq!(j2["target"]["kind"], "composite");
    assert_eq!(s.active().unwrap().channel_view.target, ChannelTarget::Composite);
    assert!(!s.tools.mask_targeted);

    // Issue #2458 repro: new adjustment layer then channel.target {"channel": "mask"}
    s.execute("layer.newAdjustmentLayer.curves", json!({})).unwrap();
    let j_adj = s.execute("channel.target", json!({"channel": "mask"})).unwrap();
    assert_eq!(j_adj["target"]["kind"], "layerMask");
    assert_eq!(s.active().unwrap().channel_view.target, ChannelTarget::LayerMask);

    // Vector mask targeting.
    s.execute("layer.new.layer", json!({})).unwrap();
    s.execute("layer.vectorMask.revealAll", json!({})).unwrap();
    let j_vec = s.execute("channel.target", json!({"channel": "vectorMask"})).unwrap();
    assert_eq!(j_vec["target"]["kind"], "vectorMask");
    assert_eq!(s.active().unwrap().channel_view.target, ChannelTarget::VectorMask);
}

#[test]
fn clear_with_an_alpha_channel_or_quick_mask_targeted_fills_it_not_the_layer() {
    let mut s = session_depth(16);
    let layer = px(&s, 5, 5);
    s.tools.background = [0.0, 0.0, 0.0, 1.0];
    // A white Alpha 1, targeted.
    s.execute("channel.new", json!({"fill": "white"})).unwrap();
    rect(&mut s, 2, 2, 10, 10, "replace");
    s.execute("edit.clear", json!({})).unwrap();
    // The selected part of the channel takes the background colour; the layer stays.
    assert_eq!(chan(&s, 0, 5, 5), 0.0);
    assert_eq!(chan(&s, 0, 15, 5), 1.0, "outside the selection");
    assert_eq!(px(&s, 5, 5), layer, "the layer is untouched");
    s.undo();
    assert_eq!(chan(&s, 0, 5, 5), 1.0, "one undoable step");
    // In Quick Mask mode Delete fills the mask (black = masked), not the layer.
    s.execute("channel.target", json!({"channel": "composite"})).unwrap();
    s.execute("select.editInQuickMaskMode", json!({"on": true})).unwrap();
    s.execute("edit.clear", json!({})).unwrap();
    let q = doc(&s).quick_mask.as_ref().unwrap().surface.sample_channel(5, 5, 0);
    assert_eq!(q, 0.0);
    assert_eq!(px(&s, 5, 5), layer, "the layer is untouched in Quick Mask mode");
}

#[test]
fn command_backslash_targets_the_layer_mask_and_command_2_the_composite() {
    let mut s = session();
    s.execute("layer.new.layer", json!({})).unwrap();
    assert!(!s.is_enabled("channel.target.layerMask"), "no mask yet");
    assert!(s.execute("channel.target.layerMask", json!({})).is_err());
    s.execute("layer.layerMask.revealAll", json!({})).unwrap();
    s.execute("channel.target.composite", json!({})).unwrap();
    assert_eq!(crate::commands::find("channel.target.layerMask").and_then(|c| c.shortcut), Some("Cmd+\\"));
    s.execute("channel.target.layerMask", json!({})).unwrap();
    assert_eq!(s.active().unwrap().channel_view.target, ChannelTarget::LayerMask);
    s.execute("channel.target.composite", json!({})).unwrap();
    assert_eq!(s.active().unwrap().channel_view.target, ChannelTarget::Composite);
}

#[test]
fn thumbnail_selection_shape_without_pixel_cache_uses_its_transparency() {
    for depth in [8, 16, 32] {
        let mut s = crate::session();
        s.execute("file.new", json!({"width":100,"height":80,"depth":depth,"background":"transparent"})).unwrap();
        let id = s.execute("shape.create", json!({"kind":"rect","rect":[20,10,40,30],"fill":"#cc3333"})).unwrap()["layer"].as_u64().unwrap();
        s.edit("Drop render cache", |doc, _| {
            let l = doc.layer_mut(photocraft_doc::LayerId(id)).unwrap();
            if let LayerContent::Shape(shape) = &mut l.content {
                shape.cache = None;
            }
            l.visible = false;
            l.opacity = 0.25;
            Ok(())
        })
        .unwrap();
        s.execute("select.loadSelection", json!({"channel":"transparency","layer":id})).unwrap();
        assert!(sel_at(&s, 30, 20) > 0.99);
        assert!(sel_at(&s, 0, 0) < 0.01, "shape transparency must not select the whole canvas at depth {depth}");
        let b = s.active().unwrap().doc.selection.as_ref().unwrap().content_bounds();
        assert_eq!((b.x0, b.y0, b.width(), b.height()), (20, 10, 40, 30));
    }
}

/// #5335: a single targeted channel is the only Curves popup entry, named as in the Channels panel.
#[test]
fn isolated_curve_channel_matches_the_channels_panel() {
    let mut s = session();
    assert!(isolated_curve_channel(s.active().unwrap()).is_none(), "composite lists every colour channel");
    s.execute("channel.target", json!({"channel": {"color": 1}})).unwrap();
    let green = isolated_curve_channel(s.active().unwrap()).expect("green");
    assert_eq!((green.name.as_str(), green.key, green.tint), ("Green", "green", true));
    assert!(green.translate && green.gray.is_none(), "built-in colour labels follow the language");

    s.execute("layer.layerMask.revealAll", json!({})).unwrap();
    s.execute("channel.target", json!({"channel": "mask"})).unwrap();
    let mask = isolated_curve_channel(s.active().unwrap()).expect("mask");
    assert_eq!(mask.key, "");
    assert!(!mask.tint);
    assert_eq!(mask.name, format!("{} Mask", doc(&s).layer(s.active().unwrap().active_layer.unwrap()).unwrap().name));

    s.execute("channel.new", json!({"name": "Green", "fill": "white"})).unwrap();
    s.execute("channel.target", json!({"channel": 0})).unwrap();
    let alpha = isolated_curve_channel(s.active().unwrap()).expect("alpha");
    assert_eq!((alpha.name.as_str(), alpha.key, alpha.tint), ("Green", "", false));
    assert!(!alpha.translate, "a custom channel name stays exactly as entered");
    assert_eq!(alpha.gray, Some(GraySurface::Alpha(0)));

    let mut qm = session();
    qm.execute("select.editInQuickMaskMode", json!({"on": true})).unwrap();
    let row = isolated_curve_channel(qm.active().unwrap()).expect("quick mask");
    assert_eq!((row.name.as_str(), row.tint), ("Quick Mask", false));
    assert_eq!(row.gray, Some(GraySurface::QuickMask));
}

/// #5335: selecting the mask in the Layers panel gives the same isolated Curves channel as
/// selecting it in the Channels panel; the Quick Mask keeps priority.
#[test]
fn layers_panel_mask_target_isolates_the_curve_channel() {
    let mut s = session();
    assert!(isolated_curve_channel_for(s.active().unwrap(), true).is_none(), "a layer without a mask is not targeted");
    s.execute("layer.layerMask.revealAll", json!({})).unwrap();
    s.execute("channel.target", json!({"channel": "mask"})).unwrap();
    let by_panel = isolated_curve_channel(s.active().unwrap()).expect("mask targeted from the Channels panel");
    s.execute("channel.target", json!({"channel": "composite"})).unwrap();
    let by_layers = isolated_curve_channel_for(s.active().unwrap(), true).expect("mask targeted from the Layers panel");
    assert_eq!(by_panel, by_layers, "both ways of selecting the mask give the same dropdown");
    s.execute("select.editInQuickMaskMode", json!({"on": true})).unwrap();
    let row = isolated_curve_channel_for(s.active().unwrap(), true).expect("quick mask wins");
    assert_eq!((row.name.as_str(), row.gray), ("Quick Mask", Some(GraySurface::QuickMask)));
}

/// An opened RGB or CMYK document shows its spot channels (they print over the composite) and
/// hides its alpha channels; a Multichannel document's inks are its composite, so their eyes stay off.
#[test]
fn opened_documents_show_their_spot_channels() {
    use photocraft_color::{Color, ColorMode, PixelFormat};
    for mode in [ColorMode::Rgb, ColorMode::Cmyk, ColorMode::Multichannel] {
        let mut d = Document::new("spots", photocraft_doc::Size::new(4, 4), mode, SampleType::U8);
        let fmt = PixelFormat::new(ColorMode::Grayscale, SampleType::U8, false);
        d.channels.push(AlphaChannel::new("Alpha 1", photocraft_raster::Surface::new(fmt)));
        d.channels.push(AlphaChannel { spot: Some((Color::rgb(0.0, 0.6, 0.65), 0.0)), ..AlphaChannel::new("teal", photocraft_raster::Surface::new(fmt)) });
        let mut s = crate::session();
        s.open_document(d, None);
        let v = &s.active().unwrap().channel_view;
        let spot_on = mode != ColorMode::Multichannel;
        assert_eq!((v.alpha_shown(0), v.alpha_shown(1)), (false, spot_on), "{mode:?}");
        assert_eq!(v.visible_colors(color_count(&s.active().unwrap().doc)), color_count(&s.active().unwrap().doc), "{mode:?}: the composite stays on");
    }
}

/// Merge Channels is offered from three grayscale documents of one size, the fewest a mode
/// (RGB or Lab) merges; two never merge (#11451).
#[test]
fn merge_channels_waits_for_three_grayscale_documents() {
    let mut s = crate::session();
    for _ in 0..2 {
        s.execute("file.new", json!({"width": 8, "height": 8, "mode": "grayscale"})).unwrap();
    }
    s.execute("file.new", json!({"width": 9, "height": 8, "mode": "grayscale"})).unwrap();
    s.set_active(0);
    let why = s.disabled_reason("channel.merge").expect("two of one size are not enough");
    assert!(why.contains("three"), "{why}");
    s.execute("file.new", json!({"width": 8, "height": 8, "mode": "grayscale"})).unwrap();
    assert!(s.is_enabled("channel.merge"));
    s.execute("channel.merge", json!({"mode": "lab"})).unwrap();
    assert_eq!(s.documents().len(), 2, "the three of one size merged; the other is left");
}

#[test]
fn loading_a_layers_transparency_reads_only_its_tiles_with_the_same_result() {
    // A layer's own transparency is read from its tiles alone (`transparency_band`); the
    // selection must match the full-canvas path (`planes` + `combine_scaled`) for the same source.
    let cmd = "select.loadSelection";
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 600, "height": 300, "background": "transparent"})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    let id = s.active().unwrap().active_layer.unwrap();
    s.edit("paint", |doc, _| {
        let surf = doc.layer_mut(id).unwrap().surface_mut().unwrap();
        surf.fill_rect(photocraft_geom::Rect::new(10, 10, 50, 30), &[1.0, 0.0, 0.0, 0.5]);
        surf.fill_rect(photocraft_geom::Rect::new(300, 100, 420, 250), &[0.0, 1.0, 0.0, 1.0]);
        Ok(())
    })
    .unwrap();
    let modes = [("new", SelectionMode::Replace), ("add", SelectionMode::Add), ("subtract", SelectionMode::Subtract), ("intersect", SelectionMode::Intersect)];
    for (op, mode) in modes {
        if op != "new" {
            rect(&mut s, 20, 15, 400, 200, "new");
        }
        let p = json!({"channel": "transparency", "layer": id.0, "operation": op});
        let (old, area) = (doc(&s).selection.clone(), doc(&s).bounds());
        let src = super::refs::resolve_source(&s, &p, cmd, true).unwrap();
        assert!(src.transparency_band(&|| false).is_some(), "{op}: a layer's own transparency takes the band path");
        let plane = src.planes(cmd).unwrap().into_iter().next().unwrap();
        let expected = sel::combine_scaled(old.as_ref(), &plane, area, mode);
        s.execute(cmd, p).unwrap();
        for y in (0..300).step_by(7) {
            for x in (0..600).step_by(7) {
                let want = expected.as_ref().map_or(0.0, |m| m.sample_channel(x, y, 0));
                let got = sel_at(&s, x, y);
                assert!((want - got).abs() < 1e-4, "{op}: ({x}, {y}): {got} vs {want}");
            }
        }
    }
}

#[test]
fn adding_to_a_selection_past_the_canvas_edge_matches_the_full_canvas_path() {
    // The band path keeps the old selection outside the band; the full-canvas path keeps only
    // the canvas. A selection a transform moved past the edge must come out the same either way.
    let cmd = "select.loadSelection";
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 600, "height": 300, "background": "transparent"})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    let id = s.active().unwrap().active_layer.unwrap();
    s.edit("paint", |doc, _| {
        doc.layer_mut(id).unwrap().surface_mut().unwrap().fill_rect(Rect::new(300, 100, 420, 250), &[0.0, 1.0, 0.0, 1.0]);
        Ok(())
    })
    .unwrap();
    for (op, mode) in [("add", SelectionMode::Add), ("subtract", SelectionMode::Subtract)] {
        s.edit("off-canvas selection", |doc, _| {
            let mut m = Surface::new(PixelFormat::GRAY8);
            m.fill_rect(Rect::new(-700, -400, 350, 150), &[1.0]);
            doc.selection = Some(m);
            Ok(())
        })
        .unwrap();
        let p = json!({"channel": "transparency", "layer": id.0, "operation": op});
        let (old, area) = (doc(&s).selection.clone(), doc(&s).bounds());
        let src = super::refs::resolve_source(&s, &p, cmd, true).unwrap();
        let plane = src.planes(cmd).unwrap().into_iter().next().unwrap();
        let expected = sel::combine_scaled(old.as_ref(), &plane, area, mode);
        s.execute(cmd, p).unwrap();
        let got = doc(&s).selection.clone();
        let bounds = |m: &Option<Surface>| m.as_ref().map_or(Rect::EMPTY, Surface::content_bounds);
        assert_eq!(bounds(&got), bounds(&expected), "{op}: the same extent as the full-canvas path");
        for (x, y) in [(10, 10), (340, 140), (360, 120), (400, 200)] {
            let at = |m: &Option<Surface>| m.as_ref().map_or(0.0, |m| m.sample_channel(x, y, 0));
            assert!((at(&got) - at(&expected)).abs() < 1e-4, "{op}: ({x}, {y})");
        }
    }
}
