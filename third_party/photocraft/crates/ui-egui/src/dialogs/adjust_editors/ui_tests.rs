//! UI tests for the adjustment editors: the whole app (eframe harness, CPU canvas) with an
//! adjustment layer on a new document, edited through the Properties panel with real pointer and
//! key input (issue #12: "add an adjustment layer to a new document, edit it, crash"). The
//! editors' own gestures are the framework's tests; these cover what the app wires around them.

use craft::behavior::dock::Action;
use craft::color_ui::ui::{ColorPickerDialog, PickedColor};
use craft::theme::Srgba;
use egui::accesskit::{Role, Toggled};
use egui::{Pos2, Rect, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_doc::{Adjustment, LayerContent, LayerId};
use serde_json::json;

use crate::PhotocraftApp;

#[path = "history_merge_tests.rs"]
mod history_merge_tests;
#[path = "vibrance_use_legacy_ui_tests.rs"]
mod vibrance_use_legacy_ui_tests;
#[path = "vibrance_white_balance_ui_tests.rs"]
mod vibrance_white_balance_ui_tests;

const ALL_KINDS: [&str; 16] = [
    "brightnessContrast",
    "levels",
    "curves",
    "exposure",
    "vibrance",
    "hueSaturation",
    "colorBalance",
    "blackWhite",
    "photoFilter",
    "channelMixer",
    "invert",
    "posterize",
    "threshold",
    "gradientMap",
    "selectiveColor",
    "colorLookup",
];

/// Kinds whose Properties editor has a slider the first drag of `every_adjustment_layer_edits_through_properties` moves.
const SLIDER_KINDS: [&str; 11] = [
    "brightnessContrast",
    "exposure",
    "vibrance",
    "hueSaturation",
    "colorBalance",
    "blackWhite",
    "photoFilter",
    "channelMixer",
    "posterize",
    "threshold",
    "selectiveColor",
];

fn app_harness(kind: &str, mode: &str, depth: u32) -> Harness<'static, Box<PhotocraftApp>> {
    app_harness_with(kind, mode, depth, 1.0 / 60.0, crate::Services::default())
}

/// [`app_harness`] with the app's `services` (a file source the test scripts).
fn app_harness_with(kind: &str, mode: &str, depth: u32, step_dt: f32, services: crate::Services) -> Harness<'static, Box<PhotocraftApp>> {
    let (kind, mode) = (kind.to_string(), mode.to_string());
    let mut h = Harness::builder().with_size(vec2(1440.0, 900.0)).with_max_steps(64).with_step_dt(step_dt).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut s = photocraft_engine::Session::new();
        s.execute("file.new", json!({"width": 96, "height": 64, "mode": mode, "depth": depth})).unwrap();
        // Two tones so histograms (and Levels' Auto) have something to work with.
        s.execute("select.rect", json!({"x": 0, "y": 0, "width": 48, "height": 64})).unwrap();
        s.execute("edit.fill", json!({"color": "#6a3020"})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();
        s.execute(&format!("layer.newAdjustmentLayer.{kind}"), json!({})).unwrap();
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), s, services);
        // The default Properties group gives way to Layers (#147) and scrolls taller editors;
        // these tests drive every control without scrolling, so they size it like a user would.
        crate::panel_docking::apply(&mut app, vec![Action::resize_group("properties".to_owned(), Some(560.0))]).unwrap();
        app
    });
    // The Color panel above Properties has sliders of its own; these tests drive the Properties editor's.
    let ctx = h.ctx.clone();
    let (request, _) = crate::control::ControlRequest::new("ui.set", json!({"dock": {"collapsed": ["color"]}}));
    crate::control::handle(h.state_mut(), &ctx, &request);
    h.run_steps(8);
    h
}

fn layer(h: &Harness<'_, Box<PhotocraftApp>>) -> (LayerId, Adjustment) {
    let st = h.state().session.active().unwrap();
    let id = st.active_layer.unwrap();
    match &st.doc.layer(id).unwrap().content {
        LayerContent::Adjustment(a) => (id, a.clone()),
        other => panic!("{other:?}"),
    }
}

fn history_len(h: &Harness<'_, Box<PhotocraftApp>>) -> usize {
    h.state().session.active().unwrap().history.past_len()
}

fn drag(h: &mut Harness<'_, Box<PhotocraftApp>>, from: Pos2, to: Pos2) {
    h.hover_at(from);
    h.run_steps(1);
    h.drag_at(from);
    h.run_steps(1);
    // Three moves give the gesture several previews before its one commit, which is what the history check needs.
    for i in 1..=3 {
        h.hover_at(from + (to - from) * (i as f32 / 3.0));
        h.run_steps(1);
    }
    h.drop_at(to);
    h.run_steps(3);
}

fn click(h: &mut Harness<'_, Box<PhotocraftApp>>, at: Pos2) {
    h.hover_at(at);
    h.run_steps(1);
    h.drag_at(at);
    h.run_steps(1);
    h.drop_at(at);
    h.run_steps(3);
}

fn label_rect(h: &Harness<'_, Box<PhotocraftApp>>, text: &str) -> Option<Rect> {
    // The last caption: the Properties header repeats the kind's name above its controls.
    // `get_by_label` hides a caption that names a control, so ask for the label node itself;
    // a checkbox paints its caption as the control, so fall back to the last matching widget.
    h.query_all(egui_kittest::kittest::by().label(text).include_labels())
        .rfind(|n| n.accesskit_node().role() == Role::Label)
        .map(|n| n.rect())
        .or_else(|| h.query_all_by_label(text).last().map(|n| n.rect()))
}

/// The rectangles of the editor's sliders, top to bottom.
fn sliders(h: &Harness<'_, Box<PhotocraftApp>>) -> Vec<Rect> {
    let mut rects: Vec<Rect> = h.query_all_by_role(Role::Slider).map(|n| n.rect()).collect();
    rects.sort_by(|a, b| a.top().total_cmp(&b.top()));
    rects
}

/// Issue #12: every adjustment kind, on a new document at 8/16/32 bits and in RGB, Grayscale,
/// CMYK and Lab, opens its Properties editor and takes an edit through real input without
/// panicking; slider kinds commit exactly one history step per gesture and end the preview with it.
///
/// One test per document setting: the 96 cases in one test ran serially for 100 to 240 s on the
/// loaded Linux gate and hit the 600 s kill when the pod was slower (main runs 46778374176,
/// 47023295213). Split, the settings run in parallel and each fits; every case still runs.
mod every_adjustment_layer_edits_through_properties {
    use super::*;

    macro_rules! settings {
        ($($name:ident: $mode:literal, $depth:literal;)*) => {$(
            #[test]
            fn $name() {
                every_kind_edits_through_properties($mode, $depth);
            }
        )*};
    }

    settings! {
        rgb_8: "rgb", 8;
        rgb_16: "rgb", 16;
        rgb_32: "rgb", 32;
        gray_8: "gray", 8;
        cmyk_8: "cmyk", 8;
        lab_16: "lab", 16;
    }

    fn every_kind_edits_through_properties(mode: &str, depth: u32) {
        // One app per document setting, not one per kind: each kind deletes the previous kind's layer and adds its
        // own over the same two-tone background, so its editor opens on the stack a fresh app had (the Properties
        // session is per layer, `PropertiesAdjust::new`). Every kind still runs in every mode and depth: the
        // composite of each adjustment differs per mode and depth, and no other test runs all of them.
        let mut h = app_harness(ALL_KINDS[0], mode, depth);
        for (i, kind) in ALL_KINDS.into_iter().enumerate() {
            if i > 0 {
                let (previous, _) = layer(&h);
                h.state_mut().run("layer.delete", json!({"layer": previous.0})).unwrap();
                h.state_mut().run(&format!("layer.newAdjustmentLayer.{kind}"), json!({})).unwrap();
                // The Properties panel shows the new layer's editor on the next frame; the second leaves its widgets
                // laid out for the queries below.
                h.run_steps(2);
            }
            assert_eq!(h.state().session.active().unwrap().doc.layers.len(), 2, "{kind} {mode}: the background and this kind's layer");
            let (_, before) = layer(&h);
            let steps = history_len(&h);
            if kind == "channelMixer" && mode == "cmyk" {
                // No framework editor for ink outputs yet (#8047): `cmyk_channel_mixer_is_kept_out_of_the_rgb_editor`.
                let why = crate::adjust_editors::values::CMYK_MIXER_UNAVAILABLE;
                assert!(label_rect(&h, why).is_some(), "{kind} {mode}: the Properties panel says why");
                assert_ne!(h.state().ui.status, why, "{kind} {mode}: not in the status bar");
                continue;
            }
            let slider = sliders(&h).first().copied();
            if SLIDER_KINDS.contains(&kind) {
                let r = slider.unwrap_or_else(|| panic!("{kind} {mode}: no slider in the Properties editor"));
                drag(&mut h, r.center() - vec2(r.width() * 0.2, 0.0), r.center() + vec2(r.width() * 0.2, 0.0));
            } else if kind == "gradientMap" {
                let r = label_rect(&h, "Reverse").unwrap_or_else(|| panic!("{kind} {mode}: Reverse"));
                click(&mut h, r.center());
            }
            h.run_steps(4);
            let (_, after) = layer(&h);
            assert!(h.state().live_adjust.is_none(), "{kind} {mode}: preview ended with the gesture");
            if SLIDER_KINDS.contains(&kind) || kind == "gradientMap" {
                assert_ne!(after, before, "{kind} {mode}@{depth}: the edit reached the layer");
                assert_eq!(history_len(&h), steps + 1, "{kind} {mode}: one history step");
            }
        }
    }
}

/// #8047: the framework Channel Mixer editor has red, green and blue outputs only, so a CMYK
/// document's mixer (cyan, magenta, yellow and black outputs) is not opened in it. The Properties
/// panel says why and edits nothing, the Image › Adjustments dialog refuses with the same reason,
/// and the layer keeps its ink rows. RGB mixers still open.
#[test]
fn cmyk_channel_mixer_is_kept_out_of_the_rgb_editor() {
    use crate::adjust_editors::values::{self, CMYK_MIXER_UNAVAILABLE, ValueCx};
    use photocraft_doc::ColorMode;
    use photocraft_engine::adjust_params;

    // The conversion refuses ink outputs: a CMYK mixer, an imported monochrome one, a CMYK document's defaults.
    let ink = adjust_params::to_params(&adjust_params::default_for("channelMixer", ColorMode::Cmyk).unwrap());
    let mut mono = ink.clone();
    mono["monochrome"] = json!(true);
    mono["gray"] = json!([30, 30, 30, 100, 0]);
    for params in [&ink, &mono, &json!({})] {
        let read = values::from_params("channelMixer", params, &ValueCx::new(ColorMode::Cmyk, params.clone()));
        assert_eq!(read.err().as_deref(), Some(CMYK_MIXER_UNAVAILABLE), "{params}");
    }
    let rgb = json!({"red": [50, 50, 0, 0]});
    let read = values::from_params("channelMixer", &rgb, &ValueCx::new(ColorMode::Rgb, rgb.clone()));
    assert!(matches!(read, Ok(crate::adjust_editors::AdjustValue::ChannelMixer { .. })), "RGB mixers read: {read:?}");

    // A CMYK document: the Properties panel shows no editor but a faint label saying why (not the status bar, which
    // it would overwrite on every frame), the dialog refuses with the same reason, the mixer is unchanged.
    let mut h = app_harness("channelMixer", "cmyk", 8);
    let (_, before) = layer(&h);
    assert!(matches!(&before, Adjustment::ChannelMixer { cmyk: Some(_), .. }), "{before:?}");
    let steps = history_len(&h);
    h.run_steps(4);
    assert!(label_rect(&h, CMYK_MIXER_UNAVAILABLE).is_some(), "the Properties panel says why");
    assert_ne!(h.state().ui.status, CMYK_MIXER_UNAVAILABLE, "the status bar is left alone");
    let err = crate::adjust_dialog::open(h.state_mut(), "image.adjustments.channelMixer").unwrap_err();
    assert_eq!(err, CMYK_MIXER_UNAVAILABLE);
    h.run_steps(4);
    assert_eq!(layer(&h).1, before, "the mixer is kept as it is");
    assert_eq!(history_len(&h), steps, "nothing was edited");

    // An RGB document's mixer still opens in the dialog.
    let mut h = app_harness("channelMixer", "rgb", 8);
    assert!(crate::adjust_dialog::open(h.state_mut(), "image.adjustments.channelMixer").is_ok(), "RGB mixers open");
}

/// #3264: wheel browsing previews without recording one edit per selected LUT.
#[test]
fn color_lookup_picker_cycles_luts_with_the_mouse_wheel() {
    let mut h = app_harness("colorLookup", "rgb", 8);
    let (_, before) = layer(&h);
    let Adjustment::ColorLookup { name: before_name, .. } = before else { panic!("Color Lookup layer") };
    let label = label_rect(&h, "3D LUT File").expect("Color Lookup file label");
    let at = h
        .query_all_by_role(egui::accesskit::Role::ComboBox)
        .min_by(|a, b| a.rect().center().distance(label.center()).total_cmp(&b.rect().center().distance(label.center())))
        .expect("Color Lookup picker")
        .rect()
        .center();
    let steps = h.state().session.active().unwrap().history.past_len();
    h.hover_at(at);
    h.run_steps(1);
    h.query_all_by_role(egui::accesskit::Role::ComboBox)
        .min_by(|a, b| a.rect().center().distance(label.center()).total_cmp(&b.rect().center().distance(label.center())))
        .expect("Color Lookup picker")
        .click();
    h.run_steps(1);
    h.key_press(egui::Key::ArrowDown);
    h.run_steps(1);
    assert_eq!(h.state().session.active().unwrap().history.past_len(), steps, "arrow navigation previews");
    assert!(h.state().live_adjust.is_some(), "arrow navigation selects a preview LUT");
    for _ in 0..3 {
        h.event(egui::Event::MouseWheel {
            source: egui::MouseWheelSource::Unknown,
            unit: egui::MouseWheelUnit::Line,
            delta: vec2(0.0, -1.0),
            phase: egui::TouchPhase::Move,
            modifiers: Default::default(),
        });
        h.run_steps(1);
    }
    assert_eq!(h.state().session.active().unwrap().history.past_len(), steps, "cycling remains a preview");
    assert!(h.state().live_adjust.is_some(), "the selected LUT is previewed");
    // The wheel run commits when the wheel gap passes without a notch (the harness steps 1/60 s).
    h.run_steps((craft::behavior::GESTURE_GAP * 60.0).ceil() as usize + 4);
    let (_, after) = layer(&h);
    let Adjustment::ColorLookup { name: after_name, .. } = after else { panic!("Color Lookup layer") };
    assert_ne!(after_name, before_name, "wheel browsing selects a different LUT");
    assert_eq!(h.state().session.active().unwrap().history.past_len(), steps + 1, "one wheel gesture makes one adjustment edit");
    assert!(h.state().live_adjust.is_none(), "the completed wheel gesture is committed");
}

fn color_balance_of(a: &Adjustment) -> ([f32; 3], [f32; 3], [f32; 3], bool) {
    match a {
        Adjustment::ColorBalance { shadows, midtones, highlights, preserve_luminosity } => (*shadows, *midtones, *highlights, *preserve_luminosity),
        other => panic!("{other:?}"),
    }
}

/// The tone radio Color Balance shows as chosen.
fn shown_tone(h: &Harness<'_, Box<PhotocraftApp>>) -> Option<&'static str> {
    ["Shadows", "Midtones", "Highlights"].into_iter().find(|name| h.query_all_by_label(name).any(|n| n.accesskit_node().toggled() == Some(Toggled::True)))
}

/// Photoshop 25.4, Color Balance in the Properties panel: edits that follow each other make one
/// history step; Reset first returns to the settings the layer had when the panel started showing
/// it (Tone choice kept), then to the defaults (every tone 0, Midtones, Preserve Luminosity kept),
/// within that step.
#[test]
fn color_balance_properties_history_and_reset_like_photoshop() {
    let mut h = app_harness("colorBalance", "rgb", 8);
    let (id, _) = layer(&h);
    let start = ([10.0, 0.0, 0.0], [40.0, -30.0, 20.0], [0.0, 0.0, -15.0], false);
    h.state_mut()
        .run(
            "layer.setAdjustment",
            json!({"layer": id.0, "shadows": [10, 0, 0], "midtones": [40, -30, 20], "highlights": [0, 0, -15], "preserveLuminosity": false}),
        )
        .unwrap();
    // Show another layer, then this one again: the panel starts showing it with these settings.
    let bg = h.state().session.active().unwrap().doc.layers[0].id;
    h.state_mut().session.select_layer(bg).unwrap();
    h.run_steps(4);
    h.state_mut().session.select_layer(id).unwrap();
    h.run_steps(4);
    let cb = |h: &Harness<'_, Box<PhotocraftApp>>| color_balance_of(&layer(h).1);
    let track = *sliders(&h).first().expect("the Cyan · Red slider");
    let before = history_len(&h);
    // Two clicks far apart (not a double-click): the second follows the first within one step.
    click(&mut h, Pos2::new(track.left() + track.width() * 0.25, track.center().y));
    let first = cb(&h).1[0];
    click(&mut h, Pos2::new(track.left() + track.width() * 0.75, track.center().y));
    let second = cb(&h).1[0];
    assert!(first < 0.0 && second > 0.0, "the clicks jump to the pointer: {first} then {second}");
    assert_eq!(history_len(&h), before + 1, "two edits in a row: one history step");
    assert!(h.state_mut().session.undo());
    h.run_steps(3);
    assert_eq!(cb(&h), start, "one Undo returns to the settings before them");
    // Edit with Highlights shown; Reset returns to the settings the panel started with.
    let hl = label_rect(&h, "Highlights").expect("Highlights radio");
    click(&mut h, hl.center());
    assert_eq!(shown_tone(&h), Some("Highlights"));
    click(&mut h, Pos2::new(track.left() + track.width() * 0.25, track.center().y));
    assert_ne!(cb(&h), start);
    let reset = h.get_by_label("Reset to defaults").rect();
    let before = history_len(&h);
    click(&mut h, reset.center());
    assert_eq!(cb(&h), start, "first Reset: the settings the panel started with");
    assert_eq!(shown_tone(&h), Some("Highlights"), "Tone choice kept");
    click(&mut h, reset.center());
    assert_eq!(cb(&h), ([0.0; 3], [0.0; 3], [0.0; 3], false), "second Reset: defaults, Preserve Luminosity kept");
    assert_eq!(shown_tone(&h), Some("Midtones"), "defaults show Midtones");
    click(&mut h, reset.center());
    assert_eq!(cb(&h), ([0.0; 3], [0.0; 3], [0.0; 3], false), "third Reset: still the defaults");
    assert_eq!(history_len(&h), before, "the edit and the Resets share one history step");
}

/// #19660: consecutive Properties edits of a Vibrance layer make one history state, one Undo
/// returns to the values before them, and Reset is a state of its own, "Reset Vibrance", after
/// which the next edit starts a new "Modify Vibrance Layer" state.
#[test]
fn vibrance_properties_edits_merge_and_reset_is_its_own_state() {
    let mut h = app_harness("vibrance", "rgb", 8);
    let vib = |h: &Harness<'_, Box<PhotocraftApp>>| match layer(h).1 {
        Adjustment::Vibrance { vibrance, saturation, .. } => (vibrance, saturation),
        other => panic!("{other:?}"),
    };
    let start = vib(&h);
    let track = *sliders(&h).get(2).expect("the Vibrance slider, below Temperature and Tint");
    let at = |f: f32| Pos2::new(track.left() + track.width() * f, track.center().y);
    let entries = |h: &Harness<'_, Box<PhotocraftApp>>| h.state().session.active().unwrap().history.entries();
    let before = history_len(&h);
    click(&mut h, at(0.25));
    let first = vib(&h);
    click(&mut h, at(0.75));
    assert!(first != start && vib(&h) != first, "both clicks edit the layer");
    assert_eq!(history_len(&h), before + 1, "two edits in a row: one history state");
    assert!(h.state_mut().session.undo());
    h.run_steps(3);
    assert_eq!(vib(&h), start, "one Undo returns to the values before them");

    click(&mut h, at(0.75));
    let reset = h.get_by_label("Reset to defaults").rect();
    let before = history_len(&h);
    click(&mut h, reset.center());
    assert_eq!(vib(&h), (0.0, 0.0), "Reset: the defaults");
    assert_eq!(history_len(&h), before + 1, "Reset is a state of its own");
    assert_eq!(entries(&h).last().map(String::as_str), Some("Reset Vibrance"));
    click(&mut h, at(0.25));
    assert_eq!(history_len(&h), before + 2, "the edit after Reset starts a new state");
    assert_eq!(entries(&h).last().map(String::as_str), Some("Modify Vibrance Layer"));
}

/// #19660: a change of the active layer ends a run of Vibrance edits, so an edit after showing
/// another layer and coming back starts a new state, and one Undo keeps the edit before it.
#[test]
fn vibrance_edit_after_another_layer_was_active_starts_a_new_state() {
    let mut h = app_harness("vibrance", "rgb", 8);
    let (id, _) = layer(&h);
    let track = *sliders(&h).first().expect("the Vibrance slider");
    let at = |f: f32| Pos2::new(track.left() + track.width() * f, track.center().y);
    let before = history_len(&h);
    click(&mut h, at(0.25));
    let first = layer(&h).1;
    let bg = h.state().session.active().unwrap().doc.layers[0].id;
    h.state_mut().session.select_layer(bg).unwrap();
    h.run_steps(4);
    h.state_mut().session.select_layer(id).unwrap();
    h.run_steps(4);
    assert_eq!(history_len(&h), before + 1, "selecting layers records no state");
    click(&mut h, at(0.75));
    assert_ne!(layer(&h).1, first, "the second click edits the layer");
    assert_eq!(history_len(&h), before + 2, "the edit after the layer change is a state of its own");
    assert!(h.state_mut().session.undo());
    h.run_steps(3);
    assert_eq!(layer(&h).1, first, "one Undo keeps the edit before the layer change");
}

/// UI-217-15 (#3110, #3116): the Properties panel of a Curves or Levels layer has the Set
/// Black/Neutral Gray/White Point eyedroppers. With Set White Point armed, a click on the image
/// makes that pixel white as one history step (sampled below the layer), the picker stays armed for
/// another click, and Esc disarms it.
#[test]
fn properties_white_point_eyedropper_edits_the_layer() {
    for kind in ["curves", "levels"] {
        let mut h = app_harness(kind, "rgb", 8);
        let (_, before) = layer(&h);
        let steps = history_len(&h);
        h.get_by_label("Set White Point").click();
        h.run_steps(2);
        assert!(crate::layer_picker::armed(h.state()).is_some(), "{kind}: armed from the Properties panel");
        // The left half is #6a3020: the white point moves to it, so it composites white.
        let view = crate::canvas::testing::view(h.state()).expect("the canvas has a view");
        let at = view.to_screen(craft::behavior::kurbo::Point::new(10.0, 10.0));
        click(&mut h, at);
        let px: Vec<f32> = serde_json::from_value(h.state_mut().run("document.pixel", json!({"x": 10, "y": 10})).unwrap()).unwrap();
        assert!(px.iter().take(3).all(|v| *v > 0.99), "{kind}: {px:?}");
        assert_ne!(layer(&h).1, before, "{kind}: the layer changed");
        assert_eq!(history_len(&h), steps + 1, "{kind}: one history step");
        assert!(crate::layer_picker::armed(h.state()).is_some(), "{kind}: stays armed for another click");
        h.key_press(egui::Key::Escape);
        h.run_steps(2);
        assert!(h.state().ui.layer_picker.is_none(), "{kind}: Esc disarms");
        h.state_mut().run("edit.undo", json!({})).unwrap();
        assert_eq!(layer(&h).1, before, "{kind}: undo restores the layer");
    }
}

fn photo_filter_color(a: &Adjustment) -> [f32; 3] {
    match a {
        Adjustment::PhotoFilter { color, .. } => *color,
        other => panic!("{other:?}"),
    }
}

/// Clicks the colour well labelled `label` and returns the Color Picker it opened.
fn open_picker(h: &mut Harness<'_, Box<PhotocraftApp>>, label: &str) -> craft::ui::dialog::DialogId {
    // The panel scrolls: bring the well into view before the pointer goes to it.
    h.get_by_role_and_label(Role::ColorWell, label).scroll_to_me();
    h.run_steps(2);
    h.get_by_role_and_label(Role::ColorWell, label).click();
    h.run_steps(3);
    crate::color_picker_ui::top(h.state()).expect("the colour well opens the Color Picker")
}

fn show_in_picker(h: &mut Harness<'_, Box<PhotocraftApp>>, picker: craft::ui::dialog::DialogId, hex: &str) {
    let color = Srgba::from_hex(hex).expect("a hex colour");
    h.state_mut().framework.dialogs.get_mut_by_id::<ColorPickerDialog>(picker).expect("the picker is open").set_color(PickedColor::rgb(color));
    h.run_steps(3);
}

#[test]
fn photo_filter_colour_picker_previews_live_cancel_restores_and_ok_is_one_step() {
    let mut h = app_harness("photoFilter", "rgb", 8);
    let (id, _) = layer(&h);
    h.state_mut().run("layer.setAdjustment", json!({"layer": id.0, "color": "#336699"})).unwrap();
    h.run_steps(4);
    h.get_by_role_and_label(Role::RadioButton, "Color").click();
    h.run_steps(3);
    let start = photo_filter_color(&layer(&h).1);
    let before = history_len(&h);

    // While the picker is open, the canvas previews its colour; nothing is committed yet.
    let picker = open_picker(&mut h, "Filter Color");
    show_in_picker(&mut h, picker, "#ff0000");
    let live = h.state().live_adjust.clone();
    assert!(matches!(&live, Some((l, v)) if *l == id && v["color"] == "#ff0000"), "live preview while the picker is open: {live:?}");
    assert_eq!(photo_filter_color(&layer(&h).1), start);
    assert_eq!(history_len(&h), before);

    // Cancel: back to the opening colour, no history step.
    let ctx = h.ctx.clone();
    h.state_mut().framework.dialogs.cancel_by_id(&ctx, picker);
    h.run_steps(4);
    assert!(h.state().live_adjust.is_none(), "Cancel ends the preview");
    assert_eq!(photo_filter_color(&layer(&h).1), start);
    assert_eq!(history_len(&h), before);

    // OK: the colour, as one history step however long it previewed.
    let picker = open_picker(&mut h, "Filter Color");
    show_in_picker(&mut h, picker, "#00ff80");
    show_in_picker(&mut h, picker, "#00ff00");
    assert_eq!(history_len(&h), before);
    crate::dialogs::confirm(h.state_mut(), &ctx, picker).expect("OK is enabled");
    h.run_steps(4);
    assert!(h.state().live_adjust.is_none());
    assert_eq!(photo_filter_color(&layer(&h).1), [0.0, 1.0, 0.0]);
    assert_eq!(history_len(&h), before + 1, "OK: one history step");
}

/// Opening a Gradient Map stop's Color Picker and closing it without a new colour (Cancel, or OK
/// unchanged) edits nothing: a stop at a location finer than a 0.001 grid (a PSD's 30 % is
/// 1229/4096) stays as it is, with no history step.
#[test]
fn gradient_map_stop_picker_closed_without_a_colour_changes_nothing() {
    let mut h = app_harness("gradientMap", "rgb", 16);
    let (id, _) = layer(&h);
    let fine = 1229.0 / 4096.0;
    h.state_mut().run("layer.setAdjustment", json!({"layer": id.0, "stops": [[0, "#000000"], [fine, "#ff0000"], [1, "#ffffff"]]})).unwrap();
    h.run_steps(4);
    let before = layer(&h).1;
    let history = history_len(&h);
    let ctx = h.ctx.clone();
    for button in ["Cancel", "OK"] {
        let picker = open_picker(&mut h, "Color");
        if button == "OK" {
            crate::dialogs::confirm(h.state_mut(), &ctx, picker).expect("OK is enabled");
        } else {
            h.state_mut().framework.dialogs.cancel_by_id(&ctx, picker);
        }
        h.run_steps(4);
        assert!(crate::color_picker_ui::top(h.state()).is_none(), "{button}: the picker closed");
        assert_eq!(layer(&h).1, before, "{button}: the stops are untouched");
        assert_eq!(history_len(&h), history, "{button}: no history step");
        assert!(h.state().live_adjust.is_none());
    }
}

/// #9269: Black & White's Auto button sets the layer's weights from the image under it, as one
/// history step.
#[test]
fn black_white_auto_button_sets_the_weights() {
    let mut h = app_harness("blackWhite", "rgb", 8);
    // A red and a blue the default mix turns into the same grey, under the adjustment layer.
    h.state_mut()
        .session
        .edit("setup", |doc, _| {
            let b = doc.bounds();
            let bg = doc.layers.first_mut().and_then(|l| l.surface_mut()).unwrap();
            let fmt = bg.format();
            let mut data = Vec::new();
            for _ in b.y0..b.y1 {
                for x in b.x0..b.x1 {
                    let c = if x < b.x1 / 2 { [0.776, 0.2, 0.2, 1.0] } else { [0.29, 0.29, 1.0, 1.0] };
                    data.extend(photocraft_raster::from_rgba(&fmt, c));
                }
            }
            bg.write_region(b, &data);
            Ok(())
        })
        .unwrap();
    h.run_steps(2);
    let (_, before) = layer(&h);
    let steps = history_len(&h);
    let auto = h.query_all_by_label("Auto").last().map(|n| n.rect().center()).expect("an Auto button");
    click(&mut h, auto);
    let (_, after) = layer(&h);
    let Adjustment::BlackWhite { weights, .. } = &after else { panic!("{after:?}") };
    let id = layer(&h).0;
    let expected = h.state_mut().run("image.adjustments.blackWhite.auto", json!({"layer": id.0})).unwrap();
    let want: Vec<f32> = photocraft_engine::adjust_params::HUE_RANGES.iter().map(|k| expected[*k].as_f64().unwrap() as f32).collect();
    assert_eq!(weights.to_vec(), want);
    assert_ne!(after, before, "the red and blue are told apart");
    assert_eq!(history_len(&h), steps + 1);
}

#[track_caller]
fn assert_black_white_preset(h: &Harness<'_, Box<PhotocraftApp>>, name: &str) {
    assert_eq!(h.get_by_role_and_label(Role::ComboBox, "Preset").accesskit_node().value().as_deref(), Some(name));
}

#[test]
fn black_white_presets_apply_the_authored_weights_and_keep_tint() {
    let mut h = app_harness("blackWhite", "rgb", 8);
    // Leave enough vertical space for the complete dropdown to be visible at once.
    h.set_size(vec2(1440.0, 1350.0));
    let (id, _) = layer(&h);
    h.state_mut().run("layer.setAdjustment", json!({"layer": id.0, "tint": true, "tintColor": "#336699"})).unwrap();
    h.run_steps(4);
    let (_, original) = layer(&h);
    let Adjustment::BlackWhite { tint: original_tint, .. } = &original else { panic!("{original:?}") };

    for (name, expected) in [
        ("Darker", [22.0, 38.0, 25.0, 36.0, 10.0, 50.0]),
        ("Lighter", [60.0, 77.0, 64.0, 78.0, 47.0, 92.0]),
        ("Deep Shadows", [8.0; 6]),
        ("Bright Highlights", [92.0; 6]),
        ("Even Color Weights", [48.0; 6]),
        ("Red Filter", [86.0, 65.0, 33.0, 23.0, 15.0, 72.0]),
        ("Yellow Filter", [64.0, 91.0, 64.0, 41.0, 13.0, 53.0]),
        ("Green Filter", [28.0, 67.0, 91.0, 74.0, 17.0, 45.0]),
        ("Blue Filter", [24.0, 35.0, 45.0, 77.0, 92.0, 53.0]),
        ("Strong Red Filter", [100.0, 73.0, 24.0, 7.0, 5.0, 64.0]),
        ("Strong Blue Filter", [4.0, 12.0, 27.0, 71.0, 100.0, 44.0]),
        ("Infrared Foliage", [58.0, 89.0, 97.0, 38.0, 8.0, 33.0]),
        ("Default", [40.0, 60.0, 40.0, 60.0, 20.0, 80.0]),
    ] {
        let history = history_len(&h);
        h.get_by_role_and_label(Role::ComboBox, "Preset").click();
        h.run_steps(3);
        h.get_by_role_and_label(Role::ListBoxOption, name).click();
        h.run_steps(4);

        let (_, applied) = layer(&h);
        let Adjustment::BlackWhite { weights, tint } = applied else { panic!("{applied:?}") };
        assert_eq!(weights, expected, "{name} applies the authored mix");
        assert_black_white_preset(&h, name);
        assert_eq!(&tint, original_tint, "{name} preserves Tint");
        assert_eq!(history_len(&h), history + 1, "{name} is one history step");
        assert!(h.state().live_adjust.is_none(), "{name} finishes the preview");
    }
    assert_eq!(layer(&h).1, original, "Default restores the original mix");
}

#[test]
fn black_white_presets_apply_through_properties_and_undo() {
    let mut h = app_harness("blackWhite", "rgb", 8);
    let (id, _) = layer(&h);
    h.state_mut().run("layer.setAdjustment", json!({"layer": id.0, "tint": true, "tintColor": "#336699"})).unwrap();
    h.run_steps(4);
    let (_, before) = layer(&h);
    let Adjustment::BlackWhite { weights: original, tint: original_tint } = &before else { panic!("{before:?}") };
    let history = history_len(&h);
    let pixel = h.state_mut().run("document.pixel", json!({"x": 10, "y": 10})).unwrap();
    assert_black_white_preset(&h, "Default");

    h.get_by_role_and_label(Role::ComboBox, "Preset").click();
    h.run_steps(3);
    h.get_by_role_and_label(Role::ListBoxOption, "Darker").click();
    h.run_steps(4);
    assert_black_white_preset(&h, "Darker");
    let (_, after) = layer(&h);
    let Adjustment::BlackWhite { weights, tint } = &after else { panic!("{after:?}") };
    assert!(weights.iter().zip(original).all(|(weight, original)| weight < original));
    assert_eq!(tint, original_tint);
    assert_ne!(h.state_mut().run("document.pixel", json!({"x": 10, "y": 10})).unwrap(), pixel);
    assert_eq!(history_len(&h), history + 1);
    assert!(h.state().live_adjust.is_none());

    let ctx = h.ctx.clone();
    let picker = open_picker(&mut h, "Tint Color");
    show_in_picker(&mut h, picker, "#ad632a");
    h.state_mut().framework.dialogs.cancel_by_id(&ctx, picker);
    h.run_steps(4);
    assert_black_white_preset(&h, "Darker");
    assert_eq!(layer(&h).1, after);
    assert_eq!(history_len(&h), history + 1);

    let picker = open_picker(&mut h, "Tint Color");
    show_in_picker(&mut h, picker, "#ad632a");
    crate::dialogs::confirm(h.state_mut(), &ctx, picker).expect("OK is enabled");
    h.run_steps(4);
    assert_black_white_preset(&h, "Custom");
    assert_eq!(history_len(&h), history + 2);

    h.state_mut().run("edit.undo", json!({})).unwrap();
    h.run_steps(4);
    assert_eq!(layer(&h).1, after);
    assert_black_white_preset(&h, "Darker");
    h.state_mut().run("edit.undo", json!({})).unwrap();
    h.run_steps(4);
    assert_eq!(layer(&h).1, before);
    assert_black_white_preset(&h, "Default");
}

#[test]
fn black_white_presets_distinguish_manual_edits_from_named_choices() {
    let mut h = app_harness("blackWhite", "rgb", 8);
    // Opening the dropdown on Custom reveals the last row, so leave room for Default too.
    h.set_size(vec2(1440.0, 1350.0));
    let (id, defaults) = layer(&h);
    let Adjustment::BlackWhite { weights, .. } = &defaults else { panic!("{defaults:?}") };
    let red = weights[0];
    let type_default = |h: &mut Harness<'_, Box<PhotocraftApp>>| {
        h.state_mut().run("layer.setAdjustment", json!({"layer": id.0, "reds": red + 7.0})).unwrap();
        h.run_steps(4);
        assert_black_white_preset(h, "Custom");
        h.get_by_role_and_label(Role::SpinButton, "Reds").click();
        h.run_steps(1);
        h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
        h.event(egui::Event::Text(red.to_string()));
        h.run_steps(1);
        h.key_press(egui::Key::Tab);
        h.run_steps(4);
        assert_eq!(layer(h).1, defaults);
        assert_black_white_preset(h, "Custom");
    };

    type_default(&mut h);

    h.state_mut().run("layer.newAdjustmentLayer.blackWhite", json!({})).unwrap();
    h.run_steps(4);
    assert_black_white_preset(&h, "Default");
    h.state_mut().run("layer.select", json!({"layer": id.0})).unwrap();
    // Layer selection can keep the mask targeted. Return to the adjustment's controls.
    h.state_mut().run("channel.target.composite", json!({})).unwrap();
    h.run_steps(4);
    assert_black_white_preset(&h, "Custom");

    let history = history_len(&h);
    h.get_by_role_and_label(Role::ComboBox, "Preset").click();
    h.run_steps(3);
    h.get_by_role_and_label(Role::ListBoxOption, "Default").click();
    h.run_steps(4);
    assert_black_white_preset(&h, "Default");
    assert_eq!(layer(&h).1, defaults);
    assert_eq!(history_len(&h), history);

    type_default(&mut h);
    h.get_by_role_and_label(Role::Button, "Reset to defaults").scroll_to_me();
    h.run_steps(2);
    h.get_by_role_and_label(Role::Button, "Reset to defaults").click();
    h.run_steps(4);
    assert_black_white_preset(&h, "Default");
    assert_eq!(layer(&h).1, defaults);
}
