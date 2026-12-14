//! #17902: the real native Type editor chords take 1/5 pt for leading and baseline, retaining 20/100 tracking/kern.
use craft::text::ui::editor::{StyleKey, TextEditorHost, TextSelection};
use egui::{Key, Modifiers};
use egui_kittest::Harness;
use photocraft_doc::LayerId;
use photocraft_doc::text::CharStyle;
use serde_json::json;

use crate::PhotocraftApp;
use crate::tools::type_tool::{self, text_layer};

const TEXT: &str = "ABCDEFGH\nIJKLMNOP";

fn editing(vertical: bool, auto: f32) -> (Box<PhotocraftApp>, LayerId) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 640, "height": 360})).unwrap();
    let made = app
        .run(
            "type.create",
            json!({"text": TEXT, "x": 50, "y": 100, "size": 48,
        "orientation": if vertical { "vertical" } else { "horizontal" }}),
        )
        .unwrap();
    let id = LayerId(made["layer"].as_u64().unwrap());
    app.run("type.setStyle", json!({"layer": id.0, "autoLeading": auto})).unwrap();
    app.sync_views();
    type_tool::commit_tests::edit_active(&mut app);
    (app, id)
}

type H = Harness<'static, Box<PhotocraftApp>>;

/// Match input_tests' working eframe route: the full app hook owns native key input and editor focus.
fn native_editing(auto: f32) -> (H, LayerId) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 640, "height": 360})).unwrap();
    app.sync_views();
    let ctx = app.ctx().clone();
    let mut h = Harness::builder().with_size(egui::vec2(1440.0, 900.0)).with_context(ctx.clone()).with_max_steps(64).build_eframe(move |_cc| app);
    h.run_steps(4);
    let made = h.state_mut().run("type.create", json!({"text": TEXT, "x": 50, "y": 100, "size": 48})).unwrap();
    let id = LayerId(made["layer"].as_u64().unwrap());
    h.state_mut().run("type.setStyle", json!({"layer": id.0, "autoLeading": auto})).unwrap();
    type_tool::edit_active(h.state_mut(), &ctx).unwrap();
    h.run_steps(2);
    (h, id)
}

fn key(h: &mut H, key: Key, modifiers: Modifiers) {
    h.key_press_modifiers(modifiers, key);
    h.run_steps(2);
}

fn styles(app: &PhotocraftApp, id: LayerId) -> Vec<CharStyle> {
    text_layer(&app.session.active().unwrap().doc, id).unwrap().char_runs().into_iter().map(|r| r.style).collect()
}

fn close(actual: f32, expected: f32) {
    assert!((actual - expected).abs() < 0.0001, "{actual} != {expected}");
}

#[test]
fn native_leading_chords_start_from_effective_auto_and_take_one_or_five_points() {
    // A non-default paragraph factor catches implementations that hard-code 120% or the initial 57.6 pt.
    for auto in [120.0, 150.0] {
        for (key, far, delta) in [(Key::ArrowUp, false, -1.0), (Key::ArrowDown, false, 1.0), (Key::ArrowUp, true, -5.0), (Key::ArrowDown, true, 5.0)] {
            let (mut h, id) = native_editing(auto);
            let t = text_layer(&h.state().session.active().unwrap().doc, id).unwrap();
            let effective = t.char_runs()[0].style.size_pt * t.paragraph_runs()[0].style.auto_leading;
            assert!(styles(h.state(), id).iter().all(|s| s.leading_pt.is_none()));
            let mods = Modifiers::ALT | if far { Modifiers::COMMAND } else { Modifiers::NONE };
            self::key(&mut h, key, mods);
            for style in styles(h.state(), id) {
                close(style.leading_pt.expect("the key switches auto leading off"), effective + delta);
                assert_eq!((style.tracking, style.baseline_shift_pt), (0.0, 0.0));
            }
            assert_eq!(h.state().ui.text_edit.as_ref().unwrap().caret.max(h.state().ui.text_edit.as_ref().unwrap().anchor), TEXT.chars().count());
        }
    }
}

#[test]
fn native_baseline_chords_raise_and_lower_by_one_or_five_points() {
    let (mut h, id) = native_editing(120.0);
    for (key, far, expected) in [(Key::ArrowUp, false, 1.0), (Key::ArrowDown, false, 0.0), (Key::ArrowUp, true, 5.0), (Key::ArrowDown, true, 0.0)] {
        self::key(&mut h, key, Modifiers::ALT | Modifiers::SHIFT | if far { Modifiers::COMMAND } else { Modifiers::NONE });
        for style in styles(h.state(), id) {
            close(style.baseline_shift_pt, expected);
            assert!(style.leading_pt.is_none());
        }
    }
}

#[test]
fn native_leading_and_baseline_keep_fine_steps_across_unrelated_styles() {
    let (mut h, id) = native_editing(120.0);
    h.state_mut().run("type.setStyle", json!({"layer": id.0, "range": [0, 1], "fauxBold": true, "kerning": 20})).unwrap();
    h.state_mut().run("type.setStyle", json!({"layer": id.0, "range": [9, 17], "align": "center"})).unwrap();
    h.run_steps(2);
    self::key(&mut h, Key::ArrowDown, Modifiers::ALT);
    self::key(&mut h, Key::ArrowUp, Modifiers::ALT | Modifiers::SHIFT | Modifiers::COMMAND);

    let runs = styles(h.state(), id);
    assert!(runs[0].faux_bold && !runs.last().unwrap().faux_bold);
    close(runs[0].kern, 20.0);
    for style in runs {
        close(style.leading_pt.unwrap(), 48.0 * 1.2 + 1.0);
        close(style.baseline_shift_pt, 5.0);
    }
}

#[test]
fn only_the_metric_being_stepped_can_make_its_selection_mixed() {
    let selection = TextSelection::new(0, TEXT.chars().count());
    let (mut app, id) = editing(false, 120.0);
    app.run("type.setStyle", json!({"layer": id.0, "range": [0, 3], "baselineShift": 7})).unwrap();
    let mut host = super::LayerHost::new(&mut app, id);
    assert!(host.style_key(StyleKey::Leading(2.0), selection));
    assert!(host.style_key(StyleKey::BaselineShift(10.0), selection));
    let runs = styles(&app, id);
    assert_eq!((runs[0].baseline_shift_pt, runs.last().unwrap().baseline_shift_pt), (17.0, 10.0));
    for style in runs {
        close(style.leading_pt.unwrap(), 48.0 * 1.2 + 1.0);
    }

    let (mut app, id) = editing(false, 120.0);
    app.run("type.setStyle", json!({"layer": id.0, "range": [9, 17], "autoLeading": 150})).unwrap();
    let mut host = super::LayerHost::new(&mut app, id);
    assert!(host.style_key(StyleKey::Leading(2.0), selection));
    assert!(host.style_key(StyleKey::BaselineShift(10.0), selection));
    let runs = styles(&app, id);
    close(runs[0].leading_pt.unwrap(), 48.0 * 1.2 + 2.0);
    close(runs.last().unwrap().leading_pt.unwrap(), 48.0 * 1.5 + 2.0);
    assert!(runs.iter().all(|style| style.baseline_shift_pt == 5.0));
}

#[test]
fn size_only_changes_the_leading_step_for_auto_leading() {
    let selection = TextSelection::new(0, TEXT.chars().count());
    let (mut app, id) = editing(false, 120.0);
    app.run("type.setStyle", json!({"layer": id.0, "range": [0, 3], "size": 40})).unwrap();
    assert!(super::LayerHost::new(&mut app, id).style_key(StyleKey::Leading(2.0), selection));
    let runs = styles(&app, id);
    close(runs[0].leading_pt.unwrap(), 40.0 * 1.2 + 2.0);
    close(runs.last().unwrap().leading_pt.unwrap(), 48.0 * 1.2 + 2.0);

    app.run("type.setStyle", json!({"layer": id.0, "leading": 60})).unwrap();
    assert!(super::LayerHost::new(&mut app, id).style_key(StyleKey::Leading(2.0), selection));
    assert!(styles(&app, id).iter().all(|style| style.leading_pt == Some(61.0)));
}

#[test]
fn native_tracking_and_caret_kerning_keep_twenty_and_one_hundred() {
    let (mut h, id) = native_editing(120.0);
    for (key, far, expected) in [(Key::ArrowRight, false, 20.0), (Key::ArrowLeft, false, 0.0), (Key::ArrowRight, true, 100.0), (Key::ArrowLeft, true, 0.0)] {
        self::key(&mut h, key, Modifiers::ALT | if far { Modifiers::COMMAND } else { Modifiers::NONE });
        assert!(styles(h.state(), id).iter().all(|style| style.tracking == expected));
    }
    let ed = h.state_mut().ui.text_edit.as_mut().unwrap();
    ed.caret = 1;
    ed.anchor = 1;
    h.run_steps(2);
    for (key, far, expected) in [(Key::ArrowRight, false, 20.0), (Key::ArrowLeft, false, 0.0), (Key::ArrowRight, true, 100.0), (Key::ArrowLeft, true, 0.0)] {
        self::key(&mut h, key, Modifiers::ALT | if far { Modifiers::COMMAND } else { Modifiers::NONE });
        close(styles(h.state(), id)[0].kern, expected);
        assert!(styles(h.state(), id).iter().all(|style| style.tracking == 0.0));
    }
}

#[test]
fn host_keeps_unmeasured_vertical_and_mixed_selection_steps() {
    let selection = TextSelection::new(0, TEXT.chars().count());
    let (mut app, id) = editing(true, 120.0);
    let effective = 48.0 * 1.2;
    assert!(super::LayerHost::new(&mut app, id).style_key(StyleKey::Leading(2.0), selection));
    assert!(super::LayerHost::new(&mut app, id).style_key(StyleKey::BaselineShift(10.0), selection));
    for style in styles(&app, id) {
        close(style.leading_pt.unwrap(), effective + 2.0);
        close(style.baseline_shift_pt, 10.0);
    }

    let (mut app, id) = editing(false, 120.0);
    app.run("type.setStyle", json!({"layer": id.0, "range": [0, 3], "leading": 60, "baselineShift": 7})).unwrap();
    assert!(super::LayerHost::new(&mut app, id).style_key(StyleKey::Leading(2.0), selection));
    assert!(super::LayerHost::new(&mut app, id).style_key(StyleKey::BaselineShift(10.0), selection));
    let runs = styles(&app, id);
    assert_eq!((runs[0].leading_pt, runs[0].baseline_shift_pt), (Some(62.0), 17.0));
    close(runs.last().unwrap().leading_pt.unwrap(), effective + 2.0);
    close(runs.last().unwrap().baseline_shift_pt, 10.0);
}

#[test]
fn only_runs_within_the_selection_decide_whether_the_metric_step_is_mixed() {
    let (mut app, id) = editing(false, 120.0);
    app.run("type.setStyle", json!({"layer": id.0, "range": [9, 17], "leading": 80, "autoLeading": 150})).unwrap();
    let first_line = TextSelection::new(0, 8);
    assert!(super::LayerHost::new(&mut app, id).style_key(StyleKey::Leading(2.0), first_line));
    let runs = styles(&app, id);
    close(runs[0].leading_pt.unwrap(), 48.0 * 1.2 + 1.0);
    assert_eq!(runs.last().unwrap().leading_pt, Some(80.0));
}
