//! Bare-caret size and baseline-shift keys apply only to the characters typed next (#17903).
//! Leading with a bare caret keeps doing nothing; a selection or an unedited layer still resizes
//! immediately.

use craft::text::ui::editor::{CaretAffinity, TextEditorHost as _};
use egui::{Key, Modifiers, vec2};
use egui_kittest::Harness;
use photocraft_doc::{LayerContent, LayerId};
use serde_json::json;

use crate::PhotocraftApp;

/// A 400 × 300 document with a 48 pt point type layer holding "ABCDEFGH\nIJKLMNOP".
fn harness() -> (Harness<'static, Box<PhotocraftApp>>, u64) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    let id = app.run("type.create", json!({"text": "ABCDEFGH\nIJKLMNOP", "size": 48, "x": 40, "y": 120})).unwrap()["layer"].as_u64().unwrap();
    app.sync_views();
    let ctx = app.ctx().clone();
    let mut h = Harness::builder().with_context(ctx).with_size(vec2(1280.0, 800.0)).with_max_steps(64).build_eframe(move |_cc| app);
    h.run_steps(4);
    (h, id)
}

fn edit_at_caret(h: &mut Harness<'static, Box<PhotocraftApp>>, caret: usize) {
    let ctx = h.ctx.clone();
    crate::type_tool::edit_active(h.state_mut(), &ctx).unwrap();
    if let Some(ed) = h.state_mut().ui.text_edit.as_mut() {
        (ed.anchor, ed.caret) = (caret, caret);
    }
    h.run_steps(3);
}

fn press(h: &mut Harness<'static, Box<PhotocraftApp>>, modifiers: Modifiers, key: Key) {
    h.key_press_modifiers(modifiers, key);
    h.run_steps(2);
}

fn runs(h: &Harness<'static, Box<PhotocraftApp>>, id: u64) -> Vec<(String, f32, f32, Option<f32>)> {
    let LayerContent::Text(t) = &h.state().session.active().unwrap().doc.layer(LayerId(id)).unwrap().content else {
        panic!("not a type layer");
    };
    let mut at = 0usize;
    t.char_runs()
        .into_iter()
        .map(|r| {
            let s = t.text[at..at + r.len].to_string();
            at += r.len;
            (s, r.style.size_pt, r.style.baseline_shift_pt, r.style.leading_pt)
        })
        .collect()
}

#[test]
fn bare_caret_size_keys_apply_only_to_newly_typed_characters() {
    let cases = [
        ("Cmd+Shift+.", Modifiers::COMMAND | Modifiers::SHIFT, Key::Period, 49.0f32),
        ("Cmd+Shift+,", Modifiers::COMMAND | Modifiers::SHIFT, Key::Comma, 47.0f32),
        ("Cmd+Alt+Shift+.", Modifiers::COMMAND | Modifiers::ALT | Modifiers::SHIFT, Key::Period, 58.0f32),
        ("Cmd+Alt+Shift+,", Modifiers::COMMAND | Modifiers::ALT | Modifiers::SHIFT, Key::Comma, 38.0f32),
    ];
    for (label, mods, key, want) in cases {
        let (mut h, id) = harness();
        edit_at_caret(&mut h, 4);

        press(&mut h, mods, key);
        assert_eq!(runs(&h, id), vec![("ABCDEFGH\nIJKLMNOP".into(), 48.0, 0.0, None)], "{label}: existing text stays 48 pt before typing");

        crate::tools::type_tool::host::type_text(h.state_mut(), "X");
        super::commit(h.state_mut());
        assert_eq!(
            runs(&h, id),
            vec![("ABCD".into(), 48.0, 0.0, None), ("X".into(), want, 0.0, None), ("EFGH\nIJKLMNOP".into(), 48.0, 0.0, None),],
            "{label}: only the typed X takes the new size"
        );
    }
}

#[test]
fn bare_caret_baseline_shift_keys_apply_only_to_newly_typed_characters() {
    for baseline in ["normal", "superscript"] {
        check_bare_caret_baseline_shift(baseline);
    }
}

fn check_bare_caret_baseline_shift(baseline: &str) {
    let (mut h, id) = harness();
    h.state_mut().run("type.setStyle", json!({"layer": id, "baseline": baseline})).unwrap();
    edit_at_caret(&mut h, 4);

    let caret_top =
        |app: &mut PhotocraftApp, at| crate::tools::type_tool::host::LayerHost::new(app, LayerId(id)).caret(at, CaretAffinity::Downstream).unwrap().top.y;
    let initial = caret_top(h.state_mut(), 4);
    let neighbor = caret_top(h.state_mut(), 3);
    press(&mut h, Modifiers::SHIFT | Modifiers::ALT, Key::ArrowUp);
    let raised = caret_top(h.state_mut(), 4);
    assert!(raised < initial, "{baseline}: the caret rises before typing X");
    assert_eq!(caret_top(h.state_mut(), 3), neighbor, "{baseline}: the caret before D stays put");
    assert_eq!(runs(&h, id), vec![("ABCDEFGH\nIJKLMNOP".into(), 48.0, 0.0, None)], "existing text keeps baseline shift 0");

    crate::tools::type_tool::host::type_text(h.state_mut(), "X");
    assert!((caret_top(h.state_mut(), 5) - raised).abs() < 0.001, "{baseline}: typing X keeps the displayed baseline");
    let after_x = runs(&h, id);
    assert_eq!(after_x.len(), 3, "X has its own run: {after_x:?}");
    assert_eq!(after_x[0].0, "ABCD");
    assert_eq!(after_x[0].2, 0.0);
    assert_eq!(after_x[1].0, "X");
    assert_eq!(after_x[1].2, 1.0, "one press shifts X up by 1 pt, as measured");
    let up = after_x[1].2;
    assert_eq!(after_x[2].0, "EFGH\nIJKLMNOP");
    assert_eq!(after_x[2].2, 0.0);

    // Step down twice at the new caret and type Y: Y drops below 0 while X keeps its positive shift.
    press(&mut h, Modifiers::SHIFT | Modifiers::ALT, Key::ArrowDown);
    press(&mut h, Modifiers::SHIFT | Modifiers::ALT, Key::ArrowDown);
    let lowered = caret_top(h.state_mut(), 5);
    assert!(lowered > initial, "{baseline}: the caret drops below its original baseline before typing Y");
    crate::tools::type_tool::host::type_text(h.state_mut(), "Y");
    super::commit(h.state_mut());
    assert!((caret_top(h.state_mut(), 6) - lowered).abs() < 0.001, "{baseline}: the caret matches Y's committed baseline");
    let after_y = runs(&h, id);
    assert_eq!(after_y.len(), 4, "X and Y each have their own shift: {after_y:?}");
    assert_eq!(after_y[1].2, up, "X keeps its shift");
    assert_eq!(after_y[2].0, "Y");
    assert_eq!(after_y[2].2, -1.0, "two presses down from +1 give Y -1 pt");
    assert_eq!(after_y[3].2, 0.0, "rest of the text stays at zero");
}

#[test]
fn bare_caret_metric_keys_keep_the_other_metric_outside_the_authored_range() {
    let cases = [
        (Modifiers::COMMAND | Modifiers::SHIFT, Key::Period, (48.0, 5001.0), (49.0, 5001.0)),
        (Modifiers::SHIFT | Modifiers::ALT, Key::ArrowUp, (1536.0, 0.0), (1536.0, 1.0)),
    ];
    for (mods, key, (size, shift), (new_size, new_shift)) in cases {
        let (mut h, id) = harness();
        h.state_mut()
            .session
            .edit("Imported type metrics", |doc, _| {
                let LayerContent::Text(t) = &mut doc.layer_mut(LayerId(id)).unwrap().content else { panic!("text layer") };
                t.runs = t.char_runs();
                t.runs[0].style.size_pt = size;
                t.runs[0].style.baseline_shift_pt = shift;
                t.sync_summary();
                Ok(())
            })
            .unwrap();
        edit_at_caret(&mut h, 4);
        press(&mut h, mods, key);
        assert_eq!(runs(&h, id), vec![("ABCDEFGH\nIJKLMNOP".into(), size, shift, None)]);
        crate::tools::type_tool::host::type_text(h.state_mut(), "X");
        super::commit(h.state_mut());
        assert_eq!(
            runs(&h, id),
            vec![("ABCD".into(), size, shift, None), ("X".into(), new_size, new_shift, None), ("EFGH\nIJKLMNOP".into(), size, shift, None)]
        );
    }
}

#[test]
fn bare_caret_leading_keeps_doing_nothing() {
    let (mut h, id) = harness();
    edit_at_caret(&mut h, 4);

    press(&mut h, Modifiers::ALT, Key::ArrowDown);
    press(&mut h, Modifiers::ALT, Key::ArrowUp);
    assert!(h.state().ui.type_insertion_style.is_none(), "leading sets no pending style");
    crate::tools::type_tool::host::type_text(h.state_mut(), "X");
    super::commit(h.state_mut());
    assert_eq!(runs(&h, id), vec![("ABCDXEFGH\nIJKLMNOP".into(), 48.0, 0.0, None)], "auto leading stays untouched");
}
