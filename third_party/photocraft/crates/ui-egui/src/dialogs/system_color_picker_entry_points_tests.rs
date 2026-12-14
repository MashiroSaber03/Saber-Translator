//! With the system colour picker chosen in Preferences, every Color Picker opener opens the operating system's dialog
//! on the colour it would show, and the dialog's OK sets what the app's own picker would set (#19868). A fake stands
//! in for the operating system: it keeps each dialog's starting colour and answers for it.

use craft::color_ui::ui::ColorPickerDialog;
use craft::imaging::ui::layer_style::HostedLayerStyle;
use craft::ui::dialog::DialogId;
use egui::vec2;
use egui_kittest::{Harness, kittest::Queryable};
use serde_json::json;

use super::Answer;
use crate::PhotocraftApp;
use crate::color_picker_ui;

/// The whole app on a 160 x 120 document, with `setup` run on the session first. `system`: the system picker is
/// chosen in Preferences.
fn app_harness(system: bool, setup: impl FnOnce(&mut photocraft_engine::Session) + 'static) -> Harness<'static, Box<PhotocraftApp>> {
    let mut session = photocraft_engine::Session::new();
    session.execute("file.new", json!({"width":160,"height":120})).unwrap();
    setup(&mut session);
    let mut h = Harness::builder().with_size(vec2(1440.0, 900.0)).with_max_steps(64).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        PhotocraftApp::with_context(cc.egui_ctx.clone(), session, Default::default())
    });
    let picker = if system { "system" } else { "adobe" };
    h.state_mut().run("prefs.set", json!({"values": {"general.colorPicker": picker}})).unwrap();
    h.state_mut().system_picks.fake = Some(Vec::new());
    h.run_steps(8);
    h
}

/// The starting colours of the system dialogs opened so far.
fn asked(h: &Harness<'static, Box<PhotocraftApp>>) -> Vec<[u8; 3]> {
    h.state().system_picks.fake.as_ref().map(|fake| fake.iter().map(|(start, _)| *start).collect()).unwrap_or_default()
}

/// The last system dialog answers `answer`, and the app runs a few passes.
fn answer(h: &mut Harness<'static, Box<PhotocraftApp>>, answer: Answer) {
    let (_, sender) = h.state().system_picks.fake.as_ref().and_then(|fake| fake.last()).expect("a system dialog is open");
    sender.send(answer).expect("the app waits for the answer");
    h.run_steps(4);
}

/// The app's own picker is drawn.
fn own_picker_shown(h: &Harness<'static, Box<PhotocraftApp>>) -> bool {
    h.query_by_label("Only Web Colors").is_some()
}

fn picker_open(h: &Harness<'static, Box<PhotocraftApp>>, id: DialogId) -> bool {
    h.state().framework.dialogs.get_by_id::<ColorPickerDialog>(id).is_some()
}

fn rgb8(c: [f32; 4]) -> [u8; 3] {
    [c[0], c[1], c[2]].map(|v| (v * 255.0).round() as u8)
}

/// The open Layer Style dialog's draft style.
fn layer_style_draft(app: &PhotocraftApp, parent: DialogId) -> craft::imaging::layer_style::LayerStyle {
    app.framework.dialogs.get_by_id::<HostedLayerStyle>(parent).expect("the Layer Style dialog is open").draft().style.clone()
}

fn history_len(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

/// The toolbar's foreground and background swatches: the system dialog opens on the colour, draws none of the app's
/// own picker, and OK sets the picked colour with no history state; Cancel keeps the old colour.
#[test]
fn tool_colours_open_the_system_dialog_and_ok_sets_the_picked_colour() {
    for (target, role) in [("foreground", 0), ("background", 1)] {
        for ok in [true, false] {
            let mut h = app_harness(true, |_| {});
            let before = { if role == 0 { h.state().session.tools.foreground } else { h.state().session.tools.background } };
            let history = history_len(h.state());
            let id = color_picker_ui::open(h.state_mut(), target);
            h.run_steps(4);
            assert_eq!(asked(&h), vec![rgb8(before)], "{target}: the system dialog opens on the colour");
            assert!(picker_open(&h, id) && !own_picker_shown(&h), "{target}: the own picker stands aside");
            answer(&mut h, Ok(ok.then_some([10, 200, 50])));
            let now = if role == 0 { h.state().session.tools.foreground } else { h.state().session.tools.background };
            let want = if ok { [10, 200, 50] } else { rgb8(before) };
            assert_eq!(rgb8(now), want, "{target}: OK {ok}");
            assert!(!picker_open(&h, id), "{target}: the answer closes the picker");
            assert_eq!(history_len(h.state()), history, "{target}: no history state");
        }
    }
}

/// A CMYK-picked foreground: the system dialog knows RGB only, so its OK stores the colour as RGB without inks.
#[test]
fn a_cmyk_colour_comes_back_as_rgb() {
    let mut h = app_harness(true, |_| {});
    h.state_mut().run("tools.setColors", json!({"foreground": [0.97, 0.58, 0.11], "foregroundCmyk": [0.0, 0.5, 1.0, 0.0]})).unwrap();
    assert!(h.state().session.tools.picked_role_cmyk(0).is_some(), "the foreground starts with inks");
    color_picker_ui::open(h.state_mut(), "foreground");
    h.run_steps(4);
    answer(&mut h, Ok(Some([10, 200, 50])));
    assert_eq!(rgb8(h.state().session.tools.foreground), [10, 200, 50]);
    assert_eq!(h.state().session.tools.picked_role_cmyk(0), None, "no inks are kept for the picked colour");
}

/// The Type options bar's swatch (a command target): OK in the system dialog colours the text with the same history
/// state the own picker adds.
#[test]
fn the_text_swatch_sets_the_text_colour_with_the_own_pickers_history_name() {
    let mut names = Vec::new();
    for system in [false, true] {
        let layer = std::rc::Rc::new(std::cell::Cell::new(0));
        let created = layer.clone();
        let mut h = app_harness(system, move |session| {
            let reply = session.execute("type.create", json!({"text":"Hello","color":"#000000","size":24,"x":10,"y":60})).unwrap();
            created.set(reply["layer"].as_u64().unwrap());
        });
        h.state_mut().ui.tool = crate::state::Tool::Type;
        h.run_steps(4);
        h.get_all_by_role_and_label(egui::accesskit::Role::ColorWell, "Text color").next().expect("the text swatch").click();
        h.run_steps(6);
        if system {
            assert_eq!(asked(&h), vec![[0, 0, 0]], "the swatch opens the system dialog on the text colour");
            answer(&mut h, Ok(Some([255, 0, 0])));
        } else {
            let picker = color_picker_ui::top(h.state()).expect("the own picker opens");
            color_picker_ui::testing::set_color(h.state_mut(), picker, "#ff0000");
            h.run_steps(2);
            h.get_by_label("OK").click();
            h.run_steps(4);
        }
        let st = h.state().session.active().unwrap();
        let photocraft_doc::LayerContent::Text(text) = &st.doc.layer(photocraft_doc::LayerId(layer.get())).unwrap().content else { panic!("not text") };
        assert_eq!(text.color.to_rgba8(), [255, 0, 0, 255], "system {system}");
        names.push(st.history.undo_label().map(str::to_owned));
    }
    assert!(names[0].is_some() && names[0] == names[1], "the same history state either way: {names:?}");
}

/// A Layer Style colour chip: OK sets the draft's colour and the Layer Style dialog stays open; a Cancel of the
/// system dialog leaves the draft.
#[test]
fn a_layer_style_colour_returns_to_the_layer_style_dialog() {
    for ok in [true, false] {
        let mut h = app_harness(true, |_| {});
        let parent = crate::layer_style::open(h.state_mut(), Some("colorOverlay")).expect("the Layer Style dialog opens");
        h.run_steps(4);
        let before = layer_style_draft(h.state(), parent);
        crate::dialogs::layer_style::color_picker::open(h.state_mut(), parent.value(), "fx1", "color", None).expect("the picker opens");
        h.run_steps(4);
        assert_eq!(asked(&h).len(), 1, "the chip opens the system dialog");
        answer(&mut h, Ok(ok.then_some([10, 200, 50])));
        let draft = layer_style_draft(h.state(), parent);
        assert!(h.state().framework.dialogs.stack().contains(parent), "OK {ok}: the Layer Style dialog stays open");
        assert_eq!(draft != before, ok, "OK {ok}: only OK changes the draft");
    }
}

/// Character Style Options' colour: OK in the system dialog sets the style's colour.
#[test]
fn a_text_style_colour_opens_the_system_dialog() {
    let style = std::rc::Rc::new(std::cell::Cell::new(0));
    let created = style.clone();
    let mut h = app_harness(true, move |session| {
        let layer = session.execute("type.create", json!({"x":10,"y":55,"text":"Shared color","size":30})).unwrap()["layer"].as_u64().unwrap();
        let id = session.execute("type.characterStyle.new", json!({"fromSelection":false,"attrs":{"color":"#ff0000"}})).unwrap()["id"].as_u64().unwrap();
        session.execute("type.characterStyle.apply", json!({"id":id,"layer":layer})).unwrap();
        created.set(u32::try_from(id).unwrap());
    });
    let kind = crate::type_panels_ui::color_picker::Kind::Character;
    crate::type_panels_ui::color_picker::open(h.state_mut(), kind, style.get()).expect("the text style picker opens");
    h.run_steps(4);
    assert_eq!(asked(&h), vec![[255, 0, 0]], "the system dialog opens on the style's colour");
    answer(&mut h, Ok(Some([0, 0, 255])));
    let st = h.state().session.active().unwrap();
    let attrs = &st.doc.text_styles.char_style(style.get()).expect("the style").attrs;
    let color: photocraft_doc::Color = serde_json::from_value(attrs["color"].clone()).expect("a colour");
    assert_eq!(color.to_rgb().map(|v| (v * 255.0).round() as u8), [0, 0, 255]);
}

/// With the own picker chosen nothing changes: the picker is drawn and no system dialog opens.
#[test]
fn the_own_picker_stays_as_it_is() {
    let mut h = app_harness(false, |_| {});
    color_picker_ui::open(h.state_mut(), "foreground");
    h.run_steps(6);
    assert!(own_picker_shown(&h), "the own picker is drawn");
    assert!(asked(&h).is_empty(), "no system dialog opens");
}

/// A system dialog that cannot open shows the own picker in its place and says so.
#[test]
fn a_system_dialog_that_cannot_open_shows_the_own_picker() {
    let mut h = app_harness(true, |_| {});
    let id = color_picker_ui::open(h.state_mut(), "foreground");
    h.run_steps(4);
    assert!(h.state().dialog_dropper.is_none(), "the system dialog does not sample the canvas");
    answer(&mut h, Err("no dialog".into()));
    h.run_steps(4);
    assert!(picker_open(&h, id) && own_picker_shown(&h), "the own picker is shown instead");
    assert!(h.state().dialog_dropper.is_some(), "and samples the canvas as the own picker does");
    assert!(h.state().ui.status_error, "the status line says the system picker could not open");
}

/// An answer for a picker that closed meanwhile (its Layer Style dialog was cancelled) changes nothing.
#[test]
fn an_answer_for_a_closed_picker_is_dropped() {
    let mut h = app_harness(true, |_| {});
    let parent = crate::layer_style::open(h.state_mut(), Some("colorOverlay")).expect("the Layer Style dialog opens");
    h.run_steps(4);
    crate::dialogs::layer_style::color_picker::open(h.state_mut(), parent.value(), "fx1", "color", None).expect("the picker opens");
    h.run_steps(4);
    let ctx = h.state().ctx().clone();
    h.state_mut().framework.dialogs.cancel_by_id(&ctx, parent);
    h.run_steps(4);
    let fg = h.state().session.tools.foreground;
    // The app may have stopped listening already (the picker is gone); the late answer must change nothing either way.
    let (_, sender) = h.state().system_picks.fake.as_ref().and_then(|fake| fake.last()).expect("a system dialog was opened");
    let _ = sender.send(Ok(Some([1, 2, 3])));
    h.run_steps(4);
    assert_eq!(h.state().session.tools.foreground, fg);
    assert!(h.state().framework.dialogs.stack().top().is_none(), "no dialog is left open");
}

/// A picker that closes while its system dialog is still open is not waited for: the app stops looking for the
/// answer, so it schedules no more repaints for it.
#[test]
fn a_closed_pickers_open_system_dialog_is_not_waited_for() {
    let mut h = app_harness(true, |_| {});
    let parent = crate::layer_style::open(h.state_mut(), Some("colorOverlay")).expect("the Layer Style dialog opens");
    h.run_steps(4);
    crate::dialogs::layer_style::color_picker::open(h.state_mut(), parent.value(), "fx1", "color", None).expect("the picker opens");
    h.run_steps(4);
    assert!(!h.state().system_picks.pending.is_empty(), "the app waits for the system dialog");
    let ctx = h.state().ctx().clone();
    h.state_mut().framework.dialogs.cancel_by_id(&ctx, parent);
    h.run_steps(4);
    assert!(h.state().system_picks.pending.is_empty(), "the app still waits for a closed picker's system dialog");
}
