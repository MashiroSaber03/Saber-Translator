//! #16811: Feather input in a local formatting host, through real selection controls and their engine handoff.
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use craft::behavior::geometry::SelectionOperation;
use craft::behavior::kurbo::Rect;
use craft::host::{AppInfo, Host};
use craft::i18n::{Digits, I18n, Region};
use craft::imaging::ui::select::SelectionShape;
use craft::ui::bars::{Bar, BarKind};
use craft::ui::buttons::Button;
use craft::ui::contract::{Role, Show as _, ShowContainer as _};
use craft::ui::dialog::{HostedAlert, StackDialog};
use craft::ui::testing::{Fixture, Target};
use egui::{Key, Modifiers};
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::Tool;

type App = Rc<RefCell<Box<PhotocraftApp>>>;

fn rig(locale: &str, tool: Tool) -> (Fixture, App) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width":64,"height":48})).unwrap();
    app.ui.tool = tool;
    let app = Rc::new(RefCell::new(app));
    let shown = Rc::clone(&app);
    // Each fixture owns its format; changing a process-global app catalog would race other tests.
    let (i18n, _) = I18n::new(&[], &["en"]);
    i18n.set_region(&Region::from_tag(locale), Digits::Latin);
    let host = Host::builder(AppInfo { id: "photocraft-feather-test", name: "PhotoCraft", version: "0" }).i18n(Arc::new(i18n)).build();
    let mut f = Fixture::new(move |ui| {
        crate::i18n::with_language(crate::i18n::Lang::EN, || {
            let mut app = shown.borrow_mut();
            Bar::new("Options", BarKind::Options).show(ui, |ui, _| {
                super::members(&mut app, ui, tool);
            });
            Button::new("Next").show(ui);
            crate::dialogs::run(&mut app, ui);
        });
    });
    f.host(Arc::new(host)).room(egui::vec2(1200.0, 500.0)).settle();
    (f, app)
}

fn field(f: &Fixture) -> Target {
    f.by_role(Role::SPIN_BUTTON)
        .into_iter()
        .find(|n| f.tree().name_of(n.node).is_some_and(|name| name.trim_end_matches(':') == "Feather"))
        .expect("the Feather field")
}

fn type_value(f: &mut Fixture, text: &str, commit: Key) {
    let target = field(f);
    f.click(&target).key(Key::A, Modifiers::COMMAND).type_text(text).key(commit, Modifiers::NONE).settle();
}

fn value(app: &App) -> f32 {
    app.borrow().ui.tool_options.feather
}

fn near(app: &App, expected: f32) {
    assert!((value(app) - expected).abs() < 0.0001, "Feather {}, expected {expected}", value(app));
}

fn alert(app: &App) -> String {
    app.borrow().framework.dialogs.get::<HostedAlert>().expect("a real hosted alert").json_fields().unwrap()["message"].as_str().unwrap().to_owned()
}

fn dismiss(f: &mut Fixture, app: &App) {
    let ok = f.by_label("OK").expect("alert OK");
    f.click(&ok).settle();
    assert!(app.borrow().framework.dialogs.get::<HostedAlert>().is_none());
}

#[test]
fn comma_locale_keeps_tenths_and_the_existing_expression_grammar_with_pixel_suffixes() {
    let (mut f, app) = rig("de-DE", Tool::RectMarquee);
    for (text, expected) in [("2,5", 2.5), ("0,05", 0.1), ("0,15", 0.2), ("0,25", 0.3), ("999,99", 1000.0), ("3 px", 3.0), ("5 pixels", 5.0), ("2*3", 6.0)] {
        type_value(&mut f, text, Key::Enter);
        near(&app, expected);
        assert!(app.borrow().framework.dialogs.get::<HostedAlert>().is_none(), "valid pixel input {text}");
    }
}

#[test]
fn arrows_take_tenths_and_shift_arrows_take_whole_pixels_in_both_formats() {
    for locale in ["de-DE", "en-US"] {
        let (mut f, app) = rig(locale, Tool::RectMarquee);
        type_value(&mut f, "10", Key::Enter);
        f.click(&field(&f));
        for (key, modifiers, expected) in [
            (Key::ArrowUp, Modifiers::NONE, 10.1),
            (Key::ArrowDown, Modifiers::NONE, 10.0),
            (Key::ArrowUp, Modifiers::SHIFT, 11.0),
            (Key::ArrowDown, Modifiers::SHIFT, 10.0),
        ] {
            f.key(key, modifiers).settle();
            near(&app, expected);
        }
        assert!(app.borrow().framework.dialogs.get::<HostedAlert>().is_none());
    }
}

#[test]
fn out_of_range_commits_keep_the_nearest_value_without_an_alert() {
    // #19768: the current reference application clamps silently.
    for locale in ["de-DE", "en-US"] {
        let (mut f, app) = rig(locale, Tool::RectMarquee);
        for (text, expected) in [("-3", 0.0), ("1001", 1000.0)] {
            type_value(&mut f, text, Key::Enter);
            near(&app, expected);
            assert!(app.borrow().framework.dialogs.get::<HostedAlert>().is_none(), "{locale}: `{text}`");
        }
    }
}

#[test]
fn invalid_pixels_restore_the_previous_value_on_enter_or_focus_loss() {
    for commit in [Key::Enter, Key::Tab] {
        let (mut f, app) = rig("de-DE", Tool::Lasso);
        type_value(&mut f, "7,5", Key::Enter);
        // A period on a comma locale is #18132's case (measured later: 0 without an alert, though `1.000` groups to
        // 1000), and `50%` reads as 50 px since #19768: neither is pinned here.
        // Letters no unit holds are tool keys (#18133); `x` is a unit letter that makes no number.
        for text in ["x", "1 cm", "10 mm"] {
            type_value(&mut f, text, commit);
            near(&app, 7.5);
            let message = alert(&app);
            assert!(message.contains("previous value was kept") && message.contains("0,0"), "{message}");
            dismiss(&mut f, &app);
        }
    }
}

#[test]
fn the_ellipse_and_each_lasso_share_the_fractional_field_while_dot_grouping_is_preserved() {
    for tool in [Tool::EllipseMarquee, Tool::Lasso, Tool::PolygonLasso, Tool::MagneticLasso, Tool::SingleRowMarquee, Tool::SingleColumnMarquee] {
        let (mut f, app) = rig("de-DE", tool);
        type_value(&mut f, "2,5", Key::Enter);
        near(&app, 2.5);
    }
    let (mut f, app) = rig("en-US", Tool::RectMarquee);
    for (text, expected) in [("2.5", 2.5), ("1,000", 1000.0)] {
        type_value(&mut f, text, Key::Enter);
        near(&app, expected);
    }
}

#[test]
fn the_selection_commit_uses_the_fractional_radius_from_the_field() {
    let (mut f, app) = rig("de-DE", Tool::RectMarquee);
    type_value(&mut f, "2,5", Key::Enter);
    crate::canvas::tools::selection::run_commit(
        &mut app.borrow_mut(),
        Tool::RectMarquee,
        SelectionShape::Rectangle(Rect::new(8.0, 8.0, 28.0, 24.0)),
        SelectionOperation::New,
    );
    let got = app.borrow().session.active().unwrap().doc.selection.clone();
    let mut expected = photocraft_engine::Session::new();
    expected.execute("file.new", json!({"width":64,"height":48})).unwrap();
    let params = json!({"x":8,"y":8,"width":20,"height":16,"mode":"replace","ellipse":false,"antiAlias":true,"feather":2.5});
    expected.execute("select.rect", params.clone()).unwrap();
    assert!(got == expected.active().unwrap().doc.selection, "the tool handoff preserves the fractional radius");
    let mut sharp = params;
    sharp["feather"] = json!(0.0);
    expected.execute("select.rect", sharp).unwrap();
    assert!(got != expected.active().unwrap().doc.selection, "the radius changes the resulting selection");
}
