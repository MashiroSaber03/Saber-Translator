//! #18132: the marquee and lasso Feather field reads `1e2`, an emptied field and, on a comma locale, a number written
//! with a period as the reference application does, through the real options bar.
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use craft::host::{AppInfo, Host};
use craft::i18n::{Digits, I18n, Region};
use craft::ui::bars::{Bar, BarKind};
use craft::ui::contract::{Role, ShowContainer as _};
use craft::ui::dialog::HostedAlert;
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
    let host = Host::builder(AppInfo { id: "photocraft-feather-entry-test", name: "PhotoCraft", version: "0" }).i18n(Arc::new(i18n)).build();
    let mut f = Fixture::new(move |ui| {
        crate::i18n::with_language(crate::i18n::Lang::EN, || {
            let mut app = shown.borrow_mut();
            Bar::new("Options", BarKind::Options).show(ui, |ui, _| {
                super::members(&mut app, ui, tool);
            });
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

/// Selects the field's text, types `text` (an empty `text` deletes the selection) and presses Enter.
fn enter(f: &mut Fixture, text: &str) {
    let target = field(f);
    f.click(&target).key(Key::A, Modifiers::COMMAND);
    if text.is_empty() {
        f.key(Key::Delete, Modifiers::NONE);
    } else {
        f.type_text(text);
    }
    f.key(Key::Enter, Modifiers::NONE).settle();
}

fn feather(app: &App) -> f32 {
    app.borrow().ui.tool_options.feather
}

fn alerted(app: &App) -> bool {
    app.borrow().framework.dialogs.get::<HostedAlert>().is_some()
}

/// Commits `text` over a Feather of 7 and returns what the field kept, with no alert.
fn from_seven(f: &mut Fixture, app: &App, text: &str) -> f32 {
    enter(f, "7");
    assert!((feather(app) - 7.0).abs() < 1e-4, "the start value");
    enter(f, text);
    assert!(!alerted(app), "{text:?} commits without a message");
    feather(app)
}

#[test]
fn an_exponent_scales_the_number() {
    let (mut f, app) = rig("de-DE", Tool::RectMarquee);
    for (text, expected) in [("1e2", 100.0), ("2,5E1", 25.0), ("5e-1", 0.5)] {
        let got = from_seven(&mut f, &app, text);
        assert!((got - expected).abs() < 1e-4, "{text}: Feather {got}, expected {expected}");
    }
}

#[test]
fn an_emptied_field_commits_zero() {
    let (mut f, app) = rig("de-DE", Tool::RectMarquee);
    assert!(from_seven(&mut f, &app, "") < 1e-4, "an empty commit is 0");
}

#[test]
fn a_period_on_a_comma_locale_reads_as_zero() {
    let (mut f, app) = rig("de-DE", Tool::RectMarquee);
    for text in ["0.5", "2.5", "2.55"] {
        assert!(from_seven(&mut f, &app, text) < 1e-4, "{text} reads as 0");
    }
}

#[test]
fn pixel_suffixes_and_the_cases_not_measured_keep_their_reading() {
    let (mut f, app) = rig("de-DE", Tool::RectMarquee);
    for (text, expected) in [("12px", 12.0), ("4,5px", 4.5)] {
        let got = from_seven(&mut f, &app, text);
        assert!((got - expected).abs() < 1e-4, "{text}: Feather {got}, expected {expected}");
    }
    // Text that is no number still alerts and keeps the old value. (`abc` is a tool key, #18133; `x` is a unit letter.)
    enter(&mut f, "7");
    enter(&mut f, "x");
    assert!(alerted(&app) && (feather(&app) - 7.0).abs() < 1e-4, "x keeps 7 with a message");

    // A decimal-dot locale was not measured: a period stays its decimal separator.
    let (mut f, app) = rig("en-US", Tool::RectMarquee);
    let got = from_seven(&mut f, &app, "2.5");
    assert!((got - 2.5).abs() < 1e-4, "en-US 2.5: Feather {got}");
}

#[test]
fn the_ellipse_and_the_lassos_read_the_same_way() {
    for tool in [Tool::EllipseMarquee, Tool::Lasso, Tool::PolygonLasso, Tool::MagneticLasso] {
        let (mut f, app) = rig("de-DE", tool);
        assert!((from_seven(&mut f, &app, "1e2") - 100.0).abs() < 1e-4, "{tool:?}: 1e2");
        assert!(from_seven(&mut f, &app, "") < 1e-4, "{tool:?}: empty");
        assert!(from_seven(&mut f, &app, "0.5") < 1e-4, "{tool:?}: 0.5");
    }
}
