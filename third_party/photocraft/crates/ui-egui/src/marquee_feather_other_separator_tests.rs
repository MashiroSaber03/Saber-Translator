//! #19768: the marquee and lasso Feather field reads a number written with the other decimal mark as 0 px and `50%`
//! as 50 px, with no alert, in a dot region and in a comma region. Each fixture sets its own region, so the machine's
//! locale does not matter.
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use craft::host::{AppInfo, Host};
use craft::i18n::{Digits, I18n, Region};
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

/// A dot region and a comma region.
const DOT: &str = "en-US";
const COMMA: &str = "de-DE";

fn rig(locale: &str, tool: Tool) -> (Fixture, App) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width":64,"height":48})).unwrap();
    app.ui.tool = tool;
    let app = Rc::new(RefCell::new(app));
    let shown = Rc::clone(&app);
    let (i18n, _) = I18n::new(&[], &["en"]);
    i18n.set_region(&Region::from_tag(locale), Digits::Latin);
    let host = Host::builder(AppInfo { id: "photocraft-feather-separator-test", name: "PhotoCraft", version: "0" }).i18n(Arc::new(i18n)).build();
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

fn type_value(f: &mut Fixture, text: &str) {
    let target = field(f);
    f.click(&target).key(Key::A, Modifiers::COMMAND).type_text(text).key(Key::Enter, Modifiers::NONE).settle();
}

fn feather(app: &App) -> f32 {
    app.borrow().ui.tool_options.feather
}

fn alert(app: &App) -> Option<String> {
    app.borrow().framework.dialogs.get::<HostedAlert>().map(|alert| alert.json_fields().unwrap()["message"].as_str().unwrap_or_default().to_owned())
}

/// Types `text` from 10 px into a fresh `tool` bar in `locale`; the Feather that results and any alert.
fn from_ten(locale: &str, tool: Tool, text: &str) -> (f32, Option<String>) {
    let (mut f, app) = rig(locale, tool);
    type_value(&mut f, "10");
    assert_eq!(feather(&app), 10.0, "{locale}: 10 px to start from");
    type_value(&mut f, text);
    (feather(&app), alert(&app))
}

fn check(locale: &str, tool: Tool, text: &str, expected: f32) {
    let (got, alert) = from_ten(locale, tool, text);
    assert!((got - expected).abs() < 0.0001, "{locale} {tool:?}: `{text}` gave {got} px, expected {expected} px");
    assert!(alert.is_none(), "{locale} {tool:?}: `{text}` raised an alert: {alert:?}");
}

#[test]
fn the_other_decimal_mark_gives_zero_pixels_without_an_alert() {
    for text in ["2,5", "12,50", "0,1"] {
        check(DOT, Tool::RectMarquee, text, 0.0);
    }
    for text in ["2.5", "12.50", "0.1"] {
        check(COMMA, Tool::RectMarquee, text, 0.0);
    }
}

#[test]
fn a_percent_sign_reads_as_pixels_without_an_alert() {
    for locale in [DOT, COMMA] {
        check(locale, Tool::RectMarquee, "50%", 50.0);
    }
}

#[test]
fn a_thousands_mark_before_three_digits_and_the_range_ends_stay_silent() {
    check(DOT, Tool::RectMarquee, "1,000", 1000.0);
    check(DOT, Tool::RectMarquee, "1,001", 1000.0);
    check(COMMA, Tool::RectMarquee, "1.000", 1000.0);
    for locale in [DOT, COMMA] {
        check(locale, Tool::RectMarquee, "-3", 0.0);
        check(locale, Tool::RectMarquee, "1001", 1000.0);
    }
}

#[test]
fn the_regions_own_decimal_mark_keeps_tenths() {
    for (text, expected) in [("2.5", 2.5), ("0.05", 0.1), ("0.15", 0.2), ("0.04", 0.0), ("999.99", 1000.0), ("2.5 px", 2.5)] {
        check(DOT, Tool::RectMarquee, text, expected);
    }
    check(COMMA, Tool::RectMarquee, "2,5", 2.5);
}

#[test]
fn the_elliptical_marquee_and_the_lassos_read_the_same_way() {
    for tool in [Tool::EllipseMarquee, Tool::Lasso, Tool::PolygonLasso, Tool::MagneticLasso] {
        check(DOT, tool, "2,5", 0.0);
        check(COMMA, tool, "2.5", 0.0);
        check(DOT, tool, "50%", 50.0);
    }
}

#[test]
fn grouping_counts_digits_of_any_script() {
    // The reader reads Arabic-Indic digits, so a thousands mark between them groups as it does between ASCII digits.
    check(DOT, Tool::RectMarquee, "\u{661},\u{660}\u{660}\u{660}", 1000.0);
    check(COMMA, Tool::RectMarquee, "\u{661}.\u{660}\u{660}\u{660}", 1000.0);
    // One number mixing two digit sets stays refused, as the reader refuses it.
    let (got, _) = from_ten(DOT, Tool::RectMarquee, "\u{661},0\u{660}\u{660}");
    assert_eq!(got, 10.0, "mixed digit sets keep the previous value");
}

#[test]
fn unmeasured_letters_keep_the_previous_value_and_the_alert() {
    // Letters no unit holds are tool keys (#18133); `x` is a unit letter that makes no number.
    for locale in [DOT, COMMA] {
        let (got, alert) = from_ten(locale, Tool::RectMarquee, "x");
        assert_eq!(got, 10.0, "{locale}: `x` keeps the previous value");
        assert!(alert.is_some_and(|message| message.contains("previous value was kept")), "{locale}: `x` keeps its alert");
    }
}

/// Not measured in the reference application. The field drops spaces before it reads, so `1, 000` reads as `1,000`
/// (1000 px, as on main in a dot region).
#[test]
fn a_space_after_the_thousands_mark_is_dropped() {
    check(DOT, Tool::RectMarquee, "1, 000", 1000.0);
    check(COMMA, Tool::RectMarquee, "1. 000", 1000.0);
}

/// Not measured in the reference application. Grouped digits after an operator act on the value the edit started
/// from, as main read `*1,000` in a dot region (500 px from 0.5 px).
#[test]
fn an_operator_before_grouped_digits_acts_on_the_starting_value() {
    for (locale, start, text, expected) in [(DOT, "0.5", "*1,000", 500.0), (COMMA, "0,5", "*1.000", 500.0), (DOT, "500", "/1,000", 0.5)] {
        let (mut f, app) = rig(locale, Tool::RectMarquee);
        type_value(&mut f, start);
        type_value(&mut f, text);
        assert!((feather(&app) - expected).abs() < 0.0001, "{locale}: `{text}` from {start} gave {} px, expected {expected} px", feather(&app));
        assert!(alert(&app).is_none(), "{locale}: `{text}` raised an alert: {:?}", alert(&app));
    }
}

/// Not measured in the reference application: `50 %` with a space before the percent sign keeps main's reading. Main
/// refuses it, so the previous value stays and the alert shows; only `50%` reads as 50 px.
#[test]
fn a_space_before_the_percent_sign_is_refused_as_on_main() {
    for locale in [DOT, COMMA] {
        let (got, alert) = from_ten(locale, Tool::RectMarquee, "50 %");
        assert_eq!(got, 10.0, "{locale}: `50 %` keeps the previous value");
        assert!(alert.is_some_and(|message| message.contains("previous value was kept")), "{locale}: `50 %` keeps its alert");
    }
}

/// An operator before a number written with the other decimal mark is one more use of that mark: 0 px, no alert.
#[test]
fn an_operator_before_the_other_decimal_mark_gives_zero_pixels() {
    for text in ["*2,5", "/2,5"] {
        check(DOT, Tool::RectMarquee, text, 0.0);
    }
    for text in ["*2.5", "/2.5"] {
        check(COMMA, Tool::RectMarquee, text, 0.0);
    }
}

/// Not measured in the reference application: a signed percentage stays refused, as on main.
#[test]
fn a_signed_percentage_is_refused_as_on_main() {
    for locale in [DOT, COMMA] {
        for text in ["+50%", "-50%"] {
            let (got, alert) = from_ten(locale, Tool::RectMarquee, text);
            assert_eq!(got, 10.0, "{locale}: `{text}` keeps the previous value");
            assert!(alert.is_some_and(|message| message.contains("previous value was kept")), "{locale}: `{text}` keeps its alert");
        }
    }
}

/// Not measured in the reference application. A lone zero before the other mark keeps main's reading: in a comma
/// region `0.125` is a number written with a period, which is 0 (as `0.5` is, #18132), not 0.125 and not 125; in a
/// dot region `0,125` stays 0.125 (0.1 px), as main's reader read it.
#[test]
fn a_lone_zero_before_the_other_mark_reads_as_on_main() {
    check(COMMA, Tool::RectMarquee, "0.125", 0.0);
    check(DOT, Tool::RectMarquee, "0,125", 0.1);
    // Other leading digits still group.
    check(COMMA, Tool::RectMarquee, "1.000", 1000.0);
}
