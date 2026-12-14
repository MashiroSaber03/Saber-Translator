//! #18147: the app's document-unit ConstraintFields path paints value and unit.

use super::constraint_fields;
use crate::PhotocraftApp;
use craft::host::{AppInfo, Host};
use craft::ui::bars::{Bar, BarKind};
use craft::ui::contract::ShowContainer as _;
use craft::ui::testing::{Fixture, Target};
use egui::{Key, Modifiers};
use photocraft_engine::prefs::Unit;
use serde_json::json;
use std::{cell::RefCell, rc::Rc, sync::Arc};

fn rig(style: &str, unit: Unit, locale: &str) -> (Fixture, Rc<RefCell<Box<PhotocraftApp>>>) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 200, "height": 100})).unwrap();
    assert_eq!(app.session.active().unwrap().doc.resolution_dpi, 72.0);
    let o = &mut app.ui.tool_options;
    o.marquee_style = style.into();
    o.marquee_unit = unit.name().into();
    (o.marquee_width, o.marquee_height) = if style == "fixedRatio" { (2.0, 1.0) } else { (100.0, 50.0) };
    let app = Rc::new(RefCell::new(app));
    let shown = app.clone();
    let mut fixture = Fixture::new(move |ui| {
        Bar::new("Options", BarKind::Options).show(ui, |ui, _| constraint_fields(&mut shown.borrow_mut(), ui, true));
    });
    let catalogs = if locale == "en" { Vec::new() } else { vec![(locale.to_owned(), String::new(), String::new())] };
    let (i18n, problems) = craft::i18n::I18n::from_owned(catalogs, &[locale]);
    assert!(problems.is_empty(), "{problems:?}");
    i18n.set_format(craft::i18n::Format::from_tag(locale));
    fixture.host(Arc::new(Host::builder(AppInfo { id: "marquee-unit-test", name: "Marquee unit test", version: "0" }).i18n(Arc::new(i18n)).build()));
    fixture.room(egui::vec2(900.0, 80.0)).settle();
    (fixture, app)
}

fn assert_field(fixture: &Fixture, field: &Target, value: &str, unit: Option<&str>) {
    let texts: Vec<_> = fixture.texts().iter().filter(|text| field.rect.contains(text.rect.center())).collect();
    let number = texts.iter().find(|text| text.text == value).expect("visible numeric value");
    if let Some(unit) = unit {
        let suffix = texts.iter().find(|text| text.text == unit).expect("visible unit inside the same field");
        assert!(number.rect.right() <= suffix.rect.left(), "unit follows the value");
    } else {
        assert_eq!(texts.len(), 1, "ratio has only its plain number");
    }
}

#[test]
fn fixed_size_shows_pixels_document_percent_and_four_place_inches() {
    for (unit, width, height, suffix) in [(Unit::Pixels, "100", "50", "px"), (Unit::Percent, "50", "50", "%"), (Unit::Inches, "1.3889", "0.6944", "in")] {
        let (fixture, _) = rig("fixedSize", unit, "en");
        assert_field(&fixture, &fixture.by_label("Width").unwrap(), width, Some(suffix));
        assert_field(&fixture, &fixture.by_label("Height").unwrap(), height, Some(suffix));
    }
}

#[test]
fn localized_inch_display_and_rounded_commit_keep_the_exact_stored_pixels() {
    let (mut fixture, app) = rig("fixedSize", Unit::Inches, "de");
    let width = fixture.by_label("Width").unwrap();
    assert_field(&fixture, &width, "1,3889", Some("in"));
    fixture.click(&width).key(Key::A, Modifiers::COMMAND).type_text("1,3889 in").key(Key::Enter, Modifiers::NONE).settle();
    {
        let app = app.borrow();
        assert_eq!((app.ui.tool_options.marquee_width, app.ui.tool_options.marquee_height), (100.0, 50.0));
        assert_eq!(app.ui.tool_options.marquee_unit, Unit::Inches.name());
    }

    // Rejection also leaves 100x50 unchanged. An expression waits for commit, so live typing cannot satisfy this control.
    let width = fixture.by_label("Width").unwrap();
    fixture.click(&width).key(Key::A, Modifiers::COMMAND).type_text("2,5 in * 1").settle();
    assert_eq!(app.borrow().ui.tool_options.marquee_width, 100.0, "the expression is not applied provisionally");
    fixture.key(Key::Enter, Modifiers::NONE).settle();
    let app = app.borrow();
    assert_eq!((app.ui.tool_options.marquee_width, app.ui.tool_options.marquee_height), (180.0, 50.0), "the accepted 2.5 inches at 72 ppi changes Width");
    assert_eq!(app.ui.tool_options.marquee_unit, Unit::Inches.name(), "committing a value keeps the selected unit");
}

#[test]
fn fixed_ratio_keeps_plain_numbers_even_when_size_units_are_inches() {
    let (fixture, _) = rig("fixedRatio", Unit::Inches, "en");
    assert_field(&fixture, &fixture.by_label("Width").unwrap(), "2", None);
    assert_field(&fixture, &fixture.by_label("Height").unwrap(), "1", None);
}
