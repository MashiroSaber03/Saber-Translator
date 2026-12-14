//! #18148: the marquee's Fixed Ratio Width and Height take up to 999.999 and keep the value rounded to 3 decimals,
//! so the drag (which reads the stored tool options) uses what the field shows. Through the real options bar, the
//! automation `ui.set` and a reload of saved options.
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use craft::host::{AppInfo, Host};
use craft::i18n::{Digits, I18n, Region};
use craft::ui::bars::{Bar, BarKind};
use craft::ui::contract::{Role, ShowContainer as _};
use craft::ui::testing::{Fixture, Target};
use egui::{Key, Modifiers};
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::Tool;

type App = Rc<RefCell<Box<PhotocraftApp>>>;

/// The Rectangular Marquee's options bar in Fixed Ratio 1 : 1, under an English format so "." is the decimal symbol
/// whatever the machine's settings.
fn rig() -> (Fixture, App) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width":64,"height":48})).unwrap();
    app.ui.tool = Tool::RectMarquee;
    app.ui.tool_options.marquee_style = "fixedRatio".into();
    let app = Rc::new(RefCell::new(app));
    let shown = Rc::clone(&app);
    let (i18n, _) = I18n::new(&[], &["en"]);
    i18n.set_region(&Region::from_tag("en-US"), Digits::Latin);
    let host = Host::builder(AppInfo { id: "photocraft-ratio-range-test", name: "PhotoCraft", version: "0" }).i18n(Arc::new(i18n)).build();
    let mut f = Fixture::new(move |ui| {
        crate::i18n::with_language(crate::i18n::Lang::EN, || {
            let mut app = shown.borrow_mut();
            Bar::new("Options", BarKind::Options).show(ui, |ui, _| {
                super::members(&mut app, ui, Tool::RectMarquee);
            });
        });
    });
    f.host(Arc::new(host)).room(egui::vec2(1400.0, 500.0)).settle();
    (f, app)
}

/// The number field named `name` ("Width" or "Height").
fn field(f: &Fixture, name: &str) -> Target {
    f.by_role(Role::SPIN_BUTTON)
        .into_iter()
        .find(|n| f.tree().name_of(n.node).is_some_and(|label| label.trim_end_matches(':') == name))
        .unwrap_or_else(|| panic!("the {name} field"))
}

/// Types `text` over the Width field and returns the stored Width, the value the drag reads.
fn width_after(text: &str) -> f32 {
    let (mut f, app) = rig();
    let target = field(&f, "Width");
    f.click(&target).key(Key::A, Modifiers::COMMAND).type_text(text);
    f.key(Key::Enter, Modifiers::NONE).settle();
    let o = &app.borrow().ui.tool_options;
    assert_eq!(o.marquee_style, "fixedRatio", "{text:?}: the style stays");
    o.marquee_width
}

fn near(a: f32, b: f64) -> bool {
    // Stored as f32: 999.999 is off by about 2e-5 there; 1e-4 still tells 1.235 from 1.23456.
    (f64::from(a) - b).abs() < 1e-4
}

#[test]
fn a_ratio_above_999_clamps_to_999_999_and_one_inside_is_kept() {
    let top = width_after("2000");
    assert!(near(top, 999.999), "2000 gives 999.999, got {top}");
    let inside = width_after("999.5");
    assert!(near(inside, 999.5), "999.5 is kept, got {inside}");
}

#[test]
fn a_ratio_with_more_than_three_decimals_is_kept_rounded() {
    let w = width_after("1.23456");
    assert!(near(w, 1.235), "1.23456 is stored as 1.235, got {w}");
    let w = width_after("2.0004");
    assert!(near(w, 2.0), "2.0004 is stored as 2, got {w}");
}

#[test]
fn the_lower_clamp_stays() {
    for text in ["0", "-3"] {
        let w = width_after(text);
        assert!(near(w, 0.001), "{text} gives 0.001, got {w}");
    }
}

/// `ui.set marqueeSize` takes the same range and keeps the same 3 decimals as the fields.
#[test]
fn automation_takes_the_same_range_and_rounding() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    let ctx = app.ctx().clone();
    let mut call = |params: serde_json::Value| {
        let (req, _rx) = crate::control::ControlRequest::new("ui.set", params);
        match crate::control::handle(&mut app, &ctx, &req) {
            crate::control::Reply::Done(v) => (v["ok"] == true).then(|| (app.ui.tool_options.marquee_width, app.ui.tool_options.marquee_height)),
            _ => panic!("expected an immediate reply"),
        }
    };
    let (w, h) = call(json!({"marqueeStyle": "fixedRatio", "marqueeSize": [999.999, 1.23456]})).expect("999.999 is in the range");
    assert!(near(w, 999.999) && near(h, 1.235), "got {w} : {h}");
    assert!(call(json!({"marqueeSize": [1000.0, 1.0]})).is_none(), "above 999.999 is refused, as before");
}

/// Saved options with a ratio of 999.999 come back as 999.999, not cut to the old 999.
#[test]
fn a_saved_ratio_of_999_999_survives_a_reload() {
    let mut o = crate::state::ToolOptions { marquee_style: "fixedRatio".into(), marquee_width: 999.999, marquee_height: 999.5, ..Default::default() };
    crate::tool_memory::sanitize(&mut o);
    assert!(near(o.marquee_width, 999.999) && near(o.marquee_height, 999.5), "got {} : {}", o.marquee_width, o.marquee_height);
}
