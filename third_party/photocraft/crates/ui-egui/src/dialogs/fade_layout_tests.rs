//! #13815: the Fade dialog puts OK, Cancel and Preview in a column right of Opacity, its slider and Mode, shows `%`
//! after the Opacity field, and takes Enter as OK and Escape as Cancel. An Enter that leaves an out-of-range Opacity
//! raises the range alert and does not also confirm.

use craft::ui::dialog::DialogId;
use egui::Rect;
use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

use crate::PhotocraftApp;

type H = Harness<'static, Box<PhotocraftApp>>;

/// `command`'s dialog after an Invert, opened from the menu and shown through `dialogs::run`.
fn dialog(command: &str) -> (H, DialogId) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 40, "height": 30, "background": "white"})).unwrap();
    app.run("image.adjustments.invert", json!({})).unwrap();
    let mut h = Harness::builder()
        .with_size(egui::vec2(1200.0, 900.0))
        .with_step_dt(1.0 / 60.0)
        .with_context(app.ctx().clone())
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| crate::dialogs::run(app, ui), app);
    PhotocraftApp::setup_context(&h.ctx, Default::default());
    let ctx = h.ctx.clone();
    let reply = crate::menus::invoke(h.state_mut(), &ctx, command, json!({})).unwrap();
    let want = reply["dialog"].as_str().unwrap().to_owned();
    let id = h.state().framework.dialogs.open_dialogs().into_iter().map(|d| d.id).find(|d| d.value().to_string() == want).unwrap();
    h.run_steps(4);
    (h, id)
}

fn button(h: &H, label: &str) -> Rect {
    h.get_by_role_and_label(Role::Button, label).rect()
}

fn preview(h: &H) -> Rect {
    h.get_by_role_and_label(Role::CheckBox, "Preview").rect()
}

fn opacity(h: &H) -> Rect {
    h.get_by_role_and_label(Role::SpinButton, "Opacity").rect()
}

fn is_open(h: &H, id: DialogId) -> bool {
    h.state().framework.dialogs.open_dialogs().iter().any(|d| d.id == id)
}

fn history(h: &H) -> Vec<String> {
    h.state().session.active().unwrap().history.entries().iter().map(|e| e.to_string()).collect()
}

/// The messages of the open alerts.
fn alerts(h: &H) -> Vec<String> {
    h.state().framework.dialogs.open_dialogs().iter().filter_map(|d| d.fields.as_ref()?.get("message")?.as_str().map(str::to_owned)).collect()
}

/// Types `text` over the Opacity field's value, without leaving it.
fn type_opacity(h: &mut H, text: &str) {
    h.get_by_role_and_label(Role::SpinButton, "Opacity").click();
    h.run_steps(2);
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    h.run_steps(1);
    h.event(egui::Event::Text(text.to_owned()));
    h.run_steps(1);
}

#[test]
fn ok_cancel_and_preview_stand_in_a_column_right_of_the_fields() {
    let (h, _) = dialog("edit.fade");
    let (ok, cancel, preview) = (button(&h, "OK"), button(&h, "Cancel"), preview(&h));
    let opacity = opacity(&h);
    let mode = h.query_all_by_role(Role::ComboBox).next().expect("the Mode list").rect();
    // One column, top to bottom: OK, Cancel, Preview.
    assert!((ok.left() - cancel.left()).abs() < 1.0, "OK {ok:?} and Cancel {cancel:?} line up");
    assert!(ok.bottom() <= cancel.top(), "OK above Cancel");
    assert!(cancel.bottom() <= preview.top(), "Cancel above Preview");
    assert!(preview.left() >= ok.left() - 1.0 && preview.left() < ok.center().x, "Preview under the buttons: {ok:?} {preview:?}");
    // The column sits right of the fields, starting beside Opacity.
    for field in [opacity, mode] {
        assert!(field.right() < ok.left(), "{field:?} is left of the buttons");
    }
    assert!(ok.top() <= opacity.bottom(), "OK starts beside Opacity, not under Mode");
    assert!(opacity.bottom() <= mode.top(), "Opacity above Mode");
}

#[test]
fn a_percent_sign_follows_the_opacity_field() {
    let (h, _) = dialog("edit.fade");
    let field = opacity(&h);
    // The unit is painted right of the number, level with the field.
    let percent = h.output().shapes.iter().any(|c| match &c.shape {
        egui::Shape::Text(t) => {
            let at = t.pos + t.galley.rect.center().to_vec2();
            t.galley.text() == "%" && at.x > field.center().x && at.x < field.right() + 24.0 && (field.top()..=field.bottom()).contains(&at.y)
        }
        _ => false,
    });
    assert!(percent, "`%` after the Opacity field {field:?}");
}

#[test]
fn enter_is_ok_and_escape_is_cancel() {
    let (mut h, id) = dialog("edit.fade");
    let before = history(&h);
    h.key_press(egui::Key::Escape);
    h.run_steps(4);
    assert!(!is_open(&h, id), "Escape closes the dialog");
    assert_eq!(history(&h), before, "and fades nothing");

    let (mut h, id) = dialog("edit.fade");
    type_opacity(&mut h, "50");
    h.key_press(egui::Key::Enter);
    h.run_steps(6);
    assert!(!is_open(&h, id), "Enter closes the dialog");
    assert!(history(&h).last().is_some_and(|e| e.starts_with("Fade")), "and fades: {:?}", history(&h));
}

#[test]
fn enter_on_an_out_of_range_opacity_raises_the_alert_and_keeps_fade_open() {
    let (mut h, id) = dialog("edit.fade");
    let before = history(&h);
    type_opacity(&mut h, "150");
    h.key_press(egui::Key::Enter);
    h.run_steps(6);
    assert!(is_open(&h, id), "Fade is still open");
    assert_eq!(alerts(&h).len(), 1, "the range alert is up: {:?}", alerts(&h));
    assert_eq!(history(&h), before, "nothing faded yet");
}

#[test]
fn other_filter_dialogs_keep_their_buttons_under_the_fields() {
    let (h, _) = dialog("filter.blur.gaussianBlur");
    let (ok, cancel, preview) = (button(&h, "OK"), button(&h, "Cancel"), preview(&h));
    assert!((ok.top() - cancel.top()).abs() < 1.0, "OK and Cancel share a row");
    assert!(preview.top() <= ok.bottom() && preview.left() < ok.left(), "Preview at the start of the button row: {preview:?} {ok:?}");
}
