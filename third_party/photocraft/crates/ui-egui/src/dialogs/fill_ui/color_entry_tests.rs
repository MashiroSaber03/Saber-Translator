//! #17470: Color… in Fill's Contents opens "Color Picker (Fill Color)" on the remembered fill colour each time it is
//! chosen, also when it is already the current entry; the dialog shows no swatch of the colour, and agents still set it.

use craft::ui::patterns::form_dialogs::HostedParamDialog;
use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

use super::*;
use crate::color_picker_ui::{parse_hex, testing as picker, title_for};
use crate::dialogs::testing::{cancel, confirm};

const GREEN: &str = "#33cc66";
const BLUE: &str = "#3366ff";

type H = Harness<'static, Box<PhotocraftApp>>;

/// A transparent 20×20 document with a red foreground, drawn through `dialogs::run` as the window shows its dialogs.
fn harness() -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 20, "height": 20, "background": "transparent"})).unwrap();
    app.run("tools.setColors", json!({"foreground": "#ff0000"})).unwrap();
    let h = Harness::builder()
        .with_context(app.ctx().clone())
        .with_size(egui::vec2(900.0, 900.0))
        .build_ui_state(|ui, app: &mut Box<PhotocraftApp>| crate::dialogs::run(app, ui), app);
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    h
}

fn open_fill(h: &mut H) -> DialogId {
    let id = open(h.state_mut());
    h.run_steps(3);
    id
}

fn fields(h: &H, id: DialogId) -> DialogFields {
    h.state().framework.dialogs.get_by_id::<HostedParamDialog>(id).expect("Fill is open").fields().clone()
}

fn set(h: &mut H, id: DialogId, key: &str, value: Value) {
    let ctx = h.ctx.clone();
    h.state_mut().framework.dialogs.set_json_field(&ctx, id, key, value).unwrap_or_else(|e| panic!("{key}: {e}"));
    h.run_steps(2);
}

fn close(a: [f32; 3], b: [f32; 3]) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1.5 / 255.0)
}

fn rgb(hex: &str) -> [f32; 3] {
    parse_hex(hex).expect("a colour")
}

/// Opens the Contents list and chooses Color… in it, as a click does; returns the Color Picker that opened.
fn choose_color(h: &mut H) -> Option<DialogId> {
    h.get_by_role_and_label(Role::ComboBox, "Contents").click();
    h.run_steps(2);
    h.get_by_label("Color…").click();
    h.run_steps(4);
    crate::color_picker_ui::top(h.state())
}

/// The colour the open picker `id` shows.
fn shown(h: &H, id: DialogId) -> [f32; 3] {
    picker::current(h.state(), id).expect("the picker shows a colour").color.to_rgb_array()
}

fn pixel(h: &H) -> [f32; 4] {
    let st = h.state().session.active().unwrap();
    st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().rgba(10, 10)
}

/// Choosing Color… opens the titled picker on top of Fill at the colour Fill holds, and choosing it again while it is
/// the current entry opens the picker again; Cancel leaves Contents on Color… and the colour as it was.
#[test]
fn choosing_color_opens_the_fill_color_picker_every_time() {
    let mut h = harness();
    let fill = open_fill(&mut h);
    set(&mut h, fill, "color", json!(rgb(GREEN)));

    let first = choose_color(&mut h).expect("choosing Color… opens the Color Picker");
    assert!(h.query_all_by_label(&title_for(tl!("Fill Color"))).next().is_some(), "the picker is titled Color Picker (Fill Color)");
    assert!(close(shown(&h, first), rgb(GREEN)), "the picker starts on the colour Fill holds");
    assert_eq!(fields(&h, fill).text("contents"), Some("color"));

    cancel(h.state_mut(), first).unwrap();
    h.run_steps(3);
    assert!(crate::color_picker_ui::top(h.state()).is_none(), "Cancel closes the picker");
    assert_eq!(fields(&h, fill).text("contents"), Some("color"), "Cancel leaves Contents on Color…");
    assert!(close(fields(&h, fill).color("color").unwrap(), rgb(GREEN)), "Cancel keeps the colour");

    let again = choose_color(&mut h).expect("choosing the current Color… opens the picker again");
    assert!(close(shown(&h, again), rgb(GREEN)));
}

/// Picker OK sets the colour, Fill OK fills with it and remembers it: Fill reopens on Color… with no picker and no
/// swatch row, and the next picker starts on that colour.
#[test]
fn picker_ok_then_fill_ok_fills_with_the_colour_and_remembers_it() {
    let mut h = harness();
    let fill = open_fill(&mut h);
    let id = choose_color(&mut h).expect("the picker opens");
    assert!(close(shown(&h, id), [1.0, 0.0, 0.0]), "with nothing remembered the picker starts on the foreground");
    picker::set_color(h.state_mut(), id, GREEN);
    confirm(h.state_mut(), id).unwrap();
    h.run_steps(3);
    assert!(close(fields(&h, fill).color("color").unwrap(), rgb(GREEN)), "picker OK sets the colour for this fill");
    confirm(h.state_mut(), fill).unwrap();
    h.run_steps(3);
    let [r, g, b, a] = pixel(&h);
    assert!(close([r, g, b], rgb(GREEN)) && a == 1.0, "Fill OK fills with the picked colour: {:?}", pixel(&h));

    let reopened = open_fill(&mut h);
    assert!(crate::color_picker_ui::top(h.state()).is_none(), "reopening on Color… opens no picker by itself");
    assert_eq!(fields(&h, reopened).text("contents"), Some("color"));
    assert!(h.query_all_by_label("Color:").next().is_none(), "Fill has no colour swatch row");
    let id = choose_color(&mut h).expect("the picker opens");
    assert!(close(shown(&h, id), rgb(GREEN)), "the remembered colour is the next start colour");
}

/// Fill Cancel forgets a colour picked in that session: the next picker starts on the last committed one.
#[test]
fn fill_cancel_forgets_the_picked_colour() {
    let mut h = harness();
    let fill = open_fill(&mut h);
    let id = choose_color(&mut h).expect("the picker opens");
    picker::set_color(h.state_mut(), id, GREEN);
    confirm(h.state_mut(), id).unwrap();
    h.run_steps(3);
    cancel(h.state_mut(), fill).unwrap();
    h.run_steps(3);
    assert_eq!(pixel(&h)[3], 0.0, "nothing is filled");

    open_fill(&mut h);
    let id = choose_color(&mut h).expect("the picker opens");
    assert!(close(shown(&h, id), [1.0, 0.0, 0.0]), "the picked colour is forgotten");
}

/// From Foreground Color, a cancelled picker still leaves Contents on Color…, and Fill OK fills with the remembered
/// colour; an agent sets the colour without the picker.
#[test]
fn picker_cancel_from_foreground_fills_with_the_remembered_colour() {
    let mut h = harness();
    let fill = open_fill(&mut h);
    set(&mut h, fill, "contents", json!("color"));
    assert!(crate::color_picker_ui::top(h.state()).is_none(), "an agent's choice of Color… opens no picker");
    set(&mut h, fill, "color", json!(rgb(BLUE)));
    confirm(h.state_mut(), fill).unwrap();
    h.run_steps(3);
    h.state_mut().run("edit.undo", json!({})).unwrap();

    let fill = open_fill(&mut h);
    set(&mut h, fill, "contents", json!("foreground"));
    let id = choose_color(&mut h).expect("the picker opens");
    assert!(close(shown(&h, id), rgb(BLUE)), "the picker starts on the remembered colour");
    cancel(h.state_mut(), id).unwrap();
    h.run_steps(3);
    assert_eq!(fields(&h, fill).text("contents"), Some("color"), "Contents stays Color… after Cancel");
    confirm(h.state_mut(), fill).unwrap();
    h.run_steps(3);
    let [r, g, b, _] = pixel(&h);
    assert!(close([r, g, b], rgb(BLUE)), "Fill OK fills with the remembered colour: {:?}", pixel(&h));
}

/// Fill OK straight after picker OK, with no dialog pass between them (an agent's two requests), fills with the picked
/// colour: the picker writes it into Fill at once.
#[test]
fn fill_ok_right_after_picker_ok_fills_with_the_picked_colour() {
    let mut h = harness();
    let fill = open_fill(&mut h);
    let id = choose_color(&mut h).expect("the picker opens");
    picker::set_color(h.state_mut(), id, GREEN);
    confirm(h.state_mut(), id).unwrap();
    confirm(h.state_mut(), fill).unwrap();
    h.run_steps(3);
    let [r, g, b, _] = pixel(&h);
    assert!(close([r, g, b], rgb(GREEN)), "Fill OK fills with the picked colour: {:?}", pixel(&h));
}
