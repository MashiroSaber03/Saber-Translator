//! #17414: the Measurement Scale dialog's readout reads `<px> pixel(s) = <length, 4 decimals> <units>`, live while
//! the values are typed, on one line: units too long for it are cut with "…" and the dialog keeps its width. The title
//! "Measurement Scale" shows once, in the dialog's frame.

use std::cell::Cell;

use craft::ui::patterns::form_dialogs::{DialogFields, HostedParamDialog};
use craft::ui::runtime::env::Env;
use egui::accesskit::Role;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use super::scale_readout;
use crate::PhotocraftApp;

type H = Harness<'static, Box<PhotocraftApp>>;

const COMMAND: &str = "image.analysis.setMeasurementScale";

thread_local! {
    /// The decimal mark the dialog's fields write, from the env they are drawn in: the system region's unless the
    /// host sets one.
    static MARK: Cell<char> = const { Cell::new('.') };
}

/// `text` with `.` replaced by the fields' decimal mark.
fn localized(text: &str) -> String {
    text.replace('.', &MARK.get().to_string())
}

fn fields(preset: &str, pixels: f64, length: f64, units: &str) -> DialogFields {
    let mut f = DialogFields::new();
    f.set("preset", preset);
    f.set("pixelLength", pixels);
    f.set("logicalLength", length);
    f.set("units", units);
    f
}

#[test]
fn the_readout_reads_pixel_s_and_four_decimals_in_the_decimal_mark() {
    assert_eq!(scale_readout(&fields("default", 1.0, 1.0, "pixels"), '.', "pixels"), "1 pixel(s) = 1.0000 pixels");
    assert_eq!(scale_readout(&fields("custom", 1.0, 1.0, "pixels"), '.', "pixels"), "1 pixel(s) = 1.0000 pixels");
    assert_eq!(scale_readout(&fields("custom", 200.0, 25.0, "Mikrometer"), '.', "pixels"), "200 pixel(s) = 25.0000 Mikrometer");
    assert_eq!(scale_readout(&fields("custom", 200.0, 25.0, "Mikrometer"), ',', "pixels"), "200 pixel(s) = 25,0000 Mikrometer");
    assert_eq!(scale_readout(&fields("custom", 2.5, 0.12345, "mm"), ',', "pixels"), "2,5 pixel(s) = 0,1235 mm");
    // The Default preset shows the default scale whatever the custom rows hold.
    assert_eq!(scale_readout(&fields("default", 200.0, 25.0, "mm"), '.', "pixels"), "1 pixel(s) = 1.0000 pixels");
    // Blank units read the last units typed (#17413).
    assert_eq!(scale_readout(&fields("custom", 4.0, 2.0, "  "), '.', "mm"), "4 pixel(s) = 2.0000 mm");
}

fn open() -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 64, "height": 64})).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1440.0, 900.0)).with_max_steps(64).with_context(app.ctx().clone()).build_ui_state(
        |ui, app: &mut Box<PhotocraftApp>| {
            if !ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                return;
            }
            MARK.set(Env::of(ui).format().separators().0);
            crate::dialogs::run(app, ui);
        },
        app,
    );
    PhotocraftApp::setup_context(&h.ctx, Default::default());
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, COMMAND, json!({})).unwrap();
    h.run_steps(6);
    h
}

/// Types `value` into field `key` of the open dialog, as the user would, and lets it draw.
fn set(h: &mut H, key: &str, value: serde_json::Value) {
    let ctx = h.ctx.clone();
    let id = h.state().framework.dialogs.get::<HostedParamDialog>().map(craft::ui::dialog::StackDialog::id).expect("the dialog is open");
    h.state_mut().framework.dialogs.set_json_field(&ctx, id, key, value).unwrap();
    h.run_steps(6);
}

/// The readout's text node: the label that starts with a pixel count.
fn readout(h: &H) -> (String, egui::Rect) {
    let node = h
        .query_all_by_role(Role::Label)
        .find(|n| n.accesskit_node().value().or_else(|| n.accesskit_node().label()).is_some_and(|v| v.contains(" pixel(s) = ")))
        .expect("the readout is drawn");
    let text = node.accesskit_node().value().or_else(|| node.accesskit_node().label()).unwrap_or_default();
    (text, node.rect())
}

/// The dialog's window: the widest window-like node around the readout.
fn dialog_width(h: &H) -> f32 {
    h.query_all_by_role(Role::Window).chain(h.query_all_by_role(Role::Dialog)).map(|n| n.rect().width()).fold(0.0, f32::max)
}

#[test]
fn the_readout_follows_typing_and_long_units_stay_on_one_line_without_growing_the_dialog() {
    let mut h = open();
    let (default_text, default_rect) = readout(&h);
    assert_eq!(default_text, localized("1 pixel(s) = 1.0000 pixels"));
    set(&mut h, "preset", json!("custom"));
    set(&mut h, "pixelLength", json!(200.0));
    set(&mut h, "logicalLength", json!(25.0));
    set(&mut h, "units", json!("Mikrometer"));
    let (text, short) = readout(&h);
    assert_eq!(text, localized("200 pixel(s) = 25.0000 Mikrometer"), "live while typing");
    assert!(short.width() > default_rect.width() + 20.0, "a readout that fits shows whole: {default_rect:?} vs {short:?}");
    let width = dialog_width(&h);
    assert!(width > 0.0, "the dialog has a frame");

    set(&mut h, "units", json!("Mikrometer ".repeat(30).trim_end()));
    let (_, long) = readout(&h);
    assert!((long.height() - short.height()).abs() < 1.0, "one line: {short:?} vs {long:?}");
    assert!((dialog_width(&h) - width).abs() < 1.0, "the dialog keeps its width");
}

#[test]
fn the_title_shows_once() {
    let h = open();
    // The frame draws its title as a heading; a second copy in the body would be a label.
    let shown = h
        .query_all_by_role(Role::Heading)
        .chain(h.query_all_by_role(Role::Label))
        .filter(|n| n.accesskit_node().value().or_else(|| n.accesskit_node().label()).as_deref() == Some("Measurement Scale"))
        .count();
    assert_eq!(shown, 1, "\"Measurement Scale\" is drawn {shown} times");
}
