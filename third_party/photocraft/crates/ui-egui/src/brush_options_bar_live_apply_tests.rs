//! #17612: while a value is typed into the Brush's Opacity, Flow or Smoothing field, a keystroke
//! that leaves the text in range applies at once and one that takes it out of range does not, as
//! in the reference application: from Opacity 50, "1" gives 1 %, "15" 15 % and "150" still 15 %
//! until the commit, which clamps to 100 % with the range alert; Escape gives 50 % back instead.

use egui::accesskit::Role;
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::Tool;

/// The options bar of `tool` at 50 % opacity, flow and smoothing, with the dialog host that draws
/// its alerts.
fn bar(tool: Tool) -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 80, "height": 80})).unwrap();
    app.ui.tool = tool;
    crate::paint_mouse::sync_tool_brush(&mut app);
    app.run("tools.setBrush", json!({"brush": {"opacity": 0.5, "flow": 0.5, "smoothing": {"enabled": true, "amount": 0.5}}})).unwrap();
    crate::theme::install_fonts(app.ctx());
    crate::theme::apply(app.ctx(), &crate::theme::AppTheme::pro());
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(2400.0, 300.0)).with_step_dt(1.0 / 60.0).build_ui_state(
        move |ui, app: &mut Box<PhotocraftApp>| {
            crate::panels::options_bar(app, ui);
            crate::dialogs::run(app, ui);
        },
        app,
    );
    h.run_steps(4);
    h
}

/// The messages of the open framework alerts.
fn alerts(h: &Harness<'static, Box<PhotocraftApp>>) -> Vec<String> {
    h.state().framework.dialogs.open_dialogs().iter().filter_map(|d| d.fields.as_ref()?.get("message")?.as_str().map(str::to_string)).collect()
}

/// Clicks into the number field named `name` and selects its whole text.
fn enter_field(h: &mut Harness<'static, Box<PhotocraftApp>>, name: &str) {
    h.query_all_by_role(Role::SpinButton)
        .find(|n| n.accesskit_node().label().as_deref().is_some_and(|l| l.trim_end_matches(':') == name))
        .unwrap_or_else(|| panic!("the {name} field"))
        .click();
    h.run_steps(1);
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    h.run_steps(1);
}

/// Types `c` as one keystroke, with no commit.
fn keystroke(h: &mut Harness<'static, Box<PhotocraftApp>>, c: &str) {
    h.event(egui::Event::Text(c.into()));
    h.run_steps(2);
}

type Read = fn(&PhotocraftApp) -> f32;

fn opacity(app: &PhotocraftApp) -> f32 {
    app.session.tools.brush.opacity
}

fn flow(app: &PhotocraftApp) -> f32 {
    app.session.tools.brush.flow
}

fn smoothing(app: &PhotocraftApp) -> f32 {
    app.session.tools.brush.smoothing.amount
}

const FIELDS: [(&str, Read); 3] = [("Opacity", opacity), ("Flow", flow), ("Smoothing", smoothing)];

fn near(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-4
}

/// "1", "15", "150" from 50: each in-range keystroke applies, the out-of-range one keeps 15 %.
fn type_150(h: &mut Harness<'static, Box<PhotocraftApp>>, field: &str, read: Read) {
    enter_field(h, field);
    for (typed, kept) in [("1", 0.01), ("5", 0.15), ("0", 0.15)] {
        keystroke(h, typed);
        let now = read(h.state());
        assert!(near(now, kept), "Brush {field}: after {typed:?} the brush holds {kept}, got {now}");
    }
    assert!(alerts(h).is_empty(), "Brush {field}: no alert before the commit: {:?}", alerts(h));
}

#[test]
fn an_out_of_range_keystroke_keeps_the_last_in_range_value_until_enter_clamps_it() {
    for (field, read) in FIELDS {
        let mut h = bar(Tool::Brush);
        type_150(&mut h, field, read);
        h.key_press(egui::Key::Enter);
        h.run_steps(3);
        assert!(near(read(h.state()), 1.0), "Brush {field}: Enter clamps to 100 %, got {}", read(h.state()));
        let shown = alerts(&h);
        assert_eq!(shown.len(), 1, "Brush {field}: the commit alerts once: {shown:?}");
        assert!(shown[0].contains("Closest value inserted"), "Brush {field}: {shown:?}");
    }
}

#[test]
fn escape_after_an_out_of_range_keystroke_gives_the_starting_value_back() {
    for (field, read) in FIELDS {
        let mut h = bar(Tool::Brush);
        type_150(&mut h, field, read);
        h.key_press(egui::Key::Escape);
        h.run_steps(3);
        assert!(near(read(h.state()), 0.5), "Brush {field}: Escape gives 50 % back, got {}", read(h.state()));
        assert!(alerts(&h).is_empty(), "Brush {field}: Escape alerts nothing: {:?}", alerts(&h));
    }
}

/// Option changes are no document edits: typing and committing add no history state.
#[test]
fn typing_adds_no_history_state() {
    let mut h = bar(Tool::Brush);
    let before = h.state().session.active().unwrap().history.past_len();
    type_150(&mut h, "Opacity", opacity);
    h.key_press(egui::Key::Enter);
    h.run_steps(3);
    assert_eq!(h.state().session.active().unwrap().history.past_len(), before, "no history state");
}

/// The Pencil was not measured, so it keeps applying the clamped value while typing, as before.
#[test]
fn the_pencil_keeps_applying_while_typing() {
    let mut h = bar(Tool::Pencil);
    enter_field(&mut h, "Opacity");
    for typed in ["1", "5", "0"] {
        keystroke(&mut h, typed);
    }
    assert!(near(opacity(h.state()), 1.0), "Pencil Opacity: \"150\" applies clamped as before, got {}", opacity(h.state()));
}
