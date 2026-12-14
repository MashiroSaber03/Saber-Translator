//! #17610: the Brush's Opacity and Flow fields take only digits, `-` and `%` as typed, as in the
//! reference application: a letter or `.` never reaches the field, so "a7b" gives 7 and "5.5" 55,
//! "-1.5%" reads as -15 and keeps 1 % with the range alert, and "abc" leaves the value with no
//! alert. Smoothing and the other tools' bars keep today's typing.

use egui::accesskit::Role;
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::Tool;

/// The options bar of `tool` at opacity and flow `start`, with the dialog host that draws its
/// alerts.
fn bar(tool: Tool, start: f32) -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 80, "height": 80})).unwrap();
    app.ui.tool = tool;
    crate::paint_mouse::sync_tool_brush(&mut app);
    app.run("tools.setBrush", json!({"brush": {"opacity": start, "flow": start, "smoothing": {"enabled": true, "amount": 0.5}}})).unwrap();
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

/// Types `text` key by key over the whole text of the number field named `name` and commits it
/// with Enter.
fn type_into(h: &mut Harness<'static, Box<PhotocraftApp>>, name: &str, text: &str) {
    h.query_all_by_role(Role::SpinButton)
        .find(|n| n.accesskit_node().label().as_deref().is_some_and(|l| l.trim_end_matches(':') == name))
        .unwrap_or_else(|| panic!("the {name} field"))
        .click();
    h.run_steps(1);
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    for c in text.chars() {
        h.event(egui::Event::Text(c.to_string()));
        h.run_steps(1);
    }
    h.key_press(egui::Key::Enter);
    h.run_steps(3);
}

type Read = fn(&PhotocraftApp) -> f32;

fn opacity(app: &PhotocraftApp) -> f32 {
    app.session.tools.brush.opacity
}

fn flow(app: &PhotocraftApp) -> f32 {
    app.session.tools.brush.flow
}

fn near(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-4
}

#[test]
fn letters_and_the_decimal_point_never_reach_opacity_or_flow() {
    // (start, typed, kept, alerts)
    let rows: [(f32, &str, f32, usize); 4] = [(0.01, "a7b", 0.07, 0), (0.07, "5.5", 0.55, 0), (1.0, "-1.5%", 0.01, 1), (0.42, "abc", 0.42, 0)];
    for (field, read) in [("Opacity", opacity as Read), ("Flow", flow)] {
        for (start, typed, kept, alerted) in rows {
            let mut h = bar(Tool::Brush, start);
            type_into(&mut h, field, typed);
            let what = format!("Brush {field} {typed:?} from {start}");
            assert!(near(read(h.state()), kept), "{what}: keeps {kept}, got {}", read(h.state()));
            assert_eq!(alerts(&h).len(), alerted, "{what}: alerts {:?}", alerts(&h));
        }
    }
}

/// Smoothing was not measured with letters or `.`, and the Pencil's bar is another tool's: both
/// keep reading "5.5" as 5.5 %, not 55 %.
#[test]
fn smoothing_and_the_pencil_keep_reading_the_decimal_point() {
    let mut h = bar(Tool::Brush, 0.5);
    type_into(&mut h, "Smoothing", "5.5");
    let amount = h.state().session.tools.brush.smoothing.amount;
    assert!(amount < 0.1, "Brush Smoothing reads 5.5 as 5.5 %, got {amount}");

    let mut h = bar(Tool::Pencil, 0.07);
    type_into(&mut h, "Opacity", "5.5");
    assert!(opacity(h.state()) < 0.1, "Pencil Opacity reads 5.5 as 5.5 %, got {}", opacity(h.state()));
}
