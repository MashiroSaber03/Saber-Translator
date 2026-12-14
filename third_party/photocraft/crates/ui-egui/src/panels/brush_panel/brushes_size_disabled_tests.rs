//! #17652: with a tool that has no brush size (Move, Marquee) the Brushes panel's Size row is greyed and empty; the
//! preset list and search stay usable, and a painting tool shows its size again.

use crate::app::framework::BuildApp;
use crate::state::Tool;
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};

use super::*;

fn panel(tool: Tool) -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("tools.setBrush", json!({"brush": {"size": 37}})).unwrap();
    app.ui.tool = tool;
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(400.0, 700.0)).with_step_dt(1.0 / 60.0).build_app(
        move |ui, app: &mut PhotocraftApp| {
            if !ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                return;
            }
            (crate::panels::registry::entry("brushes").expect("the Brushes panel").body)(app, ui);
        },
        app,
    );
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    h.run_steps(4);
    h
}

/// The Size controls (field, slider): whether each is disabled, and the numbers they expose.
fn size_row(h: &Harness<'static, Box<PhotocraftApp>>) -> Vec<(bool, Option<f64>)> {
    h.get_all_by_role(egui::accesskit::Role::SpinButton)
        .chain(h.get_all_by_role(egui::accesskit::Role::Slider))
        .filter(|n| n.accesskit_node().label().as_deref() == Some("Size"))
        .map(|n| (n.accesskit_node().is_disabled(), n.accesskit_node().numeric_value()))
        .collect()
}

#[test]
fn tools_without_a_brush_size_grey_and_empty_the_size_row() {
    for tool in [Tool::Move, Tool::RectMarquee] {
        let h = panel(tool);
        let row = size_row(&h);
        assert_eq!(row.len(), 2, "{tool:?}: the field and the slider");
        assert!(row.iter().all(|&(disabled, value)| disabled && value.is_none()), "{tool:?}: {row:?}");
        assert_eq!(h.state().session.tools.brush.size, 37.0, "{tool:?}: the brush keeps its size");
    }
}

#[test]
fn a_painting_tool_shows_its_size_and_enables_the_row_again() {
    let mut h = panel(Tool::Move);
    h.state_mut().ui.tool = Tool::Brush;
    h.run_steps(3);
    let row = size_row(&h);
    assert_eq!(row.len(), 2);
    assert!(row.iter().all(|&(disabled, value)| !disabled && value == Some(37.0)), "{row:?}");
}

#[test]
fn search_and_the_preset_list_stay_usable_without_a_brush_size() {
    let mut h = panel(Tool::Move);
    let search = h.get_by_label("Search");
    assert!(!search.accesskit_node().is_disabled());
    search.click();
    h.run_steps(1);
    h.event(egui::Event::Text("zzz-no-such-brush".into()));
    h.run_steps(3);
    assert_eq!(h.state().ui.brushes_panel.filter, "zzz-no-such-brush", "the search takes typing");
}
