//! A double click on a preset's or a group's name in the Brushes panel edits it in place: Enter renames through
//! `brush.presets.rename` / `brush.presets.renameGroup`, Escape or an empty or taken name keeps the old one (#17655).

use crate::app::framework::BuildApp;
use craft::ui::patterns::presets::PresetView;
use egui::{Key, Modifiers, PointerButton, Pos2, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;

use super::*;

fn kit(name: &str, group: &str) -> paint::BrushPreset {
    paint::BrushPreset { name: name.into(), brush: Default::default(), builtin: false, group: group.into(), folder: Vec::new(), captures: Default::default() }
}

/// The Brushes panel in the list view over Inks: Alpha, Beta.
fn panel() -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    *app.session.tools.presets = std::sync::Arc::new(vec![kit("Alpha", "Inks"), kit("Beta", "Inks")]);
    app.ui.brushes_panel.view = PresetView::List;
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

/// The middle of `name` as painted in the row whose accessible name is `label`: only the name's own text renames, the
/// blank space after a short name applies the row.
fn name_of(h: &Harness<'_, Box<PhotocraftApp>>, label: &str, name: &str) -> Pos2 {
    fn find(shape: &egui::Shape, name: &str, row: egui::Rect) -> Option<egui::Rect> {
        match shape {
            egui::Shape::Text(text) if text.galley.text() == name && row.contains(text.visual_bounding_rect().center()) => Some(text.visual_bounding_rect()),
            egui::Shape::Vec(shapes) => shapes.iter().find_map(|shape| find(shape, name, row)),
            egui::Shape::PaintChunk(shapes) => shapes.iter().find_map(|clipped| find(&clipped.shape, name, row)),
            _ => None,
        }
    }
    let row = h.query_all(egui_kittest::kittest::by().label(label)).next().unwrap_or_else(|| panic!("the `{label}` row")).rect();
    h.output().shapes.iter().find_map(|clipped| find(&clipped.shape, name, row)).unwrap_or_else(|| panic!("`{name}` is painted in its row")).center()
}

/// Two quick clicks at `at`.
fn double_click(h: &mut Harness<'_, Box<PhotocraftApp>>, at: Pos2) {
    h.hover_at(at);
    h.run_steps(1);
    for _ in 0..2 {
        h.event(egui::Event::PointerButton { pos: at, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
        h.run_steps(1);
        h.event(egui::Event::PointerButton { pos: at, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
        h.run_steps(1);
    }
    h.run_steps(3);
}

/// Types `text` over the selected name and ends the edit with `end`.
fn type_and(h: &mut Harness<'_, Box<PhotocraftApp>>, text: &str, end: Key) {
    if !text.is_empty() {
        h.event(egui::Event::Text(text.into()));
    } else {
        h.key_press(Key::Backspace);
    }
    h.run_steps(2);
    h.key_press(end);
    h.run_steps(4);
}

fn names(h: &Harness<'_, Box<PhotocraftApp>>) -> Vec<(String, String)> {
    h.state().session.tools.presets.iter().map(|p| (p.group.clone(), p.name.clone())).collect()
}

fn renames(h: &Harness<'_, Box<PhotocraftApp>>) -> usize {
    h.state().session.journal.iter().filter(|(id, _)| id == "brush.presets.rename" || id == "brush.presets.renameGroup").count()
}

fn pair(group: &str, name: &str) -> (String, String) {
    (group.into(), name.into())
}

#[test]
fn a_double_click_on_a_preset_name_renames_it_with_enter() {
    let mut h = panel();
    let at = name_of(&h, "Alpha, 20 px", "Alpha");
    double_click(&mut h, at);
    // The whole name is selected: typing replaces it.
    type_and(&mut h, "Ink Pen", Key::Enter);
    assert_eq!(names(&h), [pair("Inks", "Ink Pen"), pair("Inks", "Beta")]);
    assert_eq!(renames(&h), 1, "one rename command");
}

#[test]
fn a_double_click_on_a_group_name_renames_the_group_with_enter() {
    let mut h = panel();
    let at = name_of(&h, "Inks, 2 presets", "Inks");
    double_click(&mut h, at);
    type_and(&mut h, "Pens", Key::Enter);
    assert_eq!(names(&h), [pair("Pens", "Alpha"), pair("Pens", "Beta")]);
    assert_eq!(renames(&h), 1, "one group rename command");
}

/// Escape, an empty name and a name another preset has all keep the old name; only the taken name reaches the engine,
/// which refuses it.
#[test]
fn escape_an_empty_or_a_taken_name_keeps_the_old_name() {
    for (typed, end) in [("Ink Pen", Key::Escape), ("", Key::Enter), ("beta", Key::Enter)] {
        let mut h = panel();
        let journal = h.state().session.journal.len();
        let at = name_of(&h, "Alpha, 20 px", "Alpha");
        double_click(&mut h, at);
        type_and(&mut h, typed, end);
        assert_eq!(names(&h), [pair("Inks", "Alpha"), pair("Inks", "Beta")], "{typed:?} then {end:?} keeps Alpha");
        assert!(h.state().session.journal.iter().skip(journal).all(|(id, _)| id == "tools.setBrush"), "{typed:?} then {end:?} adds no history state");
    }
}
