//! Brushes panel search (#17657): a text found only in a group's name shows that group's header, no hits leave the list
//! blank, typing in the search field clears the tile outline and a right-click outlines its tile, in the grid as in the
//! list. None of it changes the loaded brush.

use crate::app::framework::BuildApp;
use craft::ui::patterns::presets::PresetView;
use egui::{Modifiers, PointerButton, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};

use super::*;

type H = Harness<'static, Box<PhotocraftApp>>;

fn kit(name: &str, group: &str) -> paint::BrushPreset {
    paint::BrushPreset { name: name.into(), brush: Default::default(), builtin: false, group: group.into(), folder: Vec::new(), captures: Default::default() }
}

/// The Brushes panel in `view` over General Brushes: Soft Round, Hard Round and Inks: Pen, with Hard Round loaded and
/// every group open.
fn panel(view: PresetView) -> H {
    panel_from(view, true)
}

/// The same panel; unless `open_all`, General Brushes starts collapsed as a built-in group does in a fresh panel (#17654).
fn panel_from(view: PresetView, open_all: bool) -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    *app.session.tools.presets = std::sync::Arc::new(vec![kit("Soft Round", "General Brushes"), kit("Hard Round", "General Brushes"), kit("Pen", "Inks")]);
    app.session.tools.current_preset = Some("Hard Round".into());
    app.ui.brushes_panel.view = view;
    if open_all {
        app.ui.brushes_panel.toggled.clear();
    }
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

/// The labels of the panel's nodes that start with `name`: a tile reads "Hard Round, 20 px", a header "Inks, 1 preset".
fn shown(h: &H, name: &str) -> Vec<String> {
    h.query_all(egui_kittest::kittest::by()).filter_map(|n| n.accesskit_node().label()).filter(|l| l.starts_with(name)).collect()
}

/// Whether the row of `name` carries the selection outline.
fn outlined(h: &H, name: &str) -> bool {
    h.query_all(egui_kittest::kittest::by())
        .filter(|n| n.accesskit_node().label().is_some_and(|l| l.starts_with(&format!("{name},"))))
        .any(|n| n.accesskit_node().is_selected() == Some(true))
}

/// Replaces the search text with `text`, typed a character a frame.
fn search(h: &mut H, text: &str) {
    h.get_by_label("Search").click();
    h.run_steps(2);
    h.key_press_modifiers(Modifiers::COMMAND, egui::Key::A);
    h.key_press(egui::Key::Backspace);
    h.run_steps(1);
    for c in text.chars() {
        h.event(egui::Event::Text(c.to_string()));
        h.run_steps(1);
    }
    h.run_steps(3);
}

fn loaded(h: &H) -> Option<String> {
    h.state().session.tools.current_preset.clone()
}

#[test]
fn a_search_found_only_in_a_group_name_shows_that_header_without_tiles() {
    for view in [PresetView::Grid, PresetView::List] {
        let mut h = panel_from(view, false);
        assert!(shown(&h, "Soft Round").is_empty() && !shown(&h, "General Brushes").is_empty(), "{view:?}: General Brushes starts collapsed");
        search(&mut h, "general");
        let header = h
            .query_all(egui_kittest::kittest::by())
            .find(|n| n.accesskit_node().label().is_some_and(|l| l.starts_with("General Brushes")))
            .unwrap_or_else(|| panic!("{view:?}: the General Brushes header is shown"));
        assert_ne!(header.accesskit_node().data().is_expanded(), Some(false), "{view:?}: the header stays open");
        for tile in ["Soft Round", "Hard Round", "Pen", "Inks"] {
            assert!(shown(&h, tile).is_empty(), "{view:?}: {tile} is filtered out: {:?}", shown(&h, tile));
        }
        assert!(h.query_by_label("No presets match").is_none(), "{view:?}: no notice");
    }
}

#[test]
fn a_search_shows_the_matching_tiles_of_a_collapsed_group() {
    for view in [PresetView::Grid, PresetView::List] {
        let mut h = panel_from(view, false);
        assert!(shown(&h, "Hard Round").is_empty(), "{view:?}: General Brushes starts collapsed");
        search(&mut h, "round");
        for tile in ["General Brushes", "Soft Round", "Hard Round"] {
            assert!(!shown(&h, tile).is_empty(), "{view:?}: {tile} is shown while searching");
        }
        assert!(shown(&h, "Pen").is_empty(), "{view:?}: Pen is filtered out");
    }
}

#[test]
fn a_search_with_no_hits_leaves_the_list_blank() {
    for view in [PresetView::Grid, PresetView::List] {
        let mut h = panel(view);
        search(&mut h, "qzxv");
        assert!(h.query_by_label("No presets match").is_none(), "{view:?}: no notice for no hits");
        for row in ["General Brushes", "Soft Round", "Hard Round", "Inks", "Pen"] {
            assert!(shown(&h, row).is_empty(), "{view:?}: {row} is filtered out");
        }
    }
}

#[test]
fn typing_in_the_search_clears_the_outline_and_keeps_the_brush() {
    for view in [PresetView::Grid, PresetView::List] {
        let mut h = panel(view);
        assert!(outlined(&h, "Hard Round"), "{view:?}: the loaded brush starts outlined");
        search(&mut h, "round");
        assert!(!shown(&h, "Hard Round").is_empty(), "{view:?}: the tile is still listed");
        assert!(!outlined(&h, "Hard Round"), "{view:?}: typing clears the outline");
        h.run_steps(8);
        assert!(!outlined(&h, "Hard Round"), "{view:?}: the outline stays cleared");
        assert_eq!(loaded(&h).as_deref(), Some("Hard Round"), "{view:?}: the loaded brush is unchanged");
    }
}

#[test]
fn a_right_click_on_a_tile_outlines_it_before_the_menu() {
    for view in [PresetView::Grid, PresetView::List] {
        let mut h = panel(view);
        let at = h
            .query_all(egui_kittest::kittest::by())
            .find(|n| n.accesskit_node().label().is_some_and(|l| l.starts_with("Soft Round,")))
            .expect("the Soft Round tile")
            .rect()
            .center();
        h.hover_at(at);
        h.run_steps(2);
        for pressed in [true, false] {
            h.event(egui::Event::PointerButton { pos: at, button: PointerButton::Secondary, pressed, modifiers: Modifiers::NONE });
            h.run_steps(1);
        }
        h.run_steps(3);
        assert!(outlined(&h, "Soft Round"), "{view:?}: the menu's tile is outlined");
        assert!(!outlined(&h, "Hard Round"), "{view:?}: the outline moved");
        assert_eq!(loaded(&h).as_deref(), Some("Hard Round"), "{view:?}: the right-click loads nothing");
    }
}
