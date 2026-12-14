//! The Magic Wand's canvas right-click menu (#11783), in the reference application's order: the
//! Sample Sizes, then the selection-mode rows, Grow and Similar and the selection actions. The
//! other selection tools keep their menus.

use super::tests::{open_here, pick};
use super::*;

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 64, "height": 48})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app
}

/// The open menu's rows as labels, `―` for a separator.
fn labels(app: &PhotocraftApp) -> Vec<&'static str> {
    rows(app.ui.canvas_tool_menu.as_ref().expect("a menu is open")).iter().map(|r| r.map_or("―", |(l, _)| l)).collect()
}

fn open_wand(app: &mut PhotocraftApp) {
    app.ui.tool = Tool::MagicWand;
    assert!(open_here(app, Tool::MagicWand, [10.0, 10.0]));
}

#[test]
fn with_nothing_selected_the_wand_menu_lists_select_all_then_color_range_and_load_selection() {
    let mut app = app();
    open_wand(&mut app);
    assert_eq!(
        labels(&app),
        [
            "Point Sample",
            "3 by 3 Average",
            "5 by 5 Average",
            "11 by 11 Average",
            "31 by 31 Average",
            "51 by 51 Average",
            "101 by 101 Average",
            "―",
            "Select All",
            "―",
            "Color Range…",
            "Load Selection…",
        ]
    );
}

#[test]
fn with_a_selection_the_wand_menu_lists_the_reference_order() {
    let mut app = app();
    app.run("select.rect", json!({"x": 4, "y": 4, "width": 20, "height": 20})).unwrap();
    open_wand(&mut app);
    assert_eq!(
        labels(&app),
        [
            "Point Sample",
            "3 by 3 Average",
            "5 by 5 Average",
            "11 by 11 Average",
            "31 by 31 Average",
            "51 by 51 Average",
            "101 by 101 Average",
            "―",
            "Add To Selection",
            "Subtract From Selection",
            "Intersect Selection",
            "―",
            "Grow",
            "Similar",
            "―",
            "Deselect",
            "Select Inverse",
            "Feather…",
            "Select and Mask…",
            "―",
            "Save Selection…",
            "Make Work Path…",
            "―",
            "Layer Via Copy",
            "Layer Via Cut",
            "―",
            "Last Filter",
            "―",
            "Fade…",
        ]
    );
}

#[test]
fn the_mode_rows_set_the_options_bar_mode() {
    for (command, mode) in [(WAND_ADD, 1), (WAND_SUBTRACT, 2), (WAND_INTERSECT, 3)] {
        let mut app = app();
        app.run("select.rect", json!({"x": 4, "y": 4, "width": 20, "height": 20})).unwrap();
        open_wand(&mut app);
        assert!(entry_enabled(&app, app.ui.canvas_tool_menu.as_ref().unwrap(), command), "{command} is enabled");
        pick(&mut app, command);
        assert_eq!(app.ui.tool_options.selection_mode(crate::state::Tool::MagicWand), mode, "{command}");
        let st = app.session.active().unwrap();
        assert!(st.doc.selection.is_some(), "{command}: the selection is kept");
    }
}

#[test]
fn a_size_row_sets_the_sample_size_and_the_checkmark_follows_it() {
    for selected in [false, true] {
        let mut app = app();
        if selected {
            app.run("select.rect", json!({"x": 4, "y": 4, "width": 20, "height": 20})).unwrap();
        }
        let before = app.ui.tool_options.magic_wand_sample_size;
        open_wand(&mut app);
        let menu = app.ui.canvas_tool_menu.clone().unwrap();
        let checked: Vec<_> = rows(&menu).iter().flatten().filter(|(_, id)| mode_checked(&app, &menu, id)).map(|(l, _)| *l).collect();
        assert_eq!(checked.len(), 1, "one size is checked: {checked:?}");
        let row = "canvasMenu.wand.size.11";
        assert!(!mode_checked(&app, &menu, row), "11 by 11 is not the default");
        assert!(entry_enabled(&app, &menu, row));
        pick(&mut app, row);
        assert_ne!(app.ui.tool_options.magic_wand_sample_size, before, "the size changed (selection: {selected})");
        open_wand(&mut app);
        let menu = app.ui.canvas_tool_menu.clone().unwrap();
        assert!(mode_checked(&app, &menu, row), "the checkmark follows the option");
        assert_eq!(app.session.active().unwrap().doc.selection.is_some(), selected, "the selection is untouched");
    }
}

#[test]
fn grow_and_similar_use_the_wands_tolerance() {
    // Four 8 px columns of grey 100, 110, 140 and 100 on the layer; the first is selected.
    for (command, tolerance, want) in [("select.grow", 12.0, 16), ("select.grow", 5.0, 8), ("select.similar", 12.0, 24)] {
        let mut app = app();
        for (i, g) in [100u8, 110, 140, 100].into_iter().enumerate() {
            app.run("select.rect", json!({"x": 8 * i, "y": 0, "width": 8, "height": 48})).unwrap();
            app.run("edit.fill", json!({"contents": "color", "color": format!("#{g:02x}{g:02x}{g:02x}")})).unwrap();
        }
        app.run("select.rect", json!({"x": 0, "y": 0, "width": 8, "height": 48})).unwrap();
        app.ui.tool_options.tolerance = tolerance;
        open_wand(&mut app);
        pick(&mut app, command);
        let st = app.session.active().unwrap();
        let b = st.doc.selection.as_ref().unwrap().content_bounds();
        let width: i32 = (b.x0..b.x1).filter(|x| st.doc.selection.as_ref().unwrap().pixel(*x, 20)[0] > 0.5).count() as i32;
        assert_eq!(width, want, "{command} at tolerance {tolerance}: {b:?}");
    }
}

/// The width of the selection along row 20.
fn selected_width(app: &PhotocraftApp) -> usize {
    let sel = app.session.active().unwrap().doc.selection.as_ref().expect("a selection");
    let b = sel.content_bounds();
    (b.x0..b.x1).filter(|x| sel.pixel(*x, 20)[0] > 0.5).count()
}

#[test]
fn grow_and_similar_follow_the_wands_sample_all_layers() {
    // The grey columns are on the lower layer; the active layer above is empty.
    for command in ["select.grow", "select.similar"] {
        let widths = [false, true].map(|sample_all| {
            let mut app = app();
            for (i, g) in [100u8, 110, 140, 100].into_iter().enumerate() {
                app.run("select.rect", json!({"x": 8 * i, "y": 0, "width": 8, "height": 48})).unwrap();
                app.run("edit.fill", json!({"contents": "color", "color": format!("#{g:02x}{g:02x}{g:02x}")})).unwrap();
            }
            app.run("layer.new.layer", json!({})).unwrap();
            app.run("select.rect", json!({"x": 0, "y": 0, "width": 8, "height": 48})).unwrap();
            app.ui.tool_options.tolerance = 12.0;
            app.ui.tool_options.sample_all.magic_wand = sample_all;
            open_wand(&mut app);
            pick(&mut app, command);
            selected_width(&app)
        });
        assert_ne!(widths[0], widths[1], "{command}: Sample All Layers changes what it selects");
    }
}

#[test]
fn the_other_selection_tools_keep_their_menus() {
    // Object Selection (#12866) and Quick Selection (#12935) have their own measured menus on main.
    for tool in [Tool::RectMarquee, Tool::Lasso, Tool::PolygonLasso, Tool::MagneticLasso] {
        for selected in [false, true] {
            let mut app = app();
            if selected {
                app.run("select.rect", json!({"x": 4, "y": 4, "width": 20, "height": 20})).unwrap();
            }
            app.ui.tool = tool;
            assert!(open_here(&mut app, tool, [10.0, 10.0]), "{tool:?}");
            let menu = app.ui.canvas_tool_menu.as_ref().unwrap();
            assert_eq!(rows(menu), selection_rows(selected), "{tool:?} (selection: {selected})");
        }
    }
}

/// #13058: Grow and Similar chosen from the wand menu run as every menu command does, so the command palette lists
/// them among the recent commands, most recent first.
#[test]
fn grow_and_similar_from_the_wand_menu_are_recent_commands() {
    use craft::ui::runtime::commands::CommandRef;
    let mut app = app();
    app.run("select.rect", json!({"x": 0, "y": 0, "width": 8, "height": 48})).unwrap();
    assert!(app.ui.palette.recents.is_empty(), "setup went through the engine, not a menu");
    for command in ["select.grow", "select.similar"] {
        open_wand(&mut app);
        pick(&mut app, command);
        assert_eq!(app.ui.palette.recents.first(), Some(&CommandRef::new(command)), "{command} is the most recent command");
    }
    assert!(app.ui.palette.recents.contains(&CommandRef::new("select.grow")), "the earlier one stays listed");
}
