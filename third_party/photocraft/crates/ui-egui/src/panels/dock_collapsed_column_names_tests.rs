//! Explicitly collapsing a dock column gives its icon rows room for panel names (#19804).

use super::*;
use craft::behavior::dock::Column;
use craft::ui::docking::IconicSizes;
use craft::ui::style::StyleCx;
use egui::{Modifiers, Vec2, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;

type AppHarness = Harness<'static, Box<PhotocraftApp>>;

fn invoke(h: &mut AppHarness, command: &str, params: Value) {
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, command, params).expect("apply the dock command");
    h.run_steps(6);
}

fn column<'a>(h: &'a AppHarness, panel: &str) -> &'a Column<String> {
    let layout = h.state().ui.docking.layout();
    layout.column(&layout.place(&panel.to_owned()).expect("panel is in the layout")).expect("panel is in a column")
}

#[test]
fn a_collapsed_dock_shows_named_flyouts_and_keeps_the_built_in_icon_rail() {
    let mut h = Harness::builder().with_size(vec2(1440.0, 900.0)).with_max_steps(64).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), Default::default());
        app.run("prefs.set", json!({"path": "interface.language", "value": "en"})).expect("set the fixture's language");
        app.run("file.new", json!({"width": 400, "height": 300})).expect("open a test document");
        app
    });
    h.run_steps(8);
    assert!(column(&h, "navigator").iconic);
    assert_eq!(column(&h, "navigator").iconic_width, None, "the stock rail keeps its icon-only width");

    invoke(&mut h, "window.panel.character", json!({"show": true}));
    invoke(&mut h, "window.panel.dock", json!({"panel": "character", "side": "start"}));
    let expanded = h.state().last_canvas_rect;
    assert!(!column(&h, "character").iconic);
    invoke(&mut h, "window.panel.iconic", json!({"panel": "character", "iconic": true}));
    let sizes = IconicSizes::of(&h.ctx);
    let collapsed = h.state().last_canvas_rect;
    assert!(column(&h, "character").iconic);
    assert!(column(&h, "character").iconic_width.expect("named column width") >= sizes.labels);
    assert!(collapsed.left() < expanded.left(), "collapsing gives the document more space");
    assert_eq!(column(&h, "navigator").iconic_width, None);

    let icon = h.query_by_label("Character").expect("the collapsed icon exposes its panel name").rect();
    let gap = StyleCx::with_root(&h.ctx, |cx| cx.tokens.space.gap.item);
    let label = icon.right_center() + Vec2::new(gap + 4.0, 0.0);
    crate::layers_panel_nodes::click(&mut h, label, Modifiers::NONE);
    assert_eq!(h.state().ui.flyout.as_deref(), Some("character"), "the visible name opens the flyout");
    assert_eq!(h.state().last_canvas_rect, collapsed, "the flyout does not reserve document space");
    crate::layers_panel_nodes::click(&mut h, icon.center(), Modifiers::NONE);
    assert_eq!(h.state().ui.flyout, None, "the icon toggles the same flyout");

    apply(h.state_mut(), vec![Action::resize_iconic("character".to_owned(), Some(sizes.column.iconic_least))]).expect("make the collapsed rail narrow");
    invoke(&mut h, "window.panel.iconic", json!({"panel": "character", "iconic": false}));
    assert_eq!(h.state().last_canvas_rect, expanded, "expanding restores the old width");
    invoke(&mut h, "window.panel.iconic", json!({"panel": "character", "iconic": true}));
    assert_eq!(column(&h, "character").iconic_width, Some(sizes.column.iconic_least), "an explicitly resized rail keeps its width");
}
