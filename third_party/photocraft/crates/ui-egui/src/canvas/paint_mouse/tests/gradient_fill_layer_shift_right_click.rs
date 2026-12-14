use super::{ContextPopup, MenuKind, Modifiers, PhotocraftApp, Tool, context_popup, harness, json, mode_menu_at, mode_right_click, picker_at};
use craft::keymap::Mods;
use craft::ui::canvas::ContextSource;

fn gradient_fill(app: &mut PhotocraftApp) {
    app.ui.tool = Tool::Gradient;
    app.ui.tool_options.gradient_classic = false;
    // Keep the handles clear of the centre where the regression sends its click.
    app.run("gradient.fill.create", json!({"from": [80, 75], "to": [320, 75]})).unwrap();
    assert!(crate::gradient_ui::live_mode(app));
    assert!(crate::gradient_ui::fill_layer_active(app));
    assert_eq!(crate::canvas::paint_target(app), json!("pixels"));
}

#[test]
fn a_live_gradient_fill_opens_nothing_and_stays_untouched() {
    let mut h = harness(None);
    gradient_fill(h.state_mut());
    h.run_steps(2);
    let st = h.state().session.active().unwrap();
    let (before, history) = (st.revision, st.history.past_len());
    let options = (*h.state().ui.tool_options).clone();

    mode_right_click(&mut h, Modifiers::SHIFT);
    assert!(h.state().ui.canvas_tool_menu.is_none() && picker_at(&h).is_none());
    assert_eq!(*h.state().ui.tool_options, options);
    let st = h.state().session.active().unwrap();
    assert_eq!(st.revision, before);
    assert_eq!(st.history.past_len(), history);
}

#[test]
fn a_pixel_layer_and_other_tools_keep_their_mode_menu() {
    let mut h = harness(None);
    for tool in [Tool::Gradient, Tool::Brush] {
        h.state_mut().ui.tool = tool;
        h.state_mut().ui.canvas_tool_menu = None;
        h.run_steps(2);
        mode_right_click(&mut h, Modifiers::SHIFT);
        assert!(mode_menu_at(&h).is_some(), "{tool:?} keeps its menu");
    }
}

#[test]
fn classic_gradient_mask_target_and_high_depth_keep_the_mode_menu() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    let mods = Mods { shift: true, ..Mods::NONE };
    for (depth, classic) in [(8, true), (16, false)] {
        app.run("file.new", json!({"width": 400, "height": 300, "depth": depth})).unwrap();
        gradient_fill(&mut app);
        app.ui.tool_options.gradient_classic = classic;
        assert!(matches!(
            context_popup(&mut app, Tool::Gradient, mods, [200.0, 150.0], ContextSource::Pointer),
            Some(ContextPopup::Menu(MenuKind::BrushMode { .. }))
        ));
    }
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    gradient_fill(&mut app);
    app.run("layer.layerMask.revealAll", json!({})).unwrap();
    app.ui.mask_target = true;
    assert_eq!(crate::canvas::paint_target(&app), json!("mask"));
    assert!(matches!(
        context_popup(&mut app, Tool::Gradient, mods, [200.0, 150.0], ContextSource::Pointer),
        Some(ContextPopup::Menu(MenuKind::BrushMode { .. }))
    ));
}
