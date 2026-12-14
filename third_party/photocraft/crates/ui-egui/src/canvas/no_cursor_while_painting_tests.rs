//! #16827: the stroke cursor is hidden only while painting. The Cursors page enforces the two
//! options' exclusivity and can recover from a preferences file with both set.

use craft::behavior::{Cursor, OutlineWeight, PaintedCursor};
use craft::ui::runtime::windows::WindowHost;
use egui::accesskit::{Role, Toggled};
use egui::{Key, Modifiers, PointerButton};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT as _, Queryable as _};
use photocraft_engine::prefs::Cursors;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::paint_tool::stroking;
use crate::guide_cursor_tests::{harness, hover, screen};
use crate::state::Tool;

type AppHarness = Harness<'static, Box<PhotocraftApp>>;

const NO_CURSOR: &str = "cursors.noCursorWhilePainting";
const ONLY_CROSSHAIR: &str = "cursors.showOnlyCrosshairWhilePainting";
const HIDE_LABEL: &str = "No Cursor While Painting";
const CROSSHAIR_LABEL: &str = "Show Only Crosshair While Painting";

fn paint_prefs(h: &mut AppHarness, hide: bool, crosshair: bool) {
    h.state_mut().run("prefs.set", json!({"values": { (NO_CURSOR): hide, (ONLY_CROSSHAIR): crosshair }})).unwrap();
}

fn canvas_cursor(h: &AppHarness) -> Cursor {
    h.state().canvas_tools.last_response.as_ref().and_then(|r| r.cursor.clone()).expect("active canvas cursor")
}

fn primary(h: &mut AppHarness, x: f32, pressed: bool, modifiers: Modifiers) {
    let pos = screen(h, x, 150.0);
    h.event(egui::Event::PointerButton { pos, button: PointerButton::Primary, pressed, modifiers });
    h.run_steps(2);
}

#[test]
fn preference_is_off_in_older_cursor_settings() {
    let old: Cursors = serde_json::from_value(json!({"showOnlyCrosshairWhilePainting": true})).unwrap();
    assert!(old.show_only_crosshair_while_painting);
    assert!(!old.no_cursor_while_painting);
}

#[test]
fn hides_during_a_real_stroke_and_restores_the_tip_on_release() {
    let mut h = harness(Tool::Brush);
    h.state_mut().background_jobs = false;
    h.state_mut().run("layer.new.layer", json!({})).unwrap();
    h.state_mut().session.tools.brush.size = 40.0;
    WindowHost::of(&h.ctx).set_caps_lock(Some(false));
    h.state_mut().run("prefs.set", json!({"path": "cursors.brushTipOutline", "value": "thin"})).unwrap();
    let hidden = Cursor::Painted(PaintedCursor::Hidden);
    let crosshair = Cursor::Painted(PaintedCursor::PreciseCrosshair);
    for (hide, only_crosshair) in [(false, false), (true, false), (true, true)] {
        paint_prefs(&mut h, hide, only_crosshair);
        hover(&mut h, 100.0, 150.0, Modifiers::NONE);
        let tip = canvas_cursor(&h);
        assert!(
            matches!(
                tip,
                Cursor::Painted(PaintedCursor::Circle { weight: OutlineWeight::Thin, .. } | PaintedCursor::Outline { weight: OutlineWeight::Thin, .. })
            ),
            "{tip:?}"
        );
        primary(&mut h, 100.0, true, Modifiers::NONE);
        assert!(stroking(h.state()).is_some(), "the press starts a paint stroke");
        let expected = if only_crosshair {
            &crosshair
        } else if hide {
            &hidden
        } else {
            &tip
        };
        assert_eq!(&canvas_cursor(&h), expected);
        hover(&mut h, 110.0, 150.0, Modifiers::NONE);
        assert!(stroking(h.state()).is_some(), "the drag is still a paint stroke");
        if hide {
            assert_eq!(&canvas_cursor(&h), expected);
        }
        primary(&mut h, 110.0, false, Modifiers::NONE);
        assert!(stroking(h.state()).is_none(), "the release ends the stroke");
        hover(&mut h, 100.0, 150.0, Modifiers::NONE);
        assert_eq!(canvas_cursor(&h), tip, "the brush tip returns");
    }

    paint_prefs(&mut h, true, false);
    hover(&mut h, 100.0, 150.0, Modifiers::ALT);
    let sampler = canvas_cursor(&h);
    assert_ne!(sampler, hidden);
    primary(&mut h, 100.0, true, Modifiers::ALT);
    assert!(stroking(h.state()).is_none(), "the Alt press is owned by the sampler");
    assert_eq!(canvas_cursor(&h), sampler, "the sampler keeps its cursor with the button down");
    primary(&mut h, 100.0, false, Modifiers::ALT);
}

#[test]
fn caps_lock_keeps_the_brush_crosshair_and_the_block_eraser_icon_during_strokes() {
    let crosshair = Cursor::Painted(PaintedCursor::PreciseCrosshair);
    let hidden = Cursor::Painted(PaintedCursor::Hidden);
    for tool in [Tool::Brush, Tool::Eraser] {
        let mut h = harness(tool);
        h.state_mut().background_jobs = false;
        h.state_mut().run("layer.new.layer", json!({})).unwrap();
        h.state_mut().run("edit.fill", json!({"contents": "color", "color": "#ff8000"})).unwrap();
        h.state_mut().ui.tool_options.eraser_mode = "block".into();
        // In Normal Brush Tip mode a wide aliased cell returns the hidden SDK pointer;
        // Standard supplies a visible icon so we can observe the preference taking effect.
        h.state_mut().run("prefs.set", json!({"path": "cursors.painting", "value": "standard"})).unwrap();
        paint_prefs(&mut h, true, false);

        for caps in [false, true] {
            WindowHost::of(&h.ctx).set_caps_lock(Some(caps));
            hover(&mut h, 100.0, 150.0, Modifiers::NONE);
            let idle = canvas_cursor(&h);
            if caps && tool == Tool::Brush {
                assert_eq!(idle, crosshair);
            } else {
                assert!(
                    matches!(&idle, Cursor::Painted(PaintedCursor::Tool { icon, .. }) if *icon == crate::icons::tool_icon(tool)),
                    "expected the {tool:?} icon, got {idle:?}"
                );
            }

            primary(&mut h, 100.0, true, Modifiers::NONE);
            assert!(stroking(h.state()).is_some());
            assert_eq!(&canvas_cursor(&h), if caps { &idle } else { &hidden });
            primary(&mut h, 100.0, false, Modifiers::NONE);
            assert!(stroking(h.state()).is_none());
            assert_eq!(canvas_cursor(&h), idle);
        }
    }
}

fn check(h: &AppHarness, label: &str) -> (bool, Option<Toggled>) {
    let node = h.get_by_role_and_label(Role::CheckBox, label);
    let node = node.accesskit_node();
    (!node.is_disabled(), node.toggled())
}

fn toggle_with_keyboard(h: &mut AppHarness, label: &str) {
    h.get_by_role_and_label(Role::CheckBox, label).focus();
    h.run_steps(2);
    assert!(h.get_by_role_and_label(Role::CheckBox, label).is_focused());
    h.key_press(Key::Space);
    h.run_steps(2);
}

#[test]
fn mutually_exclusive_checkbox_drafts_can_be_changed_with_space() {
    let mut h = harness(Tool::Brush);
    paint_prefs(&mut h, true, true);
    h.state_mut().run("prefs.set", json!({"path": "interface.language", "value": "en"})).unwrap();
    h.run_steps(2);
    crate::prefs_ui::open_preferences(h.state_mut(), "cursors");
    h.run_steps(4);
    let on = (true, Some(Toggled::True));
    let off = (true, Some(Toggled::False));
    let disabled = (false, Some(Toggled::False));
    assert_eq!(check(&h, CROSSHAIR_LABEL), on);
    assert_eq!(check(&h, HIDE_LABEL), disabled);
    toggle_with_keyboard(&mut h, CROSSHAIR_LABEL);
    assert_eq!(check(&h, CROSSHAIR_LABEL), off);
    assert_eq!(check(&h, HIDE_LABEL), off, "clearing the effective option clears the stale hidden draft");
    toggle_with_keyboard(&mut h, HIDE_LABEL);
    assert_eq!(check(&h, HIDE_LABEL), on);
    assert_eq!(check(&h, CROSSHAIR_LABEL), disabled);
    assert!(h.state().session.prefs().cursors.show_only_crosshair_while_painting, "changes are still in the draft");
    crate::prefs_ui::apply_window(h.state_mut()).unwrap();
    assert!(h.state().session.prefs().cursors.no_cursor_while_painting);
    assert!(!h.state().session.prefs().cursors.show_only_crosshair_while_painting);
}

#[test]
fn no_cursor_stays_editable_under_standard_and_precise_and_carries_its_tooltip() {
    let mut h = harness(Tool::Brush);
    h.state_mut().run("prefs.set", json!({"path": "interface.language", "value": "en"})).unwrap();
    crate::prefs_ui::open_preferences(h.state_mut(), "cursors");
    h.run_steps(4);
    let description = h.get_by_role_and_label(Role::CheckBox, HIDE_LABEL).accesskit_node().description();
    assert!(description.is_some_and(|text| !text.is_empty()), "No Cursor carries a tooltip");
    for painting in ["Standard", "Precise"] {
        h.get_by_role_and_label(Role::Group, "Painting Cursors").get_by_role_and_label(Role::RadioButton, painting).click();
        h.run_steps(3);
        assert_eq!(check(&h, CROSSHAIR_LABEL), (false, Some(Toggled::False)), "{painting}");
        assert_eq!(check(&h, HIDE_LABEL), (true, Some(Toggled::False)), "{painting}");
        toggle_with_keyboard(&mut h, HIDE_LABEL);
        assert_eq!(check(&h, HIDE_LABEL), (true, Some(Toggled::True)), "{painting}");
        toggle_with_keyboard(&mut h, HIDE_LABEL);
    }
}
