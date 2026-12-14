//! #19007: synthetic pen-end switching projects geometry without changing either tool's brush.
use crate::PhotocraftApp;
use crate::canvas::testing;
use crate::state::Tool;
use crate::stylus::{PenSample, Stylus};
use egui::Modifiers;
use photocraft_engine::BrushSettings;
use photocraft_paint::{GrayTile, TipShape};
use serde_json::{Value, json};

const PATH: &str = "tools.eraseWithBrushTipOnStylusEraser";

fn app(enabled: bool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.background_jobs = false;
    app.run("file.new", json!({"width": 96, "height": 96, "background": "white"})).unwrap();
    app.run("layer.new.layer", json!({})).unwrap();
    app.run("edit.fill", json!({"color": "#ab5432"})).unwrap();
    app.run("prefs.set", json!({"path": PATH, "value": enabled})).unwrap();
    app.ui.tool = Tool::Brush;
    app.ui.brush_tool = Tool::Brush;
    *app.session.tools.brush = BrushSettings { size: 31.0, hardness: 0.35, angle: 27.0, roundness: 0.4, flip_x: true, ..Default::default() };
    let eraser = BrushSettings { size: 7.0, hardness: 1.0, flow: 0.61, opacity: 0.72, pressure_size: true, pressure_opacity: true, ..Default::default() };
    app.ui.tool_brushes.push((Tool::Eraser, eraser));
    app.sync_views();
    app
}

fn end(app: &mut PhotocraftApp, eraser: bool) {
    app.stylus.feed.set(Some(PenSample { eraser, pressure: 0.4, ..Default::default() }));
    Stylus::sync_eraser_tool(app);
    crate::paint_mouse::sync_tool_brush(app);
}

fn resolved(app: &PhotocraftApp) -> BrushSettings {
    let patch = Stylus::eraser_tip_params(app).unwrap();
    photocraft_engine::brush_cmds::resolve_brush(&app.session, &json!({"brush": patch, "points": [[20,20,0.4]]}), "paint.stroke").unwrap()
}

#[test]
fn new_and_legacy_preferences_default_off_and_round_trip_through_commands() {
    assert!(!photocraft_engine::prefs::Tools::default().erase_with_brush_tip_on_stylus_eraser);
    assert!(!serde_json::from_value::<photocraft_engine::prefs::Tools>(json!({"useTabletPressure": false})).unwrap().erase_with_brush_tip_on_stylus_eraser);
    let mut app = app(false);
    assert_eq!(app.run("prefs.get", json!({"path": PATH})).unwrap(), json!(false));
    app.run("prefs.set", json!({"path": PATH, "value": true})).unwrap();
    let saved = serde_json::to_value(&app.session.prefs().tools).unwrap();
    assert!(serde_json::from_value::<photocraft_engine::prefs::Tools>(saved).unwrap().erase_with_brush_tip_on_stylus_eraser);
    app.run("prefs.reset", json!({"path": PATH})).unwrap();
    assert_eq!(app.run("prefs.get", json!({"path": PATH})).unwrap(), json!(false));
}

#[test]
fn the_tip_patch_preserves_eraser_dynamics_pressure_transfer_pose_and_dual_geometry() {
    let mut app = app(true);
    end(&mut app, true);
    app.session.tools.brush.dual_brush.enabled = true;
    app.session.tools.brush.dual_brush.size = 11.0;
    app.session.tools.brush.shape_dynamics.enabled = true;
    app.session.tools.brush.shape_dynamics.size.minimum = 0.23;
    app.session.tools.brush.transfer.enabled = true;
    let eraser = (*app.session.tools.brush).clone();
    let actual = resolved(&app);
    let mut expected = eraser.clone();
    expected.size = 31.0;
    expected.hardness = 0.35;
    expected.angle = 27.0;
    expected.roundness = 0.4;
    expected.flip_x = true;
    // resolve_brush owns these session/stroke values; all other Eraser settings stay identical.
    expected.color = actual.color;
    expected.color_cmyk = actual.color_cmyk;
    expected.seed = actual.seed;
    assert_eq!(actual, expected);
    assert_eq!(*app.session.tools.brush, eraser);
}

#[test]
fn sampled_tip_shape_is_carried_without_replacing_eraser_spacing_or_dynamics() {
    let mut app = app(true);
    let tip = TipShape::Sampled(GrayTile::from_fn(4, 3, |x, y| if x == y { 1.0 } else { 0.0 }));
    app.session.tools.brush.tip = tip.clone().into();
    end(&mut app, true);
    let actual = resolved(&app);
    assert_eq!(*actual.tip, tip);
    assert_eq!(actual.spacing, app.session.tools.brush.spacing);
    assert_eq!(actual.shape_dynamics, app.session.tools.brush.shape_dynamics);
    assert_eq!(*app.session.tools.brush.tip, TipShape::Round);
}

#[test]
fn off_explicit_eraser_and_nonpainting_return_tools_keep_the_previous_behavior() {
    let mut app = app(false);
    end(&mut app, true);
    assert!(Stylus::eraser_tip_params(&app).is_none());
    app.run("prefs.set", json!({"path": PATH, "value": true})).unwrap();
    crate::tool_memory::select(&mut app, Tool::Eraser);
    assert!(Stylus::eraser_tip_params(&app).is_none());
    app.stylus.tool_before_eraser = Some(Tool::Move);
    assert!(Stylus::eraser_tip_params(&app).is_none());
}

#[test]
fn pen_tip_and_explicit_tool_switches_restore_their_own_brushes_and_autosave_keeps_eraser_tip() {
    let mut app = app(true);
    let brush = (*app.session.tools.brush).clone();
    end(&mut app, true);
    let eraser = (*app.session.tools.brush).clone();
    assert!(Stylus::eraser_tip_params(&app).is_some());
    let ctx = app.ctx().clone();
    crate::last_brush::persist(&mut app, &ctx);
    crate::tool_memory::persist(&mut app, &ctx);
    assert_eq!(app.session.prefs().last_brush["brush"]["size"], json!(eraser.size));
    end(&mut app, false);
    assert_eq!(app.ui.tool, Tool::Brush);
    assert_eq!(app.session.tools.brush.size, brush.size);
    assert_eq!(app.session.tools.brush.hardness, brush.hardness);
    assert_eq!(*app.session.tools.brush.tip, *brush.tip);
    end(&mut app, true);
    crate::tool_memory::select(&mut app, Tool::Pencil);
    crate::paint_mouse::sync_tool_brush(&mut app);
    assert!(Stylus::eraser_tip_params(&app).is_none());
    crate::tool_memory::select(&mut app, Tool::Eraser);
    crate::paint_mouse::sync_tool_brush(&mut app);
    assert_eq!(app.session.tools.brush.size, eraser.size);
    assert_eq!(app.session.tools.brush.hardness, eraser.hardness);
    assert_eq!(app.session.tools.brush.shape_dynamics, eraser.shape_dynamics);
}

#[test]
fn actual_canvas_erase_commits_the_projected_tip_only_when_enabled() {
    for enabled in [false, true] {
        let mut app = app(enabled);
        end(&mut app, true);
        let eraser = (*app.session.tools.brush).clone();
        let start = app.session.journal.len();
        testing::click(&mut app, [48.0, 48.0], Modifiers::NONE);
        let params: &Value = &app.session.journal[start..].iter().find(|(id, _)| id == "paint.stroke").expect("canvas committed the Eraser stroke").1;
        assert_eq!(params["erase"], json!(true));
        if enabled {
            assert_eq!(params["brush"]["size"], json!(31.0));
            assert_eq!(params["brush"]["hardness"], json!(0.35_f32));
        } else {
            assert!(params.get("brush").is_none());
        }
        assert_eq!(app.session.tools.brush.size, eraser.size);
        assert_eq!(app.session.tools.brush.hardness, eraser.hardness);
        assert_eq!(app.session.tools.brush.pressure_size, eraser.pressure_size);
    }
}

#[test]
fn tools_page_exposes_the_default_off_preference_and_cancel_keeps_it_off() {
    use egui::accesskit::{Role, Toggled};
    use egui_kittest::Harness;
    use egui_kittest::kittest::{NodeT as _, Queryable};
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1200.0)).with_max_steps(64).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), Default::default());
        app.background_jobs = false;
        crate::prefs_ui::open_preferences(&mut app, "tools");
        app
    });
    h.run_steps(5);
    let label = "Use Paintbrush Tip to Erase While Using a Stylus Eraser";
    let checkbox = h.get_by_role_and_label(Role::CheckBox, label);
    assert_eq!(checkbox.accesskit_node().toggled(), Some(Toggled::False));
    checkbox.click();
    h.run_steps(3);
    assert_eq!(h.get_by_role_and_label(Role::CheckBox, label).accesskit_node().toggled(), Some(Toggled::True));
    assert!(!h.state().session.prefs().tools.erase_with_brush_tip_on_stylus_eraser);
    let id = h.state().framework.dialogs.open_dialogs().into_iter().find(|dialog| dialog.key.as_deref() == Some("preferences")).unwrap().id;
    let ctx = h.ctx.clone();
    crate::dialogs::cancel(h.state_mut(), &ctx, id).unwrap();
    h.run_steps(3);
    assert!(!h.state().session.prefs().tools.erase_with_brush_tip_on_stylus_eraser);
}
