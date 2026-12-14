use crate::app::framework::BuildApp as _;
use egui::{Modifiers, PointerButton, vec2};
use egui_kittest::{Harness, kittest::Queryable};
use serde_json::json;

use crate::{
    PhotocraftApp,
    smart_filter_dialog::tests::{app, smart},
};

/// The app with a recorded Smart Object, in a `width`-point dock and the given theme, ready to click.
fn harness(width: f32, scale: f32, theme: crate::theme::AppTheme) -> Harness<'static, Box<PhotocraftApp>> {
    let (app, _) = app(8, "rgb");
    let id = theme.id().clone();
    let mut h =
        Harness::builder().with_size(vec2(1200.0, 850.0)).with_pixels_per_point(scale).with_step_dt(1.0 / 60.0).with_max_steps(64).build_eframe(move |cc| {
            PhotocraftApp::setup_context(&cc.egui_ctx, theme);
            app
        });
    let ctx = h.ctx.clone();
    let (req, _rx) =
        crate::control::ControlRequest::new("ui.set", json!({"theme":id,"dockWidth":width,"dock":{"collapsed":["color","properties","history","navigator"]}}));
    crate::control::handle(h.state_mut(), &ctx, &req);
    h.run_steps(5);
    h
}

/// Click `at` with the primary button, hovering first so the row reacts.
/// Whether the open adjustment dialog has a tone picker armed.
fn picker_armed(app: &PhotocraftApp) -> bool {
    crate::adjust_dialog::open_value(app).and_then(|open| crate::adjust_dialog::hosted(app, open.id)).is_some_and(|dialog| dialog.picker().is_some())
}

/// The Curves graph of channel `channel`: the smallest group the dialog labels with it (the editor around it carries
/// the same label).
fn curve_graph(h: &Harness<'_, Box<PhotocraftApp>>, channel: &str) -> egui::Rect {
    h.query_all_by_role_and_label(egui::accesskit::Role::Group, channel)
        .map(|node| node.rect())
        .min_by(|a, b| a.area().total_cmp(&b.area()))
        .expect("the Curves graph is shown")
}

fn click(h: &mut Harness<'_, Box<PhotocraftApp>>, at: egui::Pos2) {
    h.hover_at(at);
    h.run_steps(1);
    h.event(egui::Event::PointerButton { pos: at, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.run_steps(1);
    h.event(egui::Event::PointerButton { pos: at, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(2);
}

/// The fields of the newest open dialog, whatever its type. An adjustment dialog shows its engine parameters, the form
/// its command takes (its framework fields are the editor's own value).
fn fields(app: &PhotocraftApp) -> serde_json::Value {
    let open = app.framework.dialogs.open_dialogs().pop().expect("an open dialog");
    if crate::adjust_dialog::hosted(app, open.id).is_some() {
        return crate::adjust_dialog::command_params(app, open.id);
    }
    open.fields.expect("an open dialog with fields")
}

/// Sets `field` of the newest open dialog; an adjustment dialog takes it as an engine parameter.
fn set(app: &mut PhotocraftApp, ctx: &egui::Context, field: &str, value: serde_json::Value) {
    let id = app.framework.dialogs.open_dialogs().pop().expect("an open dialog").id;
    if crate::adjust_dialog::hosted(app, id).is_some() {
        let mut params = crate::adjust_dialog::command_params(app, id);
        params[field] = value;
        assert!(crate::adjust_dialog::apply_params(app, id, &params), "the dialog refused `{field}`");
        return;
    }
    app.framework.dialogs.set_json_field(ctx, id, field, value).unwrap();
}

/// OK on the newest open dialog.
fn confirm(app: &mut PhotocraftApp) {
    let id = app.framework.dialogs.open_dialogs().pop().expect("an open dialog").id;
    crate::dialogs::testing::confirm(app, id).unwrap();
}

/// OK on the newest open dialog, which refuses it; the refusal is the error text.
fn confirm_refused(app: &mut PhotocraftApp) -> String {
    let id = app.framework.dialogs.open_dialogs().pop().expect("an open dialog").id;
    crate::dialogs::testing::confirm(app, id).expect_err("the dialog refuses OK")
}

/// Cancel on the newest open dialog.
fn cancel(app: &mut PhotocraftApp) {
    let id = app.framework.dialogs.open_dialogs().pop().expect("an open dialog").id;
    crate::dialogs::testing::cancel(app, id).unwrap();
}

/// An adjustment on a Smart Object reopens its editor with the stored values and OK updates it in one step; Invert has no editor.
#[test]
fn adjustment_editor_reopens_stored_parameters_and_updates_instead_of_appending() {
    let (mut app, layer) = app(8, "rgb");
    app.run("image.adjustments.hueSaturation", json!({"hue":35,"saturation":12,"lightness":-7})).unwrap();
    let ctx = egui::Context::default();
    let sm = smart(&app, layer).clone();
    super::open_editor(&mut app, &ctx, layer.0, &sm, 2);
    crate::dialogs::testing::show(&mut app);
    assert_eq!(fields(&app)["hue"].as_f64(), Some(35.0));
    set(&mut app, &ctx, "hue", json!(75));
    let idx = app.session.active_index().unwrap();
    assert!(!crate::adjust_preview::on_layer(&mut app, idx));
    assert!(crate::canvas::ensure_filter_preview(&mut app, idx, &ctx).is_some());
    let steps = app.session.active().unwrap().history.past_len();
    confirm(&mut app);
    assert_eq!(smart(&app, layer).smart_filters.len(), 3);
    assert_eq!(smart(&app, layer).smart_filters[2].params["hue"].as_f64(), Some(75.0));
    assert_eq!(app.session.active().unwrap().history.past_len(), steps + 1);
    app.run("edit.undo", json!({})).unwrap();
    assert_eq!(smart(&app, layer).smart_filters[2].params["hue"].as_f64(), Some(35.0));
    app.run("image.adjustments.invert", json!({})).unwrap();
    let sm = smart(&app, layer).clone();
    super::open_editor(&mut app, &ctx, layer.0, &sm, 3);
    crate::dialogs::testing::show(&mut app);
    assert!(app.framework.dialogs.open_dialogs().is_empty(), "Invert has no parameter editor");
}

/// Records `command` on a Smart Object in a `mode` document, opens the filter's editor, lets it
/// draw and confirms with no edit. The filter's stored params afterwards.
fn stored_after_confirming_unedited(mode: &str, command: &str, recorded: &serde_json::Value) -> serde_json::Value {
    let (mut app, layer) = app(8, mode);
    app.run(command, recorded.clone()).unwrap();
    let sm = smart(&app, layer).clone();
    let index = sm.smart_filters.len() - 1;
    assert_eq!(sm.smart_filters[index].command, command);
    let mut h = Harness::builder()
        .with_context(app.ctx().clone())
        .with_size(vec2(1200.0, 900.0))
        .build_app(|ui, app: &mut PhotocraftApp| crate::dialogs::run(app, ui), app);
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    let ctx = h.ctx.clone();
    super::open_editor(h.state_mut(), &ctx, layer.0, &sm, index);
    h.run_steps(2);
    h.run_steps(3);
    confirm(h.state_mut());
    let after = smart(h.state(), layer);
    assert_eq!(after.smart_filters.len(), sm.smart_filters.len(), "{command}: no filter was stacked");
    after.smart_filters[index].params.clone()
}

/// Opening an adjustment smart filter and pressing OK changes nothing it renders, whichever of a
/// setting's equivalent keys it was recorded with: the keys the dialog starts with must not be
/// read over the recorded ones.
#[test]
fn confirming_an_unedited_adjustment_smart_filter_keeps_what_it_renders() {
    use photocraft_doc::ColorMode::{Cmyk, Lab, Rgb};
    use photocraft_engine::adjust_params::{default_for, from_params};
    let dim = json!([[0, 0], [128, 64], [255, 255]]);
    let lift = json!([[0, 40], [255, 255]]);
    let drawn: Vec<f64> = (0..photocraft_doc::adjust::CURVE_MAP_LEN).map(|level| level as f64 * 0.5).collect();
    let jagged: Vec<f64> = (0..photocraft_doc::adjust::CURVE_MAP_LEN).map(|level| if level % 2 == 0 { 40.0 } else { 200.0 }).collect();
    let cases = [
        ("lab", Lab, "curves", json!({"pencil": true, "smooth": 2, "points": jagged})),
        ("rgb", Rgb, "curves", json!({"pencil": true, "smooth": 2, "points": jagged})),
        ("lab", Lab, "curves", json!({"points": dim})),
        ("lab", Lab, "curves", json!({"points": [[0, 0], [128.01234, 64.05678], [255, 255]]})),
        ("lab", Lab, "curves", json!({"points": dim, "a": lift})),
        ("lab", Lab, "curves", json!({"lightness": dim})),
        ("lab", Lab, "curves", json!({"pencil": true, "points": drawn})),
        ("lab", Lab, "levels", json!({"inBlack": 30, "gamma": 1.5})),
        ("lab", Lab, "levels", json!({"inBlack": 30.01234, "gamma": 1.56789})),
        ("lab", Lab, "levels", json!({"inWhite": 200, "a": {"inBlack": 12}})),
        ("lab", Lab, "levels", json!({"lightness": {"inBlack": 30}})),
        ("rgb", Rgb, "curves", json!({"points": dim, "red": lift})),
        ("rgb", Rgb, "curves", json!({"gray": dim})),
        ("rgb", Rgb, "curves", json!({"pencil": true, "points": drawn})),
        ("rgb", Rgb, "levels", json!({"inWhite": 200, "blue": {"gamma": 0.8}})),
        ("cmyk", Cmyk, "curves", json!({"points": dim})),
        ("cmyk", Cmyk, "curves", json!({"black": dim})),
        ("cmyk", Cmyk, "levels", json!({"inBlack": 30})),
        ("rgb", Rgb, "photoFilter", json!({"filter": "red"})),
        ("rgb", Rgb, "channelMixer", json!({"monochrome": true})),
        ("rgb", Rgb, "hueSaturation", json!({"colorize": true})),
        ("rgb", Rgb, "brightnessContrast", json!({"brightness": 40})),
    ];
    let mut changed = Vec::new();
    for (mode, color_mode, kind, recorded) in cases {
        let read = |params: &serde_json::Value| from_params(kind, params, None, color_mode).unwrap();
        assert_ne!(read(&recorded), default_for(kind, color_mode).unwrap(), "{mode} {kind} {recorded}: the case must record something");
        let stored = stored_after_confirming_unedited(mode, &format!("image.adjustments.{kind}"), &recorded);
        if read(&stored) != read(&recorded) {
            changed.push(format!("{mode} {kind} {recorded} became {stored}"));
        }
    }
    assert!(changed.is_empty(), "{}", changed.join("\n"));
}

/// The editor's controls show what the filter renders: in Lab the top-level `points` and Levels
/// keys are the Lightness channel, which the dialog edits under `lightness`.
#[test]
fn a_lab_tone_smart_filter_opens_with_its_settings_on_the_lightness_channel() {
    let (mut app, layer) = app(8, "lab");
    let dim = json!([[0.0, 0.0], [128.0, 64.0], [255.0, 255.0]]);
    app.run("image.adjustments.curves", json!({"points": dim})).unwrap();
    app.run("image.adjustments.levels", json!({"inBlack": 30})).unwrap();
    let sm = smart(&app, layer).clone();
    let ctx = egui::Context::default();

    super::open_editor(&mut app, &ctx, layer.0, &sm, 2);
    crate::dialogs::testing::show(&mut app);
    let shown = fields(&app);
    assert_eq!(shown["lightness"], dim);
    assert_eq!(shown["points"], dim, "both keys say the same");
    cancel(&mut app);

    super::open_editor(&mut app, &ctx, layer.0, &sm, 3);
    crate::dialogs::testing::show(&mut app);
    let shown = fields(&app);
    assert_eq!(shown["lightness"]["inBlack"].as_f64(), Some(30.0));
    assert_eq!(shown["inBlack"].as_f64(), Some(30.0), "both keys say the same");
}

/// Settings the engine can't read still open, as recorded, for OK to report on; the dialog and the
/// Smart Filter are left as they are, without a panic.
#[test]
fn an_unreadable_adjustment_smart_filter_opens_with_its_recorded_values() {
    let (mut app, layer) = app(8, "lab");
    app.run("image.adjustments.curves", json!({"points": [[0, 0], [255, 255]]})).unwrap();
    let mut sm = smart(&app, layer).clone();
    sm.smart_filters[2].params = json!({"points": "not a curve"});
    super::open_editor(&mut app, &egui::Context::default(), layer.0, &sm, 2);
    crate::dialogs::testing::show(&mut app);
    assert_eq!(fields(&app)["points"], json!("not a curve"));
}

/// ⌘I on a Smart Object adds the ordinary Invert as a smart filter, and undo/redo leave the source contents alone.
#[test]
fn ctrl_i_uses_existing_invert_command_and_undo_redo_keep_the_source() {
    let mut h = harness(290.0, 1.0, Default::default());
    let layer = h.state().session.active().unwrap().active_layer.unwrap();
    let before = smart(h.state(), layer).clone();
    let source = photocraft_engine::smart_cmds::contents_of(&h.state().session.active().unwrap().doc, layer).unwrap();
    let steps = h.state().session.active().unwrap().history.past_len();
    h.key_press_modifiers(Modifiers::COMMAND, egui::Key::I);
    h.run_steps(4);
    let sm = smart(h.state(), layer);
    assert_eq!(sm.smart_filters.len(), 3);
    assert_eq!(sm.smart_filters[2].command, "image.adjustments.invert");
    assert_eq!(photocraft_engine::smart_cmds::contents_of(&h.state().session.active().unwrap().doc, layer).unwrap(), source);
    assert_ne!(sm.cache.as_ref().unwrap().pixel(8, 8), before.cache.as_ref().unwrap().pixel(8, 8));
    assert_eq!(h.state().session.active().unwrap().history.past_len(), steps + 1);
    h.state_mut().run("edit.undo", json!({})).unwrap();
    assert_eq!(smart(h.state(), layer).smart_filters.len(), 2);
    h.state_mut().run("edit.redo", json!({})).unwrap();
    assert_eq!(smart(h.state(), layer).smart_filters.len(), 3);
}

/// A recorded filter that lacks a parameter reopens with the schema default for it, not with the
/// value the user last used in that filter's dialog; the parameters it does hold still win.
#[test]
fn filter_editor_starts_missing_parameters_from_defaults_not_remembered_values() {
    let (mut app, layer) = app(8, "rgb");
    let command = "filter.sharpen.smartSharpen";
    app.session.prefs.edit(|p| {
        p.dialogs.insert(command.into(), json!({"reduceNoise": 60, "radius": 9}));
    });
    // The dialogs' last-used values live in the framework's remembered section: move the seeded ones there, as startup does.
    app.framework.move_memories(&mut app.session);
    let mut sm = smart(&app, layer).clone();
    let index = sm.smart_filters.iter().position(|f| f.command == command).unwrap();
    sm.smart_filters[index].params = json!({"amount": 125, "radius": 2});

    // A dialog keeps only the values it was opened with until its first pass seeds the rest from the schema.
    let mut h = Harness::builder()
        .with_context(app.ctx().clone())
        .with_size(vec2(1200.0, 900.0))
        .build_app(|ui, app: &mut PhotocraftApp| crate::dialogs::run(app, ui), app);
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    let ctx = h.ctx.clone();
    super::open_editor(h.state_mut(), &ctx, layer.0, &sm, index);
    h.run_steps(2);
    h.run_steps(3);
    let shown = fields(h.state());
    assert_eq!(shown["reduceNoise"].as_f64(), Some(10.0), "the spec default, not the remembered 60");
    assert_eq!(shown["amount"].as_f64(), Some(125.0));
    assert_eq!(shown["radius"].as_f64(), Some(2.0), "recorded values beat the remembered 9");
    cancel(h.state_mut());
    h.run_steps(2);

    // A plain Filter menu dialog still starts from the remembered values.
    crate::menus::invoke(h.state_mut(), &ctx, command, serde_json::Value::Null).unwrap();
    h.run_steps(3);
    assert_eq!(fields(h.state())["reduceNoise"].as_f64(), Some(60.0));
}

/// A captured tone filter must visibly affect its CPU preview, not merely retain parameters.
fn assert_tone_preview_is_non_neutral(app: &mut PhotocraftApp, ctx: &egui::Context, kind: &str) {
    let idx = app.session.active_index().unwrap();
    let saved = fields(app);
    let mode = app.session.active().unwrap().doc.mode;
    crate::canvas::ensure_filter_preview(app, idx, ctx).unwrap();
    let rendered = photocraft_compose::flatten(app.filter_preview.as_ref().unwrap().result.as_ref().unwrap()).px.clone();
    let neutral = photocraft_engine::adjust_params::to_params(&photocraft_engine::adjust_params::default_for(kind, mode).unwrap());
    for (key, value) in neutral.as_object().unwrap() {
        set(app, ctx, key, value.clone());
    }
    crate::canvas::ensure_filter_preview(app, idx, ctx).unwrap();
    let identity = photocraft_compose::flatten(app.filter_preview.as_ref().unwrap().result.as_ref().unwrap()).px.clone();
    assert_ne!(rendered, identity, "{mode:?} {kind}: the recorded filter must affect the preview");
    for (key, value) in saved.as_object().unwrap() {
        set(app, ctx, key, value.clone());
    }
    crate::canvas::ensure_filter_preview(app, idx, ctx).unwrap();
}

/// Each-choice set: every mode x kind and every view appears. View 2 (`Color(1)`) runs with all six
/// mode x kind pairs because its forbidden channel name (Green, Magenta, a) depends on the mode; the
/// other views run once, spread over modes and kinds, since `target_context` returns early for any
/// Smart Filter, so every view reaches the same guard.
const TONE_FILTER_CASES: [(&str, &str, usize); 11] = [
    ("rgb", "levels", 2),
    ("rgb", "curves", 2),
    ("lab", "levels", 2),
    ("lab", "curves", 2),
    ("cmyk", "levels", 2),
    ("cmyk", "curves", 2),
    ("rgb", "curves", 0),
    ("lab", "levels", 1),
    ("cmyk", "curves", 3),
    ("rgb", "levels", 4),
    ("lab", "curves", 5),
];

/// One case: `view` 0..5 is the alpha channel, layer mask target, colour component `Color(1)`, smart-object mask UI target, Quick Mask, filter mask UI target.
fn tone_filter_case(mode: &str, kind: &str, view: usize) {
    use photocraft_engine::{adjust_params, channel_cmds::ChannelTarget};
    let (mut app, layer) = app(8, mode);
    let command = format!("image.adjustments.{kind}");
    let color_mode = app.session.active().unwrap().doc.mode;
    let mut recorded = adjust_params::to_params(&adjust_params::default_for(kind, color_mode).unwrap());
    let key = if mode == "lab" {
        "lightness"
    } else if kind == "curves" {
        "points"
    } else {
        ""
    };
    if kind == "levels" {
        if key.is_empty() {
            recorded["gamma"] = json!(1.4);
        } else {
            recorded[key]["gamma"] = json!(1.4);
        }
    } else {
        recorded[key] = json!([[0, 0], [128, 180], [255, 255]]);
    }
    app.run(&command, recorded.clone()).unwrap();
    app.run("layer.layerMask.revealAll", json!({})).unwrap();
    app.run("channel.new", json!({"name":"Saved sky", "fill":"white"})).unwrap();
    if view == 4 {
        app.run("select.editInQuickMaskMode", json!({})).unwrap();
    }
    app.session.active_mut().unwrap().channel_view.target = match view {
        0 => ChannelTarget::Alpha(0),
        1 => ChannelTarget::LayerMask,
        2 => ChannelTarget::Color(1),
        _ => ChannelTarget::Composite,
    };
    app.ui.mask_target = view == 3;
    app.ui.filter_mask_target = (view == 5).then_some(layer.0);
    let before = app.session.active().unwrap().doc.clone();
    let filters = smart(&app, layer).clone();
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(1200.0, 900.0)).build_app(|ui, app| crate::dialogs::run(app, ui), app);
    PhotocraftApp::setup_context(&h.ctx, Default::default());
    let ctx = h.ctx.clone();
    super::open_editor(h.state_mut(), &ctx, layer.0, &filters, 2);
    h.run_steps(2);
    let values = fields(h.state());
    assert_eq!(values.get("target"), None, "{mode} {kind} view={view}: no channel target is added to a Smart Filter");
    let read = |p: &serde_json::Value| adjust_params::from_params(kind, p, None, color_mode).unwrap();
    assert_eq!(read(&values), read(&recorded), "{mode} {kind} view={view}: recorded colour settings survive reopening");
    h.run_steps(3);
    let names: Vec<_> = h.query_all_by_role(egui::accesskit::Role::ComboBox).filter_map(|n| n.value()).collect();
    let expected = match mode {
        "lab" => "Lightness",
        "cmyk" => "CMYK",
        _ => "RGB",
    };
    assert!(names.iter().any(|n| n == expected), "{mode} {kind} view={view}: {names:?}");
    assert!(
        !names.iter().any(|n| n == "Saved sky" || n == "Quick Mask" || n == "Smart Object Mask" || n == "Green" || n == "Magenta" || n == "a"),
        "{names:?}"
    );
    let ctx = h.ctx.clone();
    let idx = h.state().session.active_index().unwrap();
    assert!(crate::canvas::ensure_filter_preview(h.state_mut(), idx, &ctx).is_some());
    assert_tone_preview_is_non_neutral(h.state_mut(), &ctx, kind);
    assert!(std::sync::Arc::ptr_eq(&h.state().session.active().unwrap().doc, &before), "preview never writes to the selected plane");
    let shown = photocraft_compose::flatten(h.state().filter_preview.as_ref().unwrap().result.as_ref().unwrap()).px.clone();
    confirm(h.state_mut());
    assert_eq!(shown, photocraft_compose::flatten(&h.state().session.active().unwrap().doc).px, "{mode} {kind} view={view}: preview matches commit");
    assert_eq!(smart(h.state(), layer).smart_filters.len(), 3);
    assert_eq!(read(&smart(h.state(), layer).smart_filters[2].params), read(&recorded));
    let after = &h.state().session.active().unwrap().doc;
    assert_eq!(after.channels, before.channels);
    assert_eq!(after.quick_mask, before.quick_mask);
    assert_eq!(after.layer(layer).unwrap().mask, before.layer(layer).unwrap().mask);
}

/// Re-editing a whole-image tone Smart Filter keeps its colour controls and stored records,
/// even when a colour component, alpha, Quick Mask or either layer-mask UI target is selected.
#[test]
fn tone_filter_editor_ignores_current_channel_target() {
    for (mode, kind, view) in TONE_FILTER_CASES {
        tone_filter_case(mode, kind, view);
    }
}

/// Whole-image Curves stored through the gray alias reopen without changing their rendered effect.
#[test]
fn rabbit_whole_image_curves_alias_survives_reopening() {
    for mode in ["rgb", "lab", "cmyk"] {
        for depth in [8, 16, 32] {
            for recorded in [
                json!({"gray":[[0,255],[255,0]]}),
                json!({"gray":(0..256).map(|i|255-i).collect::<Vec<_>>(),"pencil":true,"smooth":2}),
                json!({"gray":"ignored","points":[[0,255],[255,0]]}),
            ] {
                let (mut app, layer) = app(depth, mode);
                app.run("image.adjustments.curves", recorded.clone()).unwrap();
                let before = app.session.active().unwrap().doc.clone();
                let original = photocraft_compose::flatten(&before).px.clone();
                let filters = smart(&app, layer).clone();
                let ctx = egui::Context::default();
                super::open_editor(&mut app, &ctx, layer.0, &filters, 2);
                crate::dialogs::testing::show(&mut app);
                assert!(fields(&app).get("gray").is_none(), "the alias must be consumed before defaults");
                let idx = app.session.active_index().unwrap();
                crate::canvas::ensure_filter_preview(&mut app, idx, &ctx).unwrap();
                let shown = photocraft_compose::flatten(app.filter_preview.as_ref().unwrap().result.as_ref().unwrap()).px.clone();
                assert_eq!(shown, original, "{mode} {depth}: reopening preserves the stored effect");
                assert!(std::sync::Arc::ptr_eq(&before, &app.session.active().unwrap().doc));
                confirm(&mut app);
                assert_eq!(shown, photocraft_compose::flatten(&app.session.active().unwrap().doc).px, "{mode} {depth}: confirm matches preview");
                assert_eq!(smart(&app, layer).smart_filters.len(), filters.smart_filters.len());
            }
        }
    }
}

/// A document switch through the control channel leaves the modal open but hides stale controls.
#[test]
fn rabbit_stale_tone_filter_dialog_hides_controls_until_the_original_document_returns() {
    for kind in ["levels", "curves"] {
        let (mut app, layer) = app(8, "rgb");
        let command = format!("image.adjustments.{kind}");
        app.run(&command, if kind == "levels" { json!({"gamma":2}) } else { json!({"points":[[0,255],[255,0]]}) }).unwrap();
        let original = app.session.active().unwrap().doc.clone();
        let filters = smart(&app, layer).clone();
        app.run("file.new", json!({"width":32,"height":24,"mode":"lab"})).unwrap();
        let other = app.session.active().unwrap().doc.clone();
        assert!(app.session.set_active(0));
        let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(1200.0, 900.0)).build_app(|ui, app| crate::dialogs::run(app, ui), app);
        PhotocraftApp::setup_context(&h.ctx, Default::default());
        let ctx = h.ctx.clone();
        super::open_editor(h.state_mut(), &ctx, layer.0, &filters, 2);
        h.run_steps(2);
        h.run_steps(3);
        assert!(h.query_all_by_role(egui::accesskit::Role::ComboBox).any(|n| n.value().as_deref() == Some("RGB")));
        assert!(h.state_mut().session.set_active(1));
        h.run_steps(3);
        assert_eq!(h.state().framework.dialogs.open_dialogs().len(), 1);
        assert!(h.query_all_by_role(egui::accesskit::Role::ComboBox).next().is_none(), "stale targets cannot expose the other document's editor");
        assert!(h.query_by_label("The adjustment target is missing or unavailable.").is_some());
        assert!(!picker_armed(h.state()));
        assert!(std::sync::Arc::ptr_eq(&other, &h.state().session.active().unwrap().doc));
        assert!(h.state_mut().session.set_active(0));
        h.run_steps(3);
        assert!(std::sync::Arc::ptr_eq(&original, &h.state().session.active().unwrap().doc));
        assert!(h.query_all_by_role(egui::accesskit::Role::ComboBox).any(|n| n.value().as_deref() == Some("RGB")));
        assert!(h.state_mut().session.set_active(1));
        confirm_refused(h.state_mut());
        assert!(std::sync::Arc::ptr_eq(&other, &h.state().session.active().unwrap().doc), "OK on a stale dialog changes nothing");
    }
}

/// Malformed whole-image Curves aliases remain preview/commit errors instead of identity curves.
#[test]
fn rabbit_invalid_whole_curves_alias_does_not_turn_neutral() {
    for mode in ["rgb", "lab", "cmyk"] {
        for bad in [json!({"gray":"bad"}), json!({"gray":[[0,0]]}), json!({"gray":[0,1,2],"pencil":true})] {
            let (mut app, layer) = app(8, mode);
            app.run("image.adjustments.curves", json!({"points":[[0,255],[255,0]]})).unwrap();
            let before = app.session.active().unwrap().doc.clone();
            let target = crate::smart_filter_dialog::target(&app, layer, 2).unwrap();
            assert!(crate::adjust_dialog::open_smart_filter(&mut app, "image.adjustments.curves", &bad, target).is_some());
            assert!(fields(&app).get("points").is_none(), "invalid aliases cannot be hidden by defaults");
            let idx = app.session.active_index().unwrap();
            assert!(crate::canvas::ensure_filter_preview(&mut app, idx, &egui::Context::default()).is_none());
            assert!(app.filter_preview.as_ref().is_none_or(|preview| preview.result.is_none()));
            confirm_refused(&mut app);
            assert!(std::sync::Arc::ptr_eq(&before, &app.session.active().unwrap().doc), "OK on an invalid alias changes nothing");
        }
    }
}

/// Whole-image Levels aliases show the recorded gamma and cannot override a subsequent edit.
#[test]
fn rabbit_whole_image_levels_alias_is_visible_and_editable() {
    for mode in ["rgb", "cmyk"] {
        for depth in [8, 16, 32] {
            let (mut app, layer) = app(depth, mode);
            // A neutral CMYK adjustment still takes the existing colour-conversion path.
            // Compare with the same public neutral command, rather than omitting that stage.
            let mut oracle = photocraft_engine::Session::new();
            oracle.add_document(app.session.active().unwrap().doc.as_ref().clone(), None);
            oracle.select_layer(layer).unwrap();
            oracle.execute("image.adjustments.levels", json!({"gamma":1})).unwrap();
            let neutral = photocraft_compose::flatten(&oracle.active().unwrap().doc).px.clone();
            app.run("image.adjustments.levels", json!({"gray":{"gamma":2}})).unwrap();
            let filters = smart(&app, layer).clone();
            let ctx = egui::Context::default();
            super::open_editor(&mut app, &ctx, layer.0, &filters, 2);
            crate::dialogs::testing::show(&mut app);
            let shown = fields(&app);
            assert_eq!(shown["gamma"], json!(2.0));
            assert!(shown.get("gray").is_none());
            set(&mut app, &ctx, "gamma", json!(1.0));
            let idx = app.session.active_index().unwrap();
            crate::canvas::ensure_filter_preview(&mut app, idx, &ctx).unwrap();
            let shown = photocraft_compose::flatten(app.filter_preview.as_ref().unwrap().result.as_ref().unwrap()).px.clone();
            assert!(shown == neutral, "{mode} {depth}: the visible edit matches a neutral Levels command");
            confirm(&mut app);
            assert_eq!(shown, photocraft_compose::flatten(&app.session.active().unwrap().doc).px);
            assert!(smart(&app, layer).smart_filters[2].params.get("gray").is_none());
        }
    }
}

/// A smart object in a `mode` document with `command` recorded as its one smart filter, and its layer id.
fn adjustment_filter(mode: &str, command: &str, params: serde_json::Value) -> (Box<PhotocraftApp>, u64) {
    let mut s = photocraft_engine::Session::new();
    s.execute("file.new", json!({"width": 64, "height": 48, "mode": mode})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    s.execute("edit.fill", json!({"contents": "black"})).unwrap();
    let id = s.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap()["layer"].as_u64().unwrap();
    s.execute(command, params).unwrap();
    let mut app = PhotocraftApp::new(s, crate::Services::default());
    app.background_jobs = false;
    (app, id)
}

/// The smart object on layer `id`.
fn recorded(app: &PhotocraftApp, id: u64) -> photocraft_doc::SmartObject {
    match &app.session.active().unwrap().doc.layer(photocraft_doc::LayerId(id)).unwrap().content {
        photocraft_doc::LayerContent::Smart(sm) => sm.clone(),
        other => panic!("expected a smart object, got {}", other.kind_name()),
    }
}

/// The app in a harness with the editor of the layer's first smart filter open.
fn edit_first_filter(app: Box<PhotocraftApp>, id: u64) -> Harness<'static, Box<PhotocraftApp>> {
    let sm = recorded(&app, id);
    let mut h = Harness::builder()
        .with_context(app.ctx().clone())
        .with_size(vec2(1200.0, 900.0))
        .build_app(|ui, app: &mut PhotocraftApp| crate::dialogs::run(app, ui), app);
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    let ctx = h.ctx.clone();
    super::open_editor(h.state_mut(), &ctx, id, &sm, 0);
    h.run_steps(2);
    h.run_steps(3);
    h
}

/// Monochrome off removes `gray` from the dialog's values; a stored one read over the Red row
/// would keep the old mix, whatever the Red sliders say, on OK and on every later edit.
#[test]
fn a_channel_mixer_smart_filter_turned_off_monochrome_keeps_its_red_row() {
    let (app, id) = adjustment_filter("rgb", "image.adjustments.channelMixer", json!({"monochrome": true, "gray": [30, 30, 40, 0]}));
    let mut h = edit_first_filter(app, id);
    let ctx = h.ctx.clone();
    h.get_by_label("Monochrome").click();
    h.run_steps(3);
    let shown = fields(h.state());
    assert_eq!(shown.get("monochrome"), Some(&json!(false)));
    assert!(shown.get("gray").is_none(), "the editor removed the gray row: {shown:?}");
    set(h.state_mut(), &ctx, "red", json!([70.0, 30.0, 0.0, 0.0]));
    h.run_steps(2);
    confirm(h.state_mut());

    let sm = recorded(h.state(), id);
    assert_eq!(sm.smart_filters.len(), 1, "no filter was stacked");
    let adjustment = photocraft_engine::adjust_params::from_params("channelMixer", &sm.smart_filters[0].params, None, photocraft_doc::ColorMode::Rgb).unwrap();
    let photocraft_doc::Adjustment::ChannelMixer { matrix, monochrome, .. } = adjustment else { panic!("Channel Mixer params") };
    assert!(!monochrome);
    assert!(matrix[0].iter().zip([0.7, 0.3, 0.0, 0.0]).all(|(a, b)| (a - b).abs() < 1e-5), "the edited Red row renders: {:?}", matrix[0]);
}

/// #8047: the framework Channel Mixer editor has red, green and blue outputs only. A Channel Mixer
/// smart filter with ink outputs (`cyan`..`black` keys, accepted in any document mode) reopened in
/// an RGB document must not open it over RGB defaults, whose edits the engine would drop beside the
/// ink keys: nothing opens, the reason is shown, and the filter keeps its params.
#[test]
fn a_cmyk_channel_mixer_smart_filter_is_not_opened_in_the_rgb_editor() {
    let (app, id) = adjustment_filter("rgb", "image.adjustments.channelMixer", json!({"cyan": [80, 0, 0, 0, 0]}));
    let before = recorded(&app, id).smart_filters[0].params.clone();
    assert!(photocraft_engine::adjust_params::MIXER_INKS.iter().any(|k| before.get(*k).is_some()), "an ink-output filter: {before}");
    let h = edit_first_filter(app, id);
    assert!(h.state().adjust_open.is_none(), "no Channel Mixer editor opened");
    assert_eq!(h.state().ui.status, crate::adjust_editors::values::CMYK_MIXER_UNAVAILABLE, "the reason is shown");
    assert!(h.state().ui.status_error);
    assert_eq!(recorded(h.state(), id).smart_filters[0].params, before, "the filter is kept as it is");
}

/// In Lab, top-level `points` aliases Lightness and the editor writes both on an edit. A stored
/// one must not override the edit: the Lightness the editor sends is what the filter renders.
#[test]
fn a_lab_curves_smart_filter_keeps_a_lightness_edit() {
    let old = json!([[0, 0], [128, 64], [255, 255]]);
    let (app, id) = adjustment_filter("lab", "image.adjustments.curves", json!({"points": old, "lightness": old}));
    let mut h = edit_first_filter(app, id);
    // Add a point on the Lightness curve, the channel the dialog shows first.
    let graph = curve_graph(&h, "Lightness");
    click(&mut h, egui::pos2(graph.left() + graph.width() * 0.75, graph.top() + graph.height() * 0.1));
    let shown = fields(h.state());
    assert_eq!(shown["points"], shown["lightness"], "the alias follows the edit: {shown:?}");
    let edited = shown["lightness"].clone();
    assert_ne!(edited, old, "the click edited Lightness");
    confirm(h.state_mut());

    let sm = recorded(h.state(), id);
    assert_eq!(sm.smart_filters.len(), 1, "no filter was stacked");
    let read = |params: &serde_json::Value| photocraft_engine::adjust_params::from_params("curves", params, None, photocraft_doc::ColorMode::Lab).unwrap();
    let photocraft_doc::Adjustment::Curves { per_channel, .. } = read(&sm.smart_filters[0].params) else { panic!("Curves params") };
    let photocraft_doc::Adjustment::Curves { per_channel: wanted, .. } = read(&json!({"lightness": edited})) else { panic!("Curves params") };
    assert_eq!(per_channel[0], wanted[0], "the edited Lightness renders");
    assert_eq!(sm.smart_filters[0].params["points"], edited, "the stored alias is the edit, never the old curve");
}

/// Emptying a text field leaves no data in the Color Lookup dialog's result, which draws from the
/// command's schema. A stored `data` would be read over the `lut` chosen instead.
#[test]
fn a_color_lookup_smart_filter_with_its_data_cleared_uses_the_chosen_lut() {
    let mut cube = String::from("LUT_3D_SIZE 2\n");
    for b in 0..2 {
        for g in 0..2 {
            for r in 0..2 {
                cube.push_str(&format!("{} {} {}\n", 1 - r, 1 - g, 1 - b));
            }
        }
    }
    let (app, id) = adjustment_filter("rgb", "image.adjustments.colorLookup", json!({"data": cube, "fileName": "invert.cube"}));
    let mut h = edit_first_filter(app, id);
    let ctx = h.ctx.clone();
    assert_eq!(fields(h.state()).get("data"), Some(&json!(cube)), "opens on the recorded settings");
    set(h.state_mut(), &ctx, "data", json!(""));
    set(h.state_mut(), &ctx, "lut", json!("warm"));
    h.run_steps(2);
    assert!(fields(h.state()).get("data").is_none_or(|data| data == ""), "the dialog holds the emptied field as empty text");
    confirm(h.state_mut());

    let sm = recorded(h.state(), id);
    assert_eq!(sm.smart_filters.len(), 1, "no filter was stacked");
    let params = &sm.smart_filters[0].params;
    assert!(params.get("data").is_none(), "the removed data is not stored: {params}");
    assert_eq!(params.get("lut"), Some(&json!("warm")));
}
