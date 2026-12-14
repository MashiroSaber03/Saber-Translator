//! #17323: Convert to Frame opens with the layer's name and current bounds.

use craft::ui::dialog::DialogId;
use egui::accesskit::Role;
use egui::{Key, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use photocraft_doc::LayerId;
use serde_json::json;

use crate::PhotocraftApp;
use crate::new_layer_ui::testing::{fields, set, top};

const COMMAND: &str = "layer.frame.convert";
type H = Harness<'static, Box<PhotocraftApp>>;

fn dialog(text: bool) -> (H, DialogId, LayerId) {
    let mut h = Harness::builder().with_size(vec2(1400.0, 900.0)).with_max_steps(64).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), crate::Services::default());
        app.background_jobs = false;
        app.run("file.new", json!({"width": 600, "height": 400})).unwrap();
        if text {
            app.run("type.create", json!({"x": 100, "y": 100, "text": "Text", "size": 28})).unwrap();
            app.run("layer.setProps", json!({"name": "Text"})).unwrap();
        } else {
            app.run("shape.create", json!({"kind": "rect", "rect": [200, 60, 80, 60], "fill": "#e07020"})).unwrap();
            app.run("layer.setProps", json!({"name": "Rect"})).unwrap();
        }
        app
    });
    h.run_steps(3);
    let layer = h.state().session.active().unwrap().active_layer.unwrap();
    let ctx = h.ctx.clone();
    let reply = crate::menus::invoke(h.state_mut(), &ctx, COMMAND, json!({})).expect("the dialog opens without an unknown __preview field");
    let id = top(h.state());
    assert_eq!(reply["dialog"], id.value().to_string());
    h.run_steps(4);
    (h, id, layer)
}

fn frame(app: &PhotocraftApp, id: LayerId) -> &photocraft_doc::Layer {
    app.session.active().unwrap().doc.layer(id).unwrap()
}

fn history(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

#[test]
fn rect_dialog_opens_with_its_name_size_and_plain_fields() {
    let (h, id, _) = dialog(false);
    let frame_dialog = h.get_by_role_and_label(Role::Dialog, "Add Frame to Layer");
    assert_eq!(fields(h.state(), id).text("name"), Some("Rect"));
    assert_eq!(fields(h.state(), id).number("width"), Some(80.0));
    assert_eq!(fields(h.state(), id).number("height"), Some(60.0));
    frame_dialog.get_by_role_and_label(Role::SpinButton, "Width");
    frame_dialog.get_by_role_and_label(Role::SpinButton, "Height");
    assert!(frame_dialog.query_all_by_role(Role::Slider).next().is_none());
    assert!(frame_dialog.query_by_label("Preview").is_none());
    assert!(fields(h.state(), id).get("__preview").is_none());
}

#[test]
fn text_dialog_uses_the_existing_transform_bounds() {
    let (h, id, layer) = dialog(true);
    let st = h.state().session.active().unwrap();
    let bounds = photocraft_engine::transform_cmds::transform_frame(&st.doc, st.doc.layer(layer).unwrap());
    assert_eq!(fields(h.state(), id).text("name"), Some("Text"));
    assert_eq!(fields(h.state(), id).number("width"), Some(f64::from(bounds.width().max(1))));
    assert_eq!(fields(h.state(), id).number("height"), Some(f64::from(bounds.height().max(1))));
}

#[test]
fn empty_name_ok_uses_the_layer_name_and_one_undo_step() {
    for text in [false, true] {
        let (mut h, id, layer) = dialog(text);
        set(h.state_mut(), id, "name", json!("")).unwrap();
        let before = history(h.state());
        h.get_by_role_and_label(Role::Button, "OK").click();
        h.run_steps(4);
        assert!(h.state().framework.dialogs.is_empty());
        assert!(frame(h.state(), layer).frame.is_some());
        assert_eq!(frame(h.state(), layer).name, if text { "Text" } else { "Rect" });
        assert_eq!(history(h.state()), before + 1);
        h.state_mut().session.undo();
        assert!(frame(h.state(), layer).frame.is_none());
    }
}

#[test]
fn enter_from_name_accepts_the_name_and_requested_size() {
    let (mut h, id, layer) = dialog(false);
    set(h.state_mut(), id, "name", json!("Hero")).unwrap();
    set(h.state_mut(), id, "width", json!(160)).unwrap();
    set(h.state_mut(), id, "height", json!(100)).unwrap();
    h.run_steps(2);
    h.get_by_role_and_label(Role::TextInput, "Name").click();
    h.key_press(Key::Enter);
    h.run_steps(4);
    assert!(h.state().framework.dialogs.is_empty());
    let layer = frame(h.state(), layer);
    assert_eq!(layer.name, "Hero");
    assert_eq!(layer.frame.as_ref().unwrap().transform.m, [160.0, 0.0, 0.0, 100.0, 160.0, 40.0]);
}

#[test]
fn escape_and_cancel_leave_the_layer_and_history_unchanged() {
    for escape in [false, true] {
        let (mut h, id, layer) = dialog(false);
        let before = history(h.state());
        set(h.state_mut(), id, "name", json!("Discarded")).unwrap();
        h.run_steps(2);
        if escape {
            h.get_by_role_and_label(Role::TextInput, "Name").click();
            h.key_press(Key::Escape);
        } else {
            h.get_by_role_and_label(Role::Button, "Cancel").click();
        }
        h.run_steps(4);
        assert!(h.state().framework.dialogs.is_empty());
        assert_eq!(frame(h.state(), layer).name, "Rect");
        assert!(frame(h.state(), layer).frame.is_none());
        assert_eq!(history(h.state()), before);
    }
}

#[test]
fn the_blank_name_fallback_is_scoped_to_convert_to_frame() {
    let values = craft::ui::patterns::form_dialogs::DialogFields::from_pairs([("name", "")]);
    let converted = crate::filter_dialog::command_params(COMMAND, &values);
    assert!(converted.get("name").is_none());
    let new_frame = crate::filter_dialog::command_params("layer.new.frame", &values);
    assert_eq!(new_frame["name"], "");
}

#[test]
fn frame_from_layers_menu_and_named_row_requests_open_before_a_single_confirmed_edit() {
    use craft::window::policy::{CaptionFamily, Captions, Decision, Desktop, DesktopKind, Frame};

    const FROM_LAYERS: &str = "layer.new.frameFromLayers";
    let ctx = egui::Context::default();
    let chrome = Frame::Integrated(Captions { family: CaptionFamily::Windows, layout: craft::window::Layout::default() });
    let desktop = Desktop { kind: DesktopKind::Other, ssd: None, gtk_theme: None, icon_theme: None };
    PhotocraftApp::setup_window(&ctx, Default::default(), Decision { frame: chrome, overridden: None, desktop }, None);
    let mut app = PhotocraftApp::with_context(ctx, photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width":600,"height":400})).unwrap();
    app.run("shape.create", json!({"kind":"rect","rect":[200,60,80,60],"fill":"#e07020"})).unwrap();
    app.run("layer.setProps", json!({"name":"Rect"})).unwrap();
    // Single shape layers take Convert to Frame; this menu exercise needs eligible pixel layers.
    app.run("layer.rasterize.shape", json!({})).unwrap();
    app.run("shape.create", json!({"kind":"rect","rect":[300,200,120,60],"fill":"#2040e0"})).unwrap();
    app.run("layer.rasterize.shape", json!({})).unwrap();
    let selected = app.session.active().unwrap().active_layer.unwrap();
    let before = history(&app);
    let menu_label = crate::menus::menu_rows(&app).into_iter().find(|row| row.command.id == FROM_LAYERS).unwrap().label;
    let mut h = crate::shortcut_dispatch::tests::app_harness(app);

    h.get_by_role_and_label(Role::MenuItem, "Layer").click();
    h.run_steps(4);
    h.get_by_role_and_label(Role::MenuItem, "New").click();
    h.run_steps(4);
    h.get_by_role_and_label(Role::MenuItem, &menu_label).click();
    h.run_steps(4);
    let id = top(h.state());
    assert_eq!(fields(h.state(), id).text("name"), Some("Frame 1"));
    assert_eq!(fields(h.state(), id).number("width"), Some(120.0));
    assert_eq!(fields(h.state(), id).number("height"), Some(60.0));
    assert_eq!(history(h.state()), before);
    h.get_by_role_and_label(Role::Button, "Cancel").click();
    h.run_steps(4);
    assert_eq!(h.state().session.active().unwrap().selected_layers(), &[selected]);
    assert_eq!(history(h.state()), before);

    for apply in [false, true] {
        let ctx = h.ctx.clone();
        // The actual row dispatcher also receives explicit named-layer requests. They must
        // open the dialog even while a different layer is selected, without selecting it first.
        crate::panels::layers_events::run_actions(h.state_mut(), &ctx, vec![(FROM_LAYERS.into(), json!({"layer":{"name":"Rect"}}))]);
        h.run_steps(4);
        let id = top(h.state());
        assert_eq!(fields(h.state(), id).text("name"), Some("Frame 1"));
        assert_eq!(fields(h.state(), id).number("width"), Some(80.0));
        assert_eq!(fields(h.state(), id).number("height"), Some(60.0));
        let dialog = h.get_by_role_and_label(Role::Dialog, "Add Frame to Layer");
        dialog.get_by_role_and_label(Role::SpinButton, "Width");
        dialog.get_by_role_and_label(Role::SpinButton, "Height");
        assert!(dialog.query_all_by_role(Role::Slider).next().is_none());
        assert!(dialog.query_by_label("Preview").is_none());
        assert_eq!(h.state().session.active().unwrap().selected_layers(), &[selected]);
        assert_eq!(history(h.state()), before);
        if !apply {
            h.get_by_role_and_label(Role::TextInput, "Name").click();
            h.key_press(Key::Escape);
            h.run_steps(4);
            assert!(h.state().framework.dialogs.is_empty());
            assert_eq!(h.state().session.active().unwrap().selected_layers(), &[selected]);
            assert_eq!(history(h.state()), before);
            continue;
        }
        set(h.state_mut(), id, "name", json!("Hero")).unwrap();
        set(h.state_mut(), id, "width", json!(160)).unwrap();
        set(h.state_mut(), id, "height", json!(40)).unwrap();
        h.get_by_role_and_label(Role::Button, "OK").click();
        h.run_steps(4);
        assert!(h.state().framework.dialogs.is_empty());
        let st = h.state().session.active().unwrap();
        let frame = st.doc.layer(st.active_layer.unwrap()).unwrap();
        assert_eq!(frame.name, "Hero");
        assert_eq!(frame.frame.as_ref().unwrap().transform.m, [160.0, 0.0, 0.0, 40.0, 160.0, 70.0]);
        assert_eq!(frame.children().unwrap().first().unwrap().name, "Rect");
        assert!(st.doc.layer(selected).is_some(), "the other selected layer was not framed");
        assert_eq!(history(h.state()), before + 1);
    }
}

#[test]
fn frame_dialog_refuses_another_document_and_accepts_the_original_again() {
    for command in [COMMAND, "layer.new.frameFromLayers"] {
        for pointer in [false, true] {
            let (mut h, mut id, layer) = dialog(false);
            if command != COMMAND {
                let ctx = h.ctx.clone();
                crate::dialogs::cancel(h.state_mut(), &ctx, id).unwrap();
                h.state_mut().run("layer.rasterize.shape", json!({})).unwrap();
                crate::menus::invoke(h.state_mut(), &ctx, command, json!({})).unwrap();
                h.run_steps(3);
                id = top(h.state());
            }
            let opening = h.state().session.active().unwrap().doc.id;
            let before = history(h.state());
            h.state_mut().run("file.new", json!({"width":20,"height":20,"name":"Other"})).unwrap();
            let other_before = history(h.state());
            if pointer {
                h.get_by_role_and_label(Role::Button, "OK").click();
                h.run_steps(4);
            } else {
                let ctx = h.ctx.clone();
                assert!(crate::dialogs::confirm(h.state_mut(), &ctx, id).is_err());
            }
            assert!(!h.state().framework.dialogs.is_empty());
            assert_eq!(history(h.state()), other_before, "the other document is untouched");
            assert!(h.state().session.active().unwrap().doc.walk().iter().all(|(_, _, layer)| layer.frame.is_none()));
            h.state_mut().session.set_active(0);
            assert_eq!(h.state().session.active().unwrap().doc.id, opening);
            assert_eq!(history(h.state()), before, "the opening document is untouched on refusal");
            assert!(frame(h.state(), layer).frame.is_none());
            let ctx = h.ctx.clone();
            crate::dialogs::confirm(h.state_mut(), &ctx, id).unwrap();
            h.run_steps(4);
            assert!(h.state().framework.dialogs.is_empty());
            assert_eq!(history(h.state()), before + 1, "returning to the original document can still confirm once");
        }
    }
}
