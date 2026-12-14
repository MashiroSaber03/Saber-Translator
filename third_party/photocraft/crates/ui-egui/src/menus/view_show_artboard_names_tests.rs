use craft::menu::ItemKind;
use egui::accesskit::Role;
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use photocraft_engine::Session;
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::control::{ControlRequest, Reply};
use crate::menus::{invoke, menu_rows, row};

const NAMES: &str = "view.show.artboardNames";
const EXTRAS: &str = "view.extras";
const ALL: &str = "view.show.all";
const BOARD: &str = "Cover board";

fn assert_menu_state(app: &PhotocraftApp, enabled: bool, checked: bool) {
    let rows = menu_rows(app);
    let item = row(&rows, NAMES).expect("View › Show has an Artboard Names item");
    assert_eq!(item.enabled, enabled);
    assert_eq!(item.kind, ItemKind::Check(checked));
}

#[test]
fn artboard_names_retains_its_check_when_the_last_document_closes() {
    let mut app = PhotocraftApp::new(Session::new(), Default::default());
    let ctx = app.ctx().clone();
    let order: Vec<_> = menu_rows(&app).into_iter().filter(|item| item.path == ["View", "Show"]).map(|item| item.command.id).collect();
    assert!(order.windows(3).any(|items| items == ["view.show.artboardGuides", NAMES, "view.show.count"]));
    assert_menu_state(&app, false, true);
    assert!(invoke(&mut app, &ctx, NAMES, json!({})).is_err());

    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    assert_menu_state(&app, false, true);
    assert!(app.session.execute(NAMES, json!({"on": false})).is_err());
    app.run("file.close", json!({"save": "discard"})).unwrap();

    app.run("file.new", json!({"width": 400, "height": 300, "artboard": true})).unwrap();
    assert_menu_state(&app, true, true);
    let doc = app.session.active().unwrap();
    assert!(!doc.is_dirty());
    let history = doc.history.generation();
    assert_eq!(invoke(&mut app, &ctx, NAMES, json!({})).unwrap(), json!(false));
    assert_menu_state(&app, true, false);
    let doc = app.session.active().unwrap();
    assert!(!doc.is_dirty());
    assert_eq!(doc.history.generation(), history);

    app.run("file.close", json!({})).unwrap();
    assert!(app.session.documents().is_empty());
    assert_menu_state(&app, false, false);
    app.run("file.new", json!({"width": 400, "height": 300, "artboard": true})).unwrap();
    assert_menu_state(&app, true, false);
    app.run("file.close", json!({})).unwrap();
    assert_eq!(invoke(&mut app, &ctx, ALL, json!({})).unwrap(), json!(true));
    assert_menu_state(&app, false, true);
    app.run("file.new", json!({"width": 400, "height": 300, "artboard": true})).unwrap();
    assert_menu_state(&app, true, true);
}

#[test]
fn artboard_names_automation_and_extras_redraw_only_the_canvas_labels() {
    let mut app = PhotocraftApp::new(Session::new(), Default::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    app.run("layer.new.artboard", json!({"rect": [40, 50, 230, 180], "name": BOARD})).unwrap();
    crate::tool_memory::select(&mut app, crate::state::Tool::Artboard);
    app.sync_views();

    let ctx = app.ctx().clone();
    let mut h = Harness::builder().with_size(vec2(1000.0, 700.0)).with_context(ctx.clone()).build_ui_state(
        |ui, app: &mut Box<PhotocraftApp>| {
            if ui.ctx().fonts(|fonts| fonts.families().contains(&egui::FontFamily::Name("medium".into()))) {
                egui::CentralPanel::default().show(ui, |ui| crate::canvas::testing::document_area(app, ui));
            }
        },
        app,
    );
    PhotocraftApp::setup_context(&ctx, crate::theme::AppTheme::default());
    h.run_steps(4);

    let name_drawn = |h: &Harness<'_, Box<PhotocraftApp>>| crate::paint_test_support::drawn_text(h).iter().any(|text| text == BOARD);
    let name_accessible = |h: &Harness<'_, Box<PhotocraftApp>>| h.query_by_role_and_label(Role::Button, BOARD).is_some();
    let add_right_rect = |h: &Harness<'_, Box<PhotocraftApp>>| h.get_by_role_and_label(Role::Button, "Add right").rect();
    assert!(name_drawn(&h) && name_accessible(&h), "the artboard name shows by default");
    let add = add_right_rect(&h);
    let idx = h.state().session.active_index().unwrap();
    let visible = crate::canvas::artboard_ui::pages(h.state(), idx);

    let set_names = |app: &mut PhotocraftApp, on: bool| {
        let (req, _response) = ControlRequest::new("engine.execute", json!({"command": NAMES, "params": {"on": on}}));
        let Reply::Done(result) = crate::control::handle(app, &ctx, &req) else { panic!("expected an immediate result") };
        assert_eq!(result["ok"], true, "{result}");
        assert_eq!(result["result"], Value::Bool(on));
    };
    set_names(h.state_mut(), false);
    h.run_steps(3);
    assert!(!name_drawn(&h) && !name_accessible(&h), "hiding a name invalidates the canvas without a document edit");
    let hidden = crate::canvas::artboard_ui::pages(h.state(), idx);
    assert_eq!(hidden.len(), visible.len());
    for (hidden, visible) in hidden.iter().zip(visible.iter()) {
        let mut visible = visible.clone();
        visible.name = None;
        assert_eq!(hidden, &visible, "the frame, border and fill are retained");
    }
    assert_eq!(add_right_rect(&h), add, "the add-artboard button stays");

    invoke(h.state_mut(), &ctx, EXTRAS, json!({"on": false})).unwrap();
    invoke(h.state_mut(), &ctx, EXTRAS, json!({"on": true})).unwrap();
    h.run_steps(3);
    assert!(!name_drawn(&h), "restoring Extras does not override the unchecked flag");

    invoke(h.state_mut(), &ctx, EXTRAS, json!({"on": false})).unwrap();
    set_names(h.state_mut(), true);
    h.run_steps(3);
    assert!(name_drawn(&h), "showing this overlay turns Extras on like other View › Show commands");
    invoke(h.state_mut(), &ctx, EXTRAS, json!({"on": false})).unwrap();
    h.run_steps(3);
    assert!(!name_drawn(&h) && !name_accessible(&h), "Extras hides the name without unchecking it");
    assert_menu_state(h.state(), true, true);
    assert_eq!(add_right_rect(&h), add);
    invoke(h.state_mut(), &ctx, EXTRAS, json!({"on": true})).unwrap();
    h.run_steps(3);
    assert!(name_drawn(&h) && name_accessible(&h), "restoring Extras brings the checked overlay back");
}
