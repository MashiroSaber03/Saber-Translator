use craft::ui::patterns::form_dialogs::HostedParamDialog;
use egui::accesskit::{Role, Toggled};
use egui::{Event, Modifiers, PointerButton, Pos2, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_doc::text::{AntiAlias, Orientation, TextShape};
use photocraft_doc::{LayerContent, TextLayer};
use serde_json::json;

use crate::PhotocraftApp;
use crate::layers_panel_nodes::{click, layer_id, name_point};

type AppHarness = Harness<'static, Box<PhotocraftApp>>;

const TARGET: &str = "Type target";
const OTHER: &str = "Other type";
const PIXEL: &str = "Pixel layer";

const ORIENTATION: &str = "Text Orientation";
const ANTI_ALIASING: &str = "Text Anti-aliasing";
const POINT: &str = "Convert to Point Text";
const PARAGRAPH: &str = "Convert to Paragraph Text";
const WARP: &str = "Warp Text…";

fn harness() -> AppHarness {
    let mut session = photocraft_engine::Session::new();
    session.execute("file.new", json!({"width": 140, "height": 100})).unwrap();
    session.execute("layer.new.layer", json!({"name": PIXEL})).unwrap();
    session.execute("type.create", json!({"name": TARGET, "text": "First", "x": 10, "y": 20, "orientation": "vertical"})).unwrap();
    session.execute("type.antiAlias.crisp", json!({})).unwrap();
    session.execute("type.warpText", json!({"style": "flag", "bend": 15})).unwrap();
    session.execute("type.create", json!({"name": OTHER, "text": "Second", "x": 70, "y": 20})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1440.0, 1200.0)).with_max_steps(64).build_eframe(move |cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        PhotocraftApp::with_context(cc.egui_ctx.clone(), session, crate::Services::default())
    });
    h.run_steps(8);
    h
}

fn text<'a>(h: &'a AppHarness, name: &str) -> &'a TextLayer {
    let app = h.state();
    let layer = app.session.active().unwrap().doc.layer(layer_id(app, name)).unwrap();
    let LayerContent::Text(text) = &layer.content else { panic!("{name} is a type layer") };
    text
}

fn open_row_menu(h: &mut AppHarness, name: &str) {
    let at = name_point(h, name);
    h.event(Event::PointerMoved(at));
    h.step();
    for pressed in [true, false] {
        h.event(Event::PointerButton { pos: at, button: PointerButton::Secondary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(4);
}

fn is_menu_item(role: Role) -> bool {
    matches!(role, Role::MenuItem | Role::MenuItemCheckBox)
}

fn menu_point(h: &AppHarness, label: &str) -> Pos2 {
    let entry = h.query_all_by_label(label).find(|node| is_menu_item(node.accesskit_node().role())).unwrap_or_else(|| panic!("no menu item named {label:?}"));
    assert!(!entry.accesskit_node().is_disabled(), "{label} is enabled");
    entry.rect().center()
}

fn pick(h: &mut AppHarness, label: &str) {
    let at = menu_point(h, label);
    click(h, at, Modifiers::NONE);
}

fn assert_checked(h: &AppHarness, label: &str) {
    let item = h.get_by_role_and_label(Role::MenuItemCheckBox, label);
    assert_eq!(item.accesskit_node().toggled(), Some(Toggled::True), "{label} is the checked choice");
}

fn assert_absent(h: &AppHarness, label: &str) {
    // Properties also has a quick-action button for the active type layer's conversion.
    assert!(!h.query_all_by_label(label).any(|node| is_menu_item(node.accesskit_node().role())), "{label} is absent from the row menu");
}

#[test]
fn text_formatting_submenus_show_and_apply_the_clicked_layers_own_settings() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut h = harness();
    let pixel = layer_id(h.state(), PIXEL);
    h.state_mut().run("layer.select", json!({"layer": pixel.0, "mode": "replace"})).unwrap();
    h.run_steps(4);
    assert_eq!(h.state().session.active().unwrap().active_layer, Some(pixel));
    let other_antialiasing = text(&h, OTHER).antialias;

    open_row_menu(&mut h, TARGET);
    pick(&mut h, ORIENTATION);
    assert_checked(&h, "Vertical");
    pick(&mut h, "Horizontal");
    assert_eq!(text(&h, TARGET).orientation, Orientation::Horizontal);

    open_row_menu(&mut h, TARGET);
    pick(&mut h, ANTI_ALIASING);
    assert_checked(&h, "Crisp");
    for mode in ["None", "Sharp", "Crisp", "Strong", "Smooth", "Windows LCD", "Windows"] {
        menu_point(&h, mode);
    }
    pick(&mut h, "Sharp");
    assert_eq!(text(&h, TARGET).antialias, AntiAlias::Sharp);
    assert_eq!(text(&h, OTHER).antialias, other_antialiasing);

    open_row_menu(&mut h, PIXEL);
    h.get_by_label("Rename Layer…");
    for item in [ORIENTATION, ANTI_ALIASING, POINT, PARAGRAPH, WARP] {
        assert_absent(&h, item);
    }
}

#[test]
fn text_conversion_label_follows_the_shape_and_warp_opens_for_the_clicked_row() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut h = harness();
    open_row_menu(&mut h, TARGET);
    let order = ["Create Clipping Mask", ORIENTATION, ANTI_ALIASING, PARAGRAPH, WARP, "Create Work Path"];
    for pair in order.windows(2) {
        assert!(menu_point(&h, pair[0]).y < menu_point(&h, pair[1]).y, "{} is above {}", pair[0], pair[1]);
    }
    assert_absent(&h, POINT);
    pick(&mut h, PARAGRAPH);
    assert!(matches!(text(&h, TARGET).shape, TextShape::Box { .. }));
    assert!(matches!(text(&h, OTHER).shape, TextShape::Point));

    open_row_menu(&mut h, TARGET);
    assert_absent(&h, PARAGRAPH);
    pick(&mut h, POINT);
    assert!(matches!(text(&h, TARGET).shape, TextShape::Point));

    let other = layer_id(h.state(), OTHER);
    h.state_mut().run("layer.select", json!({"layer": other.0, "mode": "replace"})).unwrap();
    h.run_steps(4);
    open_row_menu(&mut h, TARGET);
    pick(&mut h, WARP);
    let dialog = h.state().framework.dialogs.get::<HostedParamDialog>().expect("the row opens the Warp Text dialog");
    assert_eq!(dialog.fields().text("style"), Some("flag"), "the dialog reads the clicked layer's stored warp");
}

#[test]
fn right_click_on_selected_type_keeps_the_mixed_selection_on_the_generic_menu() {
    let _language = crate::i18n::language_scope(crate::i18n::Lang::EN);
    let mut h = harness();
    let target = layer_id(h.state(), TARGET);
    let pixel = layer_id(h.state(), PIXEL);
    h.state_mut().run("layer.select", json!({"layers": [pixel.0, target.0]})).unwrap();
    h.run_steps(4);
    open_row_menu(&mut h, TARGET);
    assert_eq!(h.state().session.active().unwrap().selected_layers().len(), 2);
    h.get_by_label("Duplicate Layers…");
    for item in [ORIENTATION, ANTI_ALIASING, POINT, PARAGRAPH, WARP] {
        assert_absent(&h, item);
    }
}
