//! #20023: English Layer > New > Layer from Background… underlines the B of "Background"; its neighbours keep their letters.

use craft::host::target::Os;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::PhotocraftApp;
use crate::shortcut_dispatch::tests::app_harness;

/// The access keys of the open Layer > New submenu, by visible label, for a new document with or without a Background.
fn new_submenu_keys(background: bool, labels: &[&str]) -> Result<Vec<Option<String>>, String> {
    let _english = crate::i18n::language_scope(crate::i18n::Lang::from_code("en").ok_or("English is a language")?);
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 64, "height": 48}))?;
    if !background {
        app.run("layer.new.layerFromBackground", json!({}))?;
    }
    craft::ui::testing::windows::set_os(app.ctx(), Os::Windows);
    let mut h = app_harness(app);
    h.get_by_role_and_label(egui::accesskit::Role::MenuItem, "Layer").click();
    h.run_steps(4);
    h.query_by_label("New").ok_or("Layer contains New")?.click();
    h.run_steps(4);
    labels
        .iter()
        .map(|label| {
            let item = h.query_by_label(label).ok_or_else(|| format!("{label} is in Layer > New"))?;
            Ok(item.accesskit_node().data().access_key().map(String::from))
        })
        .collect()
}

#[test]
fn layer_from_background_takes_b_and_its_neighbours_keep_theirs() -> Result<(), String> {
    let keys = new_submenu_keys(true, &["Layer from Background…", "Layer…", "Group…"])?;
    assert_eq!(keys[0].as_deref(), Some("B"), "the B of Background, not the F of from");
    assert_eq!(keys[1].as_deref(), Some("L"));
    assert_eq!(keys[2].as_deref(), Some("G"));
    Ok(())
}

#[test]
fn background_from_layer_keeps_b_in_the_same_slot() -> Result<(), String> {
    let keys = new_submenu_keys(false, &["Background from Layer", "Layer…", "Group…"])?;
    assert_eq!(keys[0].as_deref(), Some("B"));
    assert_eq!(keys[1].as_deref(), Some("L"));
    assert_eq!(keys[2].as_deref(), Some("G"));
    Ok(())
}
