use crate::PhotocraftApp;
use craft::menu::{Node, from_items};

#[test]
fn type_submenus_keep_their_reference_groups() {
    let app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    let bar = from_items(&["Type"], &crate::menus::menu_rows(&app));
    let entries: Vec<_> = bar.menus[0]
        .children
        .iter()
        .map(|node| match node {
            Node::Separator => "---",
            Node::Submenu { label, .. } | Node::Heading(label) => label.as_str(),
            Node::Item(row) => row.command.id.as_str(),
            _ => "<unknown menu node>",
        })
        .collect();
    assert!(entries.windows(6).any(|rows| rows == ["---", "Anti-Alias", "---", "Orientation", "OpenType", "---"]), "{entries:?}");
    assert!(entries.windows(6).any(|rows| rows == ["---", "Font Preview Size", "---", "Language Options", "---", "type.updateAllTextLayers"]), "{entries:?}");
    let warp = entries.iter().position(|entry| *entry == "type.warpText").unwrap();
    let preview = entries.iter().position(|entry| *entry == "Font Preview Size").unwrap();
    assert!(warp < preview, "{entries:?}");
}
