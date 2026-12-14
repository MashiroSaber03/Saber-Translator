//! #14296: the Shape picker lists Define Custom Shape results at the top level, after the last group, and a library
//! group that only shares their old group's name keeps its folder.

use photocraft_doc::{Path, Subpath};
use photocraft_engine::presets::shapes::{CUSTOM_GROUP, ShapePreset};
use photocraft_engine::presets::{Group, PresetsExt};
use serde_json::json;

use super::shape_picker_data;

fn session() -> photocraft_engine::Session {
    let mut s = photocraft_engine::Session::new();
    s.execute("file.new", json!({"width": 200, "height": 160})).unwrap();
    let square = Path::new(vec![Subpath::polygon(&[(20.0, 20.0), (90.0, 20.0), (90.0, 70.0), (20.0, 70.0)])]);
    // A library imported from a file named like the defined shapes' old group.
    let imported = ShapePreset { name: "Imported".into(), path: square.clone(), id: None };
    s.presets_mut().shapes.push(Group::new(CUSTOM_GROUP, vec![imported]));
    s.edit("path", |doc, _| {
        doc.work_path = Some(square);
        Ok(())
    })
    .unwrap();
    s.execute("edit.defineCustomShape", json!({"name": "Defined"})).unwrap();
    s
}

#[test]
fn a_library_group_named_like_the_defined_shapes_keeps_its_folder() {
    let (groups, top) = shape_picker_data(&session());
    let library = groups.iter().find(|(name, _)| name == CUSTOM_GROUP).expect("the imported group is listed");
    assert_eq!(library.1.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(), ["Imported"], "its own shapes only");
    assert_eq!(top.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(), ["Defined"], "the defined shape alone at the top level");
}
