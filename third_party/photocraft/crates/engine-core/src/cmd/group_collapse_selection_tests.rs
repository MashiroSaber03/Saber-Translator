use super::*;
use photocraft_doc::PixelFormat;

fn pixels(name: &str) -> Layer {
    Layer::raster(name, PixelFormat::RGBA8)
}

fn session(layers: Vec<Layer>) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 32, "height": 32})).unwrap();
    s.edit("Fixture layers", |doc, active| {
        *active = layers.last().map(|layer| layer.id);
        doc.layers = layers.into();
        Ok(())
    })
    .unwrap();
    s
}

fn select(s: &mut Session, ids: &[LayerId]) {
    s.execute("layer.select", json!({"layers": ids.iter().map(|id| id.0).collect::<Vec<_>>()})).unwrap();
    assert_eq!(s.active().unwrap().active_layer, ids.last().copied());
}

fn selected(s: &Session) -> &[LayerId] {
    s.active().unwrap().selected_layers()
}

#[test]
fn collapse_promotes_hidden_members_and_undo_of_new_layer_restores_the_visible_selection() {
    for nested in [false, true] {
        let child = pixels("Child");
        let child_id = child.id;
        let branch = Layer::group("To collapse", vec![child, pixels("Another child")]);
        let group_id = branch.id;
        let outside = pixels("Outside");
        let outside_id = outside.id;
        let layers = if nested { vec![Layer::group("Outer", vec![outside, branch, pixels("Top")])] } else { vec![outside, branch, pixels("Top")] };
        let mut s = session(layers);
        select(&mut s, &[outside_id, child_id]);
        let history = s.active().unwrap().history.past_len();

        s.execute(ID, json!({"layer": group_id.0, "expanded": false})).unwrap();
        assert_eq!(selected(&s), &[outside_id, group_id]);
        assert_eq!(s.active().unwrap().active_layer, Some(group_id));
        assert_eq!(s.active().unwrap().history.past_len(), history);

        let added = LayerId(s.execute("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap());
        let expected_path = if nested { &[0, 2][..] } else { &[2][..] };
        assert_eq!(s.active().unwrap().doc.path_of(added).as_deref(), Some(expected_path));
        assert_eq!(s.active().unwrap().history.past_len(), history + 1);
        assert_eq!(s.active().unwrap().history.undo_label(), Some("New Layer"));
        assert!(s.undo());
        assert_eq!(selected(&s), &[outside_id, group_id]);
        assert_eq!(s.active().unwrap().active_layer, Some(group_id));

        s.execute(ID, json!({"layer": group_id.0, "expanded": true})).unwrap();
        assert_eq!(selected(&s), &[outside_id, group_id]);
    }
}

#[test]
fn collapse_retains_an_active_layer_outside_the_group() {
    let child = pixels("Child");
    let outside = pixels("Outside");
    let (child_id, outside_id) = (child.id, outside.id);
    let branch = Layer::group("To collapse", vec![child]);
    let group_id = branch.id;
    let mut s = session(vec![branch, outside]);

    select(&mut s, &[child_id, outside_id]);
    s.execute(ID, json!({"layer": group_id.0, "expanded": false})).unwrap();
    assert_eq!(selected(&s), &[group_id, outside_id]);
    assert_eq!(s.active().unwrap().active_layer, Some(outside_id));
}

#[test]
fn collapse_leaves_outside_only_and_child_only_selections_and_collapse_all_unchanged() {
    let child = pixels("Child");
    let outside = pixels("Outside");
    let (child_id, outside_id) = (child.id, outside.id);
    let branch = Layer::group("To collapse", vec![child]);
    let group_id = branch.id;
    let mut s = session(vec![branch, outside]);

    for id in [outside_id, child_id] {
        select(&mut s, &[id]);
        s.execute(ID, json!({"layer": group_id.0, "expanded": false})).unwrap();
        assert_eq!(selected(&s), &[id]);
        s.execute(ID, json!({"layer": group_id.0, "expanded": true})).unwrap();
    }

    select(&mut s, &[outside_id, child_id]);
    s.execute(ID, json!({"all": true, "expanded": false})).unwrap();
    assert_eq!(selected(&s), &[child_id, outside_id]);
    assert_eq!(s.active().unwrap().history.undo_label(), Some("Collapse All Groups"));
}
