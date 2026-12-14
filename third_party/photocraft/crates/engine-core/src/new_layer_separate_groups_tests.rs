use super::*;

#[test]
fn new_layer_uses_the_top_selected_child_across_two_groups() {
    let a1 = pixels("A1");
    let a2 = pixels("A2");
    let b1 = pixels("B1");
    let n1 = pixels("N1");
    let n2 = pixels("N2");
    let b2 = pixels("B2");
    let (a1_id, a2_id, b1_id, n1_id, n2_id, b2_id) = (a1.id, a2.id, b1.id, n1.id, n2.id, b2.id);
    let nested = group("GN", vec![n1, n2], true);
    let lower = group("GB", vec![b1, nested, b2], true);
    let upper = group("GA", vec![a1, a2], true);
    let mut background = pixels("Background");
    background.locks.transparency = true;
    background.locks.position = true;
    let background_id = background.id;
    let mut s = setup(vec![background, lower, upper]);

    for (picked, path, clipped) in [
        ([a1_id, b1_id], &[2, 1][..], true),
        ([b1_id, a1_id], &[2, 1][..], false),
        ([a2_id, b2_id], &[2, 2][..], false),
        ([a2_id, n1_id], &[2, 2][..], true),
        ([a1_id, n1_id], &[2, 1][..], false),
        ([b2_id, n1_id], &[1, 3][..], false),
        ([n2_id, b1_id], &[1, 1, 2][..], false),
    ] {
        select(&mut s, &picked);
        let before = s.active().unwrap().selection().to_vec();
        let added = create(&mut s, json!({"clipToPrevious": clipped}), path);
        let doc = &s.active().unwrap().doc;
        assert_eq!(doc.layer(added).unwrap().clipped, clipped);
        if clipped {
            let (slot, parent_path) = path.split_last().unwrap();
            let mut base_path = parent_path.to_vec();
            base_path.push(slot - 1);
            let expected_base = if picked[0] == a2_id { a2_id } else { a1_id };
            assert_eq!(doc.path_of(expected_base).as_deref(), Some(base_path.as_slice()));
        }
        assert!(s.undo());
        assert_eq!(s.active().unwrap().selection(), before.as_slice());
        assert_eq!(s.active().unwrap().active_layer, picked.last().copied());
    }
    select(&mut s, &[background_id, a1_id, b1_id]);
    create(&mut s, json!({}), &[2, 1]);
}

#[test]
fn new_layer_keeps_the_active_child_when_three_ordinary_groups_are_selected() {
    let a = pixels("A");
    let b = pixels("B");
    let c = pixels("C");
    let ids = [c.id, b.id, a.id];
    let mut s = setup(vec![group("GA", vec![a], true), group("GB", vec![b], true), group("GC", vec![c], true)]);
    select(&mut s, &ids);
    create(&mut s, json!({}), &[0, 1]);
}

#[test]
fn new_layer_keeps_the_active_child_for_groups_inside_an_artboard() {
    let a = pixels("A");
    let b = pixels("B");
    let ids = [b.id, a.id];
    let mut s = setup(vec![board("Artboard", vec![group("GA", vec![a], true), group("GB", vec![b], true)], 0)]);
    select(&mut s, &ids);
    create(&mut s, json!({}), &[0, 0, 1]);
}
