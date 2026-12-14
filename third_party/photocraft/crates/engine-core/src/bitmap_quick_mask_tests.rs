use serde_json::json;

const QUICK_MASK: &str = "select.editInQuickMaskMode";

#[test]
fn entering_quick_mask_in_bitmap_reports_no_channels_and_leaves_the_document_alone() {
    let mut session = crate::session();
    session.execute("file.new", json!({"width": 16, "height": 16, "mode": "bitmap", "depth": 1})).unwrap();
    let before = session.execute("channel.list", json!({})).unwrap();
    let steps = session.active().unwrap().history.past_len();

    assert!(session.is_enabled(QUICK_MASK), "the menu and shortcut can show the refusal");
    for params in [json!({"on": true}), json!({})] {
        let result = session.execute(QUICK_MASK, params);
        assert_eq!(result.unwrap_err().to_string(), "Could not complete the command because there are no channels available.");
    }
    assert_eq!(session.execute(QUICK_MASK, json!({"on": false})).unwrap(), json!({"quickMask": false}));
    assert_eq!(session.execute("channel.list", json!({})).unwrap(), before);
    assert_eq!(session.active().unwrap().history.past_len(), steps);
}

#[test]
fn a_refused_bitmap_quick_mask_leaves_a_floating_selection_in_place() {
    let mut session = crate::session();
    session.execute("file.new", json!({"width": 16, "height": 16, "mode": "bitmap", "depth": 1})).unwrap();
    session.execute("select.rect", json!({"x": 2, "y": 2, "width": 4, "height": 4})).unwrap();
    session.execute("select.float", json!({"dx": 2})).unwrap();
    let steps = session.active().unwrap().history.past_len();

    assert!(session.execute(QUICK_MASK, json!({})).is_err());

    let active = session.active().unwrap();
    assert!(crate::float_cmds::floating(active).is_some());
    assert!(active.doc.quick_mask.is_none());
    assert_eq!(active.history.past_len(), steps);
}

#[test]
fn quick_mask_still_opens_and_closes_in_other_modes() {
    for mode in ["rgb", "grayscale", "cmyk", "lab"] {
        let mut session = crate::session();
        session.execute("file.new", json!({"width": 16, "height": 16, "mode": mode})).unwrap();
        assert_eq!(session.execute(QUICK_MASK, json!({"on": true})).unwrap(), json!({"quickMask": true}), "{mode}");
        assert!(session.active().unwrap().doc.quick_mask.is_some(), "{mode}");
        assert_eq!(session.execute(QUICK_MASK, json!({})).unwrap(), json!({"quickMask": false}), "{mode}");
        assert!(session.active().unwrap().doc.quick_mask.is_none(), "{mode}");
    }
}
