use photocraft_doc::ColorIndicates;
use serde_json::json;

use crate::Session;

fn masked_session() -> Session {
    let mut session = crate::session();
    session.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
    session.execute("select.editInQuickMaskMode", json!({"on": true})).unwrap();
    session
}

#[test]
fn changing_color_indicates_records_one_invert_step_in_either_direction() {
    let mut session = masked_session();
    for (indicates, mode) in [("selected", ColorIndicates::SelectedAreas), ("masked", ColorIndicates::MaskedAreas)] {
        let steps = session.active().unwrap().history.past_len();
        session.execute("channel.options", json!({"channel": "quickMask", "indicates": indicates})).unwrap();

        let active = session.active().unwrap();
        assert_eq!(active.history.past_len(), steps + 1);
        assert_eq!(active.history.undo_label(), Some("Invert Quick Mask"));
        assert_eq!(active.doc.quick_mask.as_ref().unwrap().indicates, mode);

        session.execute("select.editInQuickMaskMode", json!({"on": false})).unwrap();
        session.execute("select.editInQuickMaskMode", json!({"on": true})).unwrap();
        assert_eq!(session.active().unwrap().doc.quick_mask.as_ref().unwrap().indicates, mode);
    }
}

#[test]
fn changing_only_the_overlay_keeps_the_quick_mask_options_label() {
    let mut session = masked_session();
    for params in [json!({"channel": "quickMask", "color": "#00ff00"}), json!({"channel": "quickMask", "indicates": "masked", "opacity": 75})] {
        let steps = session.active().unwrap().history.past_len();
        session.execute("channel.options", params).unwrap();

        let history = &session.active().unwrap().history;
        assert_eq!(history.past_len(), steps + 1);
        assert_eq!(history.undo_label(), Some("Quick Mask Options"));
    }
}
