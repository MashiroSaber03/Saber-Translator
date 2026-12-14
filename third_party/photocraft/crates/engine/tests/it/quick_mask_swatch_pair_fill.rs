//! Edit › Fill's Foreground and Background in Quick Mask take the Quick Mask pair, not the
//! normal pair converted to grey (#17490).

use photocraft_engine::Session;
use serde_json::json;

fn quick_mask_value(s: &Session) -> f32 {
    let doc = &s.active().unwrap().doc;
    doc.quick_mask.as_ref().unwrap().surface.read_region(doc.bounds())[0]
}

#[test]
fn fill_foreground_and_background_in_quick_mask_use_the_quick_mask_pair() {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 8, "height": 8})).unwrap();
    let (red, blue) = ([200.0 / 255.0, 30.0 / 255.0, 30.0 / 255.0, 1.0], [30.0 / 255.0, 30.0 / 255.0, 200.0 / 255.0, 1.0]);
    s.execute("tools.setColors", json!({"foreground": red, "background": blue})).unwrap();
    s.execute("select.editInQuickMaskMode", json!({"on": true})).unwrap();
    // The Quick Mask pair starts white / black.
    s.execute("edit.fill", json!({"contents": "background"})).unwrap();
    assert!(quick_mask_value(&s) < 1.0 / 255.0, "background fills black");
    s.execute("edit.fill", json!({"contents": "foreground"})).unwrap();
    assert!(quick_mask_value(&s) > 254.0 / 255.0, "foreground fills white");
}
