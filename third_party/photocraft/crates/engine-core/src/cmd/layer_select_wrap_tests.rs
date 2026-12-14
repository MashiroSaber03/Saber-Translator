//! ⌥[ on the bottom row of the Layers panel selects the top row, and ⌥] on the top row the bottom
//! one, as in the reference application (#17631). Between the ends each press moves one row, and
//! no press adds a History state. ⇧⌥[ / ⇧⌥] (add to the selection) still stop at the ends.

use photocraft_doc::LayerId;
use serde_json::json;

use crate::Session;

/// Bottom to top: Background, Red, Top. Panel rows: Top, Red, Background.
fn session() -> (Session, [LayerId; 3]) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 8, "height": 8, "background": "white"})).unwrap();
    let bg = s.active().unwrap().doc.layers[0].id;
    let mut layer = |name: &str| LayerId(s.execute("layer.new.layer", json!({"name": name})).unwrap()["layer"].as_u64().unwrap());
    let red = layer("Red");
    let top = layer("Top");
    (s, [bg, red, top])
}

fn active(s: &Session) -> LayerId {
    s.active().unwrap().active_layer.unwrap()
}

fn history(s: &Session) -> Vec<String> {
    s.active().unwrap().history.entries()
}

#[test]
fn select_below_and_above_wrap_around_the_ends_without_history_states() {
    let (mut s, [bg, red, top]) = session();
    s.execute("layer.select", json!({"layer": top.0})).unwrap();
    let before = history(&s);
    for want in [red, bg, top, red] {
        s.execute("layer.selectBelow", json!({})).unwrap();
        assert_eq!(active(&s), want);
        assert_eq!(s.active().unwrap().selected_layers(), [want], "one row selected");
    }
    s.execute("layer.select", json!({"layer": bg.0})).unwrap();
    for want in [red, top, bg, red] {
        s.execute("layer.selectAbove", json!({})).unwrap();
        assert_eq!(active(&s), want);
        assert_eq!(s.active().unwrap().selected_layers(), [want], "one row selected");
    }
    assert_eq!(history(&s), before, "selecting a layer adds no History state");
}

#[test]
fn adding_to_the_selection_still_stops_at_the_ends() {
    let (mut s, [bg, red, top]) = session();
    s.execute("layer.select", json!({"layer": red.0})).unwrap();
    for _ in 0..2 {
        s.execute("layer.addBelowToSelection", json!({})).unwrap();
        assert_eq!(active(&s), bg);
    }
    s.execute("layer.select", json!({"layer": red.0})).unwrap();
    for _ in 0..2 {
        s.execute("layer.addAboveToSelection", json!({})).unwrap();
        assert_eq!(active(&s), top);
    }
    let mut sel = s.active().unwrap().selected_layers().to_vec();
    sel.sort();
    assert_eq!(sel, {
        let mut want = vec![red, top];
        want.sort();
        want
    });
}
