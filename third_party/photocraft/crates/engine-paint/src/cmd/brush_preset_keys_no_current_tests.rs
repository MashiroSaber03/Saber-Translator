//! #17634: Previous/Next Brush preserve an unselected brush, including after Reset Tool.

use serde_json::json;

#[test]
fn preset_keys_with_no_current_preset_preserve_the_entire_brush() {
    for reset in [false, true] {
        let mut s = crate::session();
        if reset {
            s.execute("tools.setBrush", json!({"preset": "Chalk"})).unwrap();
            assert!(s.tools.current_preset.is_some());
            s.execute("tools.setBrush", json!({"reset": true})).unwrap();
        }
        assert!(s.tools.current_preset.is_none());
        if !reset {
            // A custom, unselected brush must stay as it is, as must Reset Tool's actual defaults.
            s.execute("tools.setBrush", json!({"brush": {"size": 37, "hardness": 0.3, "spacing": 0.2}})).unwrap();
        }
        let before = (*s.tools.brush).clone();
        let revision = s.tools.brush_rev;
        for command in ["tools.nextBrush", "tools.previousBrush"] {
            for _ in 0..34 {
                let reply = s.execute(command, json!({})).expect("an unselected preset is a successful no-op");
                assert_eq!(reply["unchanged"], true, "{command}, reset={reset}");
                assert_eq!(*s.tools.brush, before, "{command}, reset={reset}");
                assert!(s.tools.current_preset.is_none(), "{command}, reset={reset}");
                assert_eq!(s.tools.brush_rev, revision, "{command} must not notify a brush change");
            }
        }
    }
}

#[test]
fn first_and_last_still_select_from_an_unselected_brush() {
    for command in ["tools.firstBrush", "tools.lastBrush"] {
        let mut s = crate::session();
        s.execute("tools.setBrush", json!({"reset": true})).unwrap();
        let order = super::panel_order(&s.tools.presets);
        let index = if command == "tools.firstBrush" { order.first() } else { order.last() }.copied().unwrap();
        let expected = s.tools.presets[index].clone();
        let expected_brush = expected.picked_over(&s.tools.brush);
        s.execute(command, json!({})).unwrap();
        assert_eq!(s.tools.current_preset.as_deref(), Some(expected.name.as_str()));
        assert_eq!(*s.tools.brush, expected_brush, "{command}");
    }
}
