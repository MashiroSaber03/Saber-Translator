//! #17635: ⇧[ / ⇧] leave a sampled (image) brush tip as it is, since such a tip has no hardness:
//! hardness, size, spacing and the tip stay, with no error. Round tips keep the quarter steps.

use serde_json::json;

use crate::Session;

fn chalk() -> Session {
    let mut s = crate::session();
    s.execute("tools.setBrush", json!({"preset": "Chalk"})).unwrap();
    s.execute("tools.setBrush", json!({"brush": {"hardness": 0.5}})).unwrap();
    assert!(s.tools.brush.tip.bitmap().is_some(), "Chalk has a sampled tip");
    s
}

#[test]
fn the_hardness_keys_leave_a_sampled_tip_unchanged() {
    for command in ["tools.increaseBrushHardness", "tools.decreaseBrushHardness"] {
        let mut s = chalk();
        let before = s.tools.brush.clone();
        let r = s.execute(command, json!({})).expect("no error for a sampled tip");
        let after = &s.tools.brush;
        assert_eq!(after.hardness, 0.5, "{command}: hardness");
        assert_eq!(after.size, before.size, "{command}: size");
        assert_eq!(after.spacing, before.spacing, "{command}: spacing");
        assert_eq!(*after.tip, *before.tip, "{command}: tip");
        assert_eq!(r["unchanged"], true, "{command}");
    }
}

#[test]
fn repeated_presses_on_a_sampled_tip_still_change_nothing() {
    let mut s = chalk();
    for _ in 0..5 {
        s.execute("tools.increaseBrushHardness", json!({})).unwrap();
    }
    assert_eq!(s.tools.brush.hardness, 0.5);
    for _ in 0..5 {
        s.execute("tools.decreaseBrushHardness", json!({})).unwrap();
    }
    assert_eq!(s.tools.brush.hardness, 0.5);
}

#[test]
fn round_tips_keep_the_quarter_steps() {
    let mut s = crate::session();
    s.execute("tools.setBrush", json!({"brush": {"hardness": 0.5}})).unwrap();
    assert!(s.tools.brush.tip.bitmap().is_none(), "the default tip is round");
    s.execute("tools.increaseBrushHardness", json!({})).unwrap();
    assert_eq!(s.tools.brush.hardness, 0.75);
    s.execute("tools.increaseBrushHardness", json!({})).unwrap();
    s.execute("tools.increaseBrushHardness", json!({})).unwrap();
    assert_eq!(s.tools.brush.hardness, 1.0);
    for want in [0.75, 0.5, 0.25, 0.0, 0.0] {
        s.execute("tools.decreaseBrushHardness", json!({})).unwrap();
        assert_eq!(s.tools.brush.hardness, want);
    }
}
