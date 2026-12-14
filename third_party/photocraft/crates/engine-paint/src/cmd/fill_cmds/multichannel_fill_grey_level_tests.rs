//! #19721: a colour fill in a Multichannel document writes the colour's grey in the working Gray space of
//! Color Settings into every channel. Measured in the reference application (8 bits): with Gray at Dot
//! Gain 20 % (the default) 3366cc gives 82 and ff8000 145; with Gray Gamma 2.2 they give 104 and 164. The Spot
//! working space plays no part.

use super::*;
use serde_json::json;

/// A grey 8-bit RGB document turned into Multichannel (Cyan, Magenta, Yellow; tone 255 = no ink), after
/// `settings` went to Edit › Color Settings, filled with the foreground `hex`.
fn fill(settings: serde_json::Value, hex: &str) -> Vec<i32> {
    let mut s = crate::session();
    s.execute("edit.colorSettings", settings).unwrap();
    s.execute("file.new", json!({"width": 16, "height": 16, "mode": "rgb", "depth": 8, "background": "white"})).unwrap();
    s.execute("edit.fill", json!({"contents": "color", "color": "#808080"})).unwrap();
    s.execute("image.mode.multichannel", json!({})).unwrap();
    s.execute("tools.setColors", json!({"foreground": hex})).unwrap();
    s.execute("edit.fill", json!({"contents": "foreground"})).unwrap();
    let st = s.active().unwrap();
    st.doc.channels.iter().filter(|c| c.spot.is_some()).map(|c| ((1.0 - c.surface.read_region(Rect::new(8, 8, 9, 9))[0]) * 255.0).round() as i32).collect()
}

fn assert_level(got: &[i32], want: i32, what: &str) {
    assert!(got.len() == 3 && got.iter().all(|v| (v - want).abs() <= 1), "{what}: channels {got:?}, want {want} ± 1 in each");
}

#[test]
fn the_default_working_gray_gives_the_measured_level_in_every_channel() {
    for (hex, want) in [("#3366cc", 82), ("#ff8000", 145)] {
        assert_level(&fill(json!({"reset": true}), hex), want, hex);
    }
}

#[test]
fn the_level_follows_the_working_gray_not_the_spot_working_space() {
    let gamma = json!({"workingGray": "gray-gamma-2.2"});
    for (hex, want) in [("#3366cc", 104), ("#ff8000", 164)] {
        assert_level(&fill(gamma.clone(), hex), want, &format!("{hex} with Gray Gamma 2.2"));
    }
    let default = fill(json!({"reset": true}), "#3366cc");
    assert_eq!(fill(json!({"spotDotGain": 10}), "#3366cc"), default, "the Spot working space changed the fill grey");
}
