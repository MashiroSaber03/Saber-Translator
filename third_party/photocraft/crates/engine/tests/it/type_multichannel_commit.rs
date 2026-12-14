//! #17919: committing Type-tool text in an 8-bit Multichannel document leaves no type layer. The
//! glyphs are printed as 100 % ink into every active ink channel and their outline is selected,
//! as one "New Type Layer" step.

use photocraft_color::ColorMode;
use photocraft_doc::{LayerContent, LayerId};
use photocraft_engine::Session;
use photocraft_engine::cmd::type_cmds::{commits_as_ink_fill, name_selection_commit};
use serde_json::{Value, json};

const SESSION: &str = "type-session-17919";

fn typed() -> Value {
    json!({ "text": "Hi", "x": 20, "y": 80, "size": 48, "coalesce": SESSION })
}

fn multichannel(depth: u64) -> Session {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 240, "height": 120, "depth": depth, "background": "white"})).unwrap();
    s.execute("image.mode.multichannel", json!({})).unwrap();
    assert_eq!(s.active().unwrap().doc.mode, ColorMode::Multichannel);
    s
}

/// The working layer a Type tool's click makes.
fn tool_layer(s: &mut Session, p: Value) -> u64 {
    s.type_tool_working_layer = true;
    let made = s.execute("type.create", p);
    s.type_tool_working_layer = false;
    made.unwrap()["layer"].as_u64().unwrap()
}

/// The tool's commit in this mode, as `ui-egui` runs it.
fn commit(s: &mut Session, layer: u64) {
    s.execute("type.createSelection", json!({"layer": layer, "removeLayer": true, "fillInks": true, "operation": "new", "coalesce": SESSION})).unwrap();
    name_selection_commit(s);
}

fn text_layers(s: &Session) -> usize {
    s.active().unwrap().doc.walk().into_iter().filter(|(_, _, l)| matches!(l.content, LayerContent::Text(_))).count()
}

/// Every ink channel's densities over the canvas.
fn inks(s: &Session) -> Vec<Vec<f32>> {
    let doc = &s.active().unwrap().doc;
    doc.channels.iter().map(|c| c.surface.read_region(doc.bounds())).collect()
}

fn history(s: &Session) -> Vec<String> {
    s.active().unwrap().history.entries()
}

#[test]
fn the_commit_prints_the_glyphs_into_every_active_ink_and_selects_them() {
    let mut s = multichannel(8);
    let before = inks(&s);
    assert_eq!(before.len(), 3, "the conversion made Cyan, Magenta and Yellow");
    let steps = history(&s).len();
    let layer = tool_layer(&mut s, typed());
    assert!(commits_as_ink_fill(s.active().unwrap(), LayerId(layer)));
    commit(&mut s, layer);

    assert_eq!(text_layers(&s), 0, "no type layer remains");
    let after = inks(&s);
    for (k, (a, b)) in after.iter().zip(&before).enumerate() {
        assert!(a.iter().zip(b).any(|(a, b)| a > b), "ink {k} got glyph ink");
        assert!(a.iter().any(|v| *v > 0.0 && *v < 1.0), "ink {k}: the edges are anti-aliased");
        assert!(a.iter().any(|v| *v >= 1.0 - 1e-3), "ink {k}: the glyph bodies are solid");
    }
    assert_eq!(after[0], after[1], "every active ink gets the same print");
    // The ink lies where the selection is: its outline is the print's.
    let doc = &s.active().unwrap().doc;
    let sel = doc.selection.as_ref().expect("the glyph outline is selected");
    let b = doc.bounds();
    for y in b.y0..b.y1 {
        for x in b.x0..b.x1 {
            let ink = after[0][(y * b.width() as i32 + x) as usize];
            assert_eq!(ink > 0.0, sel.sample_channel(x, y, 0) > 0.0, "ink and selection agree at {x},{y}");
        }
    }
    let h = history(&s);
    assert_eq!(h.len(), steps + 1, "one history state for the session: {h:?}");
    assert_eq!(h.last().map(String::as_str), Some("New Type Layer"));

    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(inks(&s), before, "undo restores the channels");
    assert!(s.active().unwrap().doc.selection.is_none(), "and the selection state");
}

#[test]
fn a_single_active_ink_is_the_only_one_printed() {
    let mut s = multichannel(8);
    s.execute("channel.target", json!({"channel": 0})).unwrap();
    let before = inks(&s);
    let layer = tool_layer(&mut s, typed());
    commit(&mut s, layer);
    let after = inks(&s);
    assert_ne!(after[0], before[0], "the targeted ink is printed");
    assert_eq!(after[1], before[1], "an inactive ink keeps its pixels");
    assert_eq!(after[2], before[2], "an inactive ink keeps its pixels");
}

#[test]
fn an_existing_selection_clips_the_fill_and_is_replaced() {
    let mut s = multichannel(8);
    let layer = tool_layer(&mut s, typed());
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 40, "height": 120})).unwrap();
    let old = s.active().unwrap().doc.selection.as_ref().unwrap().content_bounds();
    commit(&mut s, layer);
    let doc = &s.active().unwrap().doc;
    let b = doc.bounds();
    let printed = doc.channels[0].surface.read_region(b);
    let sel = doc.selection.as_ref().unwrap().content_bounds();
    assert!(sel.x1 > old.x1, "the new selection is the whole glyph outline, not clipped by the old one");
    for y in b.y0..b.y1 {
        for x in old.x1..b.x1 {
            assert_eq!(printed[(y * b.width() as i32 + x) as usize], 0.0, "no ink outside the earlier selection at {x},{y}");
        }
    }
    assert!(printed.iter().any(|v| *v > 0.0), "inside it the glyphs print");
}

/// A paragraph type layer in `s`, for the refusal of `fillInks` on it.
fn paragraph_in(s: &mut Session) -> u64 {
    let mut boxed = typed();
    boxed["box"] = json!([20.0, 20.0, 180.0, 80.0]);
    tool_layer(s, boxed)
}

#[test]
fn unmeasured_cases_keep_their_type_layer() {
    // 16-bit Multichannel.
    let mut s = multichannel(16);
    let layer = tool_layer(&mut s, typed());
    assert!(!commits_as_ink_fill(s.active().unwrap(), LayerId(layer)), "16-bit keeps today's behaviour");
    assert!(s.execute("type.createSelection", json!({"layer": layer, "removeLayer": true, "fillInks": true})).is_err());

    // Paragraph and vertical text.
    let mut s = multichannel(8);
    let mut boxed = typed();
    boxed["box"] = json!([20.0, 20.0, 180.0, 80.0]);
    let paragraph = tool_layer(&mut s, boxed);
    assert!(!commits_as_ink_fill(s.active().unwrap(), LayerId(paragraph)), "paragraph text keeps its type layer");
    let mut vertical = typed();
    vertical["orientation"] = json!("vertical");
    // A fresh session: the paragraph layer above would also block the ink fill, hiding the orientation check.
    let mut s = multichannel(8);
    let v = tool_layer(&mut s, vertical);
    assert!(!commits_as_ink_fill(s.active().unwrap(), LayerId(v)), "vertical text keeps its type layer");
    // The command itself refuses them too, before anything changes.
    let before = inks(&s);
    assert!(s.execute("type.createSelection", json!({"layer": v, "removeLayer": true, "fillInks": true})).is_err());
    assert_eq!(inks(&s), before, "no ink was printed");
    assert_eq!(text_layers(&s), 1, "the type layer stays");
    let mut sp = multichannel(8);
    let p = paragraph_in(&mut sp);
    assert!(sp.execute("type.createSelection", json!({"layer": p, "removeLayer": true, "fillInks": true})).is_err());

    // A plain RGB document has no inks to print.
    let mut rgb = Session::new();
    rgb.execute("file.new", json!({"width": 240, "height": 120})).unwrap();
    let l = rgb.execute("type.create", typed()).unwrap()["layer"].as_u64().unwrap();
    assert!(!commits_as_ink_fill(rgb.active().unwrap(), LayerId(l)));
}
