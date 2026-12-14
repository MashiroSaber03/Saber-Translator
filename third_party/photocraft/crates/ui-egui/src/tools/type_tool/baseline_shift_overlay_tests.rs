//! #21625: baseline shift moves a type layer's glyphs, and the editor's caret, selection highlight and composition
//! underline move with them.

use craft::text::ui::editor::{CaretAffinity, TextEditorHost as _};
use photocraft_doc::LayerId;
use serde_json::json;

use super::PhotocraftApp;
use super::host::LayerHost;
use super::layout::layout;

/// "ABCD EFGH" in a box that wraps it after the space, raised by `shift` points, open in the editor.
fn editing(shift: f32) -> (Box<PhotocraftApp>, LayerId) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 640, "height": 360})).unwrap();
    let made = app.run("type.create", json!({"text": "ABCD EFGH", "size": 24, "box": [100, 100, 90, 200], "baselineShift": shift})).unwrap();
    let id = LayerId(made["layer"].as_u64().unwrap());
    app.sync_views();
    super::commit_tests::edit_active(&mut app);
    (app, id)
}

/// The top of the layer's drawn glyphs, document y.
fn ink_top(app: &mut PhotocraftApp, id: LayerId) -> f64 {
    let (l, aff, _) = layout(app, id).unwrap();
    let [x0, y0, _, _] = photocraft_text::render::ink_bounds(&l).unwrap();
    aff.apply(photocraft_geom::Point::new(x0, y0)).y
}

/// The document y of each mark the editor draws over the text: the caret inside a line and at the end of the
/// soft-wrapped first line, the selection highlight's corners and the composition underline's ends.
fn marks(app: &mut PhotocraftApp, id: LayerId) -> Vec<f64> {
    let (l, _, _) = layout(app, id).unwrap();
    assert_eq!(l.lines.iter().map(|ln| ln.range.clone()).collect::<Vec<_>>(), [0..5, 5..9], "the box wraps the text after the space");
    let mut host = LayerHost::new(app, id);
    let mut ys = Vec::new();
    for (at, affinity) in [(2, CaretAffinity::Downstream), (5, CaretAffinity::Upstream), (7, CaretAffinity::Downstream)] {
        let caret = host.caret(at, affinity).unwrap();
        ys.extend([caret.top.y, caret.bottom.y]);
    }
    ys.extend(host.selection_quads(0..9).iter().flatten().map(|p| p.y));
    ys.extend(host.underline_segments(0..9).iter().flatten().map(|p| p.y));
    ys
}

#[test]
fn the_editor_marks_move_with_baseline_shifted_glyphs() {
    let ((mut plain, a), (mut raised, b)) = (editing(0.0), editing(30.0));
    let moved = ink_top(&mut raised, b) - ink_top(&mut plain, a);
    assert!(moved < -20.0, "the shift raises the glyphs: {moved}");
    let (before, after) = (marks(&mut plain, a), marks(&mut raised, b));
    assert_eq!(before.len(), after.len());
    for (i, (p, r)) in before.iter().zip(&after).enumerate() {
        assert!((r - p - moved).abs() < 0.5, "mark {i} moved {}, the glyphs {moved}", r - p);
    }
}
