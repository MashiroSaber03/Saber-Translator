//! #20343: the Layers panel's thumbnail sizes. A fresh profile shows Small thumbnails; at Entire
//! Document the picture keeps the document's shape inside a frame that hugs it (30 x 19, 54 x 34,
//! 78 x 49 for an 800 x 500 document in the reference application), the row stands as tall as the
//! picture and the room around it (30 / 45 / 60), and a clipped layer's thumbnail moves right by
//! half its box (16 / 28 / 40).

use craft::layers::ui::tree::LayerPart;
use craft::ui::list::ThumbSize;
use egui::{Rect, Vec2};
use photocraft_engine::Session;
use serde_json::json;

use crate::layers_panel_nodes::{H, harness, row, thumb};

/// A `width` x `height` document: "Red" (200 x 200 at 50, 50), "Base" (200 x 300 at 300, 100) and
/// "Clipped" (600 x 200 at 100, 150) clipped onto Base.
fn document(width: u32, height: u32) -> Session {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": width, "height": height, "background": "white"})).unwrap();
    for (name, rect) in [("Red", [50, 50, 200, 200]), ("Base", [300, 100, 200, 300]), ("Clipped", [100, 150, 600, 200])] {
        s.execute("layer.new.layer", json!({"name": name})).unwrap();
        s.execute("select.rect", json!({"x": rect[0], "y": rect[1], "width": rect[2], "height": rect[3]})).unwrap();
        s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();
    }
    s.execute("layer.createClippingMask", json!({})).unwrap();
    s
}

/// Picks `size` as the panel's size menu does: set and saved.
fn set_size(h: &mut H, size: ThumbSize) {
    h.state_mut().ui.layers_settings.options.thumbnail_size = size;
    crate::layers_panel_ui::persist_options(h.state_mut());
    h.run_steps(4);
}

/// The picture inside the frame of the layer's own thumbnail.
fn picture(h: &H, name: &str) -> Rect {
    thumb(h, name, LayerPart::Pixels).shrink(1.0)
}

fn near(a: Vec2, b: Vec2) -> bool {
    (a - b).abs().max_elem() <= 1.0
}

/// A fresh profile starts at Small, which the empty-area menu and Panel Options show checked.
#[test]
fn a_fresh_profile_starts_with_small_thumbnails() {
    let h = harness(document(800, 500));
    assert_eq!(h.state().ui.layers_settings.options.thumbnail_size, ThumbSize::Small);
}

/// The measured sizes at Entire Document: the frame hugs the picture, which keeps the document's
/// shape, and the row stands as tall as the picture and the room around it.
#[test]
fn entire_document_pictures_keep_the_document_shape_at_every_size() {
    let mut h = harness(document(800, 500));
    for (size, want, pitch) in
        [(ThumbSize::Small, Vec2::new(30.0, 19.0), 30.0), (ThumbSize::Medium, Vec2::new(54.0, 34.0), 45.0), (ThumbSize::Large, Vec2::new(78.0, 49.0), 60.0)]
    {
        set_size(&mut h, size);
        let red = picture(&h, "Red");
        assert!(near(red.size(), want), "{size:?}: the picture is {:?}, the reference's {want:?}", red.size());
        assert!(near(picture(&h, "Base").size(), red.size()), "{size:?}: every layer shows the document's shape");
        let height = row(&h, "Red").height();
        assert!((height - pitch).abs() <= 1.0, "{size:?}: the row is {height} high, the reference's {pitch}");
    }
}

/// A portrait document fits the picture's height into the box instead (measured: 19 x 30 for a
/// 500 x 800 document at Small, the row 41 high, as tall as a square picture's).
#[test]
fn a_portrait_document_fits_the_height() {
    let mut h = harness(document(500, 800));
    set_size(&mut h, ThumbSize::Small);
    let red = picture(&h, "Red");
    assert!(near(red.size(), Vec2::new(19.0, 30.0)), "{:?}", red.size());
    assert!((row(&h, "Red").height() - 41.0).abs() <= 1.0, "{}", row(&h, "Red").height());
}

/// A clipped layer's thumbnail starts half a box right of an unclipped one: 16 / 28 / 40.
#[test]
fn a_clipped_thumbnail_moves_right_by_half_its_box() {
    let mut h = harness(document(800, 500));
    for (size, shift) in [(ThumbSize::Small, 16.0), (ThumbSize::Medium, 28.0), (ThumbSize::Large, 40.0)] {
        set_size(&mut h, size);
        let moved = picture(&h, "Clipped").left() - picture(&h, "Base").left();
        assert!((moved - shift).abs() <= 1.0, "{size:?}: moved {moved}, the reference {shift}");
    }
}
