//! #20344: Clip Thumbnails to Layer Bounds. The picture shows the layer's bounds fitted into a
//! square box as wide as the size's thumbnail (30 / 55 / 78 in the reference application), the row
//! grows to fit the box (41 / about 65 / 89) and the name starts right after the picture.

use craft::layers::ui::tree::LayerPart;
use craft::ui::list::ThumbSize;
use egui::{Rect, Vec2};
use egui_kittest::Harness;
use photocraft_engine::Session;
use serde_json::json;

use crate::PhotocraftApp;
use crate::layers_panel_nodes::{row, thumb};

type H = Harness<'static, Box<PhotocraftApp>>;

/// An 800 x 500 document: "Red" (200 x 200), "Base" (200 x 300) and "Wide" (600 x 200), at Layer
/// Bounds when `clip`.
fn harness(clip: bool) -> H {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 800, "height": 500, "background": "white"})).unwrap();
    for (name, rect) in [("Red", [50, 50, 200, 200]), ("Base", [300, 100, 200, 300]), ("Wide", [100, 150, 600, 200])] {
        s.execute("layer.new.layer", json!({"name": name})).unwrap();
        s.execute("select.rect", json!({"x": rect[0], "y": rect[1], "width": rect[2], "height": rect[3]})).unwrap();
        s.execute("edit.fill", json!({"color": "#00ffff"})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();
    }
    let mut h = Harness::builder().with_size(egui::vec2(1440.0, 900.0)).with_step_dt(1.0 / 60.0).with_max_steps(64).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        PhotocraftApp::with_context(cc.egui_ctx.clone(), s, crate::Services::default())
    });
    let ctx = h.ctx.clone();
    let (r, _) = crate::control::ControlRequest::new("ui.set", json!({"dock": {"collapsed": ["color", "properties", "history", "navigator"]}}));
    crate::control::handle(h.state_mut(), &ctx, &r);
    h.state_mut().run("prefs.set", json!({"path": "interface.clipThumbnailsToLayerBounds", "value": clip})).unwrap();
    h.run_steps(8);
    h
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

/// Within `slack` points each way: the reference's anti-aliased edges read a point or two wider.
fn near(a: Vec2, b: Vec2, slack: f32) -> bool {
    (a - b).abs().max_elem() <= slack
}

#[test]
fn layer_bounds_pictures_fit_a_square_box_and_the_row_grows_to_it() {
    let mut h = harness(true);
    for (size, square, tall, wide, pitch) in [
        (ThumbSize::Small, 30.0, Vec2::new(21.0, 30.0), Vec2::new(30.0, 11.0), 41.0),
        (ThumbSize::Medium, 55.0, Vec2::new(37.0, 54.0), Vec2::new(54.0, 19.0), 65.0),
        (ThumbSize::Large, 78.0, Vec2::new(54.0, 78.0), Vec2::new(78.0, 26.0), 89.0),
    ] {
        set_size(&mut h, size);
        let red = picture(&h, "Red");
        assert!(near(red.size(), Vec2::splat(square), 1.0), "{size:?}: a square layer fills the box: {:?}", red.size());
        assert!(near(picture(&h, "Base").size(), tall, 2.0), "{size:?}: a tall layer: {:?}, the reference's {tall:?}", picture(&h, "Base").size());
        assert!(near(picture(&h, "Wide").size(), wide, 2.0), "{size:?}: a wide layer: {:?}, the reference's {wide:?}", picture(&h, "Wide").size());
        for name in ["Red", "Base", "Wide"] {
            let height = row(&h, name).height();
            assert!((height - pitch).abs() <= 1.0, "{size:?}: {name}'s row is {height} high, the reference's {pitch}");
        }
    }
}

/// The name starts right after the picture: a narrow picture ends earlier, from the same start, so its
/// name comes left (the list places the label after the leading pictures; craft-libs' fitted
/// thumbnail trial checks that step).
#[test]
fn the_name_follows_the_picture() {
    let mut h = harness(true);
    set_size(&mut h, ThumbSize::Large);
    let (base, red) = (picture(&h, "Base"), picture(&h, "Red"));
    assert!((base.left() - red.left()).abs() <= 0.5, "every picture starts at the same x: {base:?} {red:?}");
    assert!(base.right() + 20.0 < red.right(), "the narrow picture ends well before the square one: {base:?} {red:?}");
}

/// Entire Document rows keep the document's shape and their own height.
#[test]
fn entire_document_rows_look_as_before() {
    let mut h = harness(false);
    set_size(&mut h, ThumbSize::Small);
    for name in ["Red", "Base", "Wide"] {
        assert!(near(picture(&h, name).size(), Vec2::new(30.0, 19.0), 1.0), "{name}: {:?}", picture(&h, name).size());
        assert!((row(&h, name).height() - 30.0).abs() <= 1.0, "{name}: {}", row(&h, name).height());
    }
}
