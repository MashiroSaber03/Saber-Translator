//! #20362: thumbnails of layers inside an artboard take the artboard's shape and show only the part
//! inside it (a 200 x 150 board gives 30 x ~22 at Small in the reference application, and a layer
//! that is the whole board fills its thumbnail).

use craft::layers::ui::thumbs::{LayerThumb, ThumbContents};
use craft::layers::ui::tree::{LayerPart, LayerTree};
use craft::ui::list::ThumbSize;
use craft::ui::primitives::textures::{ThumbRender, ThumbRequest, ThumbSource};
use egui::{Rect, Vec2};
use egui_kittest::Harness;
use photocraft_engine::Session;
use serde_json::json;

use crate::PhotocraftApp;
use crate::layers_panel_nodes::{layer_id, thumb};
use crate::panels::layers_tree::{PhotoLayers, PhotoThumbs};

type H = Harness<'static, Box<PhotocraftApp>>;

/// An 800 x 500 document: "Red" (200 x 200 at 50, 50) outside any artboard and "Half" (200 x 150 at
/// 50, 300), made into an artboard of its own bounds with Artboard from Layers.
fn harness() -> H {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 800, "height": 500, "background": "white"})).unwrap();
    for (name, rect) in [("Red", [50, 50, 200, 200]), ("Half", [50, 300, 200, 150])] {
        s.execute("layer.new.layer", json!({"name": name})).unwrap();
        s.execute("select.rect", json!({"x": rect[0], "y": rect[1], "width": rect[2], "height": rect[3]})).unwrap();
        s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();
    }
    s.execute("layer.new.artboardFromLayers", json!({})).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1440.0, 900.0)).with_step_dt(1.0 / 60.0).with_max_steps(64).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        PhotocraftApp::with_context(cc.egui_ctx.clone(), s, crate::Services::default())
    });
    let ctx = h.ctx.clone();
    let (r, _) = crate::control::ControlRequest::new("ui.set", json!({"dock": {"collapsed": ["color", "properties", "history", "navigator"]}}));
    crate::control::handle(h.state_mut(), &ctx, &r);
    h.state_mut().ui.layers_settings.options.thumbnail_size = ThumbSize::Small;
    h.run_steps(8);
    h
}

/// The picture inside the frame of the layer's own thumbnail.
fn picture(h: &H, name: &str) -> Rect {
    thumb(h, name, LayerPart::Pixels).shrink(1.0)
}

/// The rendered thumbnail of the layer named `name` under `contents`: how many of its pixels are
/// opaque red, and how many there are.
fn red_share(app: &PhotocraftApp, name: &str, contents: ThumbContents) -> (usize, usize) {
    let doc = &app.session.active().unwrap().doc;
    let key = LayerThumb::pixels(layer_id(app, name), contents);
    let ThumbRender::Ready(image) = PhotoThumbs::new(app, doc).render(&key, &ThumbRequest::for_cell(32.0, 1.0)) else { panic!("{name} renders a picture") };
    (image.pixels.iter().filter(|p| p.r() > 200 && p.g() < 50 && p.a() > 200).count(), image.pixels.len())
}

#[test]
fn a_layer_inside_an_artboard_shows_the_board_at_its_shape() {
    let h = harness();
    let app = h.state();
    let doc = &app.session.active().unwrap().doc;
    let half = layer_id(app, "Half");
    assert!(doc.artboard_of(half).is_some_and(|board| board != half), "Half went into an artboard");
    let half_picture = picture(&h, "Half");
    assert!((half_picture.size() - Vec2::new(30.0, 22.5)).abs().max_elem() <= 1.0, "the board's 4:3 shape: {:?}", half_picture.size());
    let (red, all) = red_share(app, "Half", ThumbContents::EntireDocument);
    assert_eq!(red, all, "Half is the whole board, so it fills its thumbnail");
}

#[test]
fn layers_outside_artboards_keep_the_document_shape_and_layer_bounds_works_inside() {
    let mut h = harness();
    let red = picture(&h, "Red");
    assert!((red.size() - Vec2::new(30.0, 19.0)).abs().max_elem() <= 1.0, "the document's 8:5 shape: {:?}", red.size());
    h.state_mut().run("prefs.set", json!({"path": "interface.clipThumbnailsToLayerBounds", "value": true})).unwrap();
    h.run_steps(4);
    let app = h.state();
    let (red, all) = red_share(app, "Half", ThumbContents::LayerBounds);
    assert_eq!(red, all, "at Layer Bounds Half fills its picture too");
    let st = app.session.active().unwrap();
    let tree = PhotoLayers::new(app, st, &app.ui.layer_filter, false, None);
    let aspect = tree.thumb_aspect(&LayerThumb::pixels(layer_id(app, "Half"), ThumbContents::LayerBounds));
    assert_eq!(aspect, Some(crate::app::thumb_aspect_of(photocraft_geom::Rect::new(50, 300, 250, 450))), "the layer's own bounds");
}

/// A gradient fill's preview is drawn square, so its thumbnail slot stays square on a wide canvas while a pixel
/// layer's takes the canvas shape.
#[test]
fn a_gradient_fill_keeps_a_square_thumbnail_on_a_wide_canvas() {
    let mut app = PhotocraftApp::new(Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 100, "background": "white"})).unwrap();
    let pixel = app.run("layer.new.layer", json!({"name": "Pix"})).unwrap()["layer"].as_u64().unwrap();
    app.run("layer.newFillLayer.gradient", json!({})).unwrap();
    let gradient = app.session.active().unwrap().active_layer.unwrap();
    assert!(matches!(
        app.session.active().unwrap().doc.layer(gradient).map(|l| &l.content),
        Some(photocraft_doc::LayerContent::Fill(photocraft_doc::Fill::Gradient { .. }))
    ));
    let st = app.session.active().unwrap();
    let tree = PhotoLayers::new(&app, st, &app.ui.layer_filter, false, None);
    let aspect = |id| tree.thumb_aspect(&LayerThumb::pixels(id, ThumbContents::EntireDocument));
    assert_eq!(aspect(gradient), Some(craft::ui::list::ThumbAspect::SQUARE), "the square gradient preview");
    assert_ne!(aspect(photocraft_doc::LayerId(pixel)), aspect(gradient), "a pixel layer keeps the wide canvas shape");
}

/// A frame's content is drawn at the frame's place, so its thumbnail slot takes the frame's shape, not
/// the content's or the canvas's, with Layer Bounds clipping on or off.
#[test]
fn a_frame_content_thumbnail_takes_the_frame_shape() {
    let mut app = PhotocraftApp::new(Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 100, "background": "white"})).unwrap();
    let content = app.run("layer.new.layer", json!({"name": "Wide"})).unwrap()["layer"].as_u64().unwrap();
    app.run("select.rect", json!({"x": 0, "y": 40, "width": 400, "height": 20})).unwrap();
    app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
    app.run("select.deselect", json!({})).unwrap();
    let frame = app.run("layer.new.frame", json!({"x": 100, "y": 0, "width": 100, "height": 100})).unwrap()["layer"].as_u64().unwrap();
    app.run("layer.frame.setContent", json!({"layer": frame, "content": content})).unwrap();
    let st = app.session.active().unwrap();
    let tree = PhotoLayers::new(&app, st, &app.ui.layer_filter, false, None);
    let square = crate::app::thumb_aspect_of(photocraft_geom::Rect::new(100, 0, 200, 100));
    for contents in [ThumbContents::EntireDocument, ThumbContents::LayerBounds] {
        let aspect = tree.thumb_aspect(&LayerThumb::frame_content(photocraft_doc::LayerId(frame), contents));
        assert_eq!(aspect, Some(square), "the frame's square place at {contents:?}");
    }
}
