use craft::layers::ui::thumbs::{LayerThumb, ThumbContents};
use craft::ui::primitives::textures::{ThumbRender, ThumbRequest, ThumbSource};
use egui::{Color32, ColorImage};
use photocraft_color::{ColorMode, PixelFormat, SampleType, convert::srgb_to_linear};
use photocraft_doc::{Document, Layer, LayerId};
use photocraft_engine::{color_cmds::ColorExt, display_color::Display};
use photocraft_geom::{Rect, Size};
use serde_json::json;

use crate::PhotocraftApp;
use crate::panels::layers_tree::PhotoThumbs;

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("edit.colorSettings", json!({"monitorProfile": "srgb", "workingGray": "dot-gain-20-compat"})).unwrap();
    app
}

fn request() -> ThumbRequest {
    ThumbRequest::for_cell(64.0, 1.0)
}

fn thumbnail(app: &PhotocraftApp, layer: LayerId) -> ColorImage {
    let doc = &app.session.active().unwrap().doc;
    let key = LayerThumb::pixels(layer, ThumbContents::EntireDocument);
    let ThumbRender::Ready(image) = PhotoThumbs::new(app, doc).render(&key, &request()) else { panic!("the Layers thumbnail renders synchronously") };
    image
}

fn canvas(app: &PhotocraftApp) -> ColorImage {
    let doc = &app.session.active().unwrap().doc;
    let (display, _) = crate::canvas::canvas_display(app, doc, None);
    crate::canvas::display_image(display.as_deref(), &photocraft_compose::render(doc, doc.bounds()))
}

fn colours_agree(actual: Color32, expected: Color32) -> bool {
    actual.to_array().into_iter().zip(expected.to_array()).all(|(a, e)| a.abs_diff(e) <= 2)
}

fn gray_app() -> (Box<PhotocraftApp>, LayerId) {
    let mut app = app();
    let format = PixelFormat { mode: ColorMode::Grayscale, sample: SampleType::U8, alpha: true };
    let mut doc = Document::new("Gray swatches", Size::new(64, 64), format.mode, format.sample);
    let mut layer = Layer::raster("Swatches", format);
    let surface = layer.surface_mut().unwrap();
    surface.fill_rect(Rect::new(0, 0, 32, 64), &[0.25, 1.0]);
    surface.fill_rect(Rect::new(32, 0, 64, 64), &[0.75, 1.0]);
    let id = layer.id;
    doc.layers.push(layer);
    app.session.add_document(doc, None);
    (app, id)
}

#[test]
fn gray_thumbnail_shows_the_canvas_tone_for_both_swatches() {
    let (app, layer) = gray_app();
    let (thumb, reference) = (thumbnail(&app, layer), canvas(&app));
    for at in [(16, 32), (48, 32)] {
        assert!(colours_agree(thumb[at], reference[at]), "gray swatch at {at:?}: thumbnail {:?}, canvas {:?}", thumb[at], reference[at]);
    }
}

#[test]
fn gray_thumbnail_is_invalidated_when_the_canvas_working_gray_changes() {
    let (mut app, layer) = gray_app();
    let revision = |app: &PhotocraftApp| {
        let doc = &app.session.active().unwrap().doc;
        PhotoThumbs::new(app, doc).revision(&LayerThumb::pixels(layer, ThumbContents::EntireDocument), &request())
    };
    let before = revision(&app);
    let at = (16, 32);
    let original = canvas(&app)[at];
    app.run("edit.colorSettings", json!({"workingGray": "sgray"})).unwrap();
    let updated = canvas(&app)[at];
    assert!(!colours_agree(original, updated), "the same stored gray changes tone on the canvas");
    assert_ne!(before, revision(&app), "the cached thumbnail must follow the new display transform");
    assert!(colours_agree(thumbnail(&app, layer)[at], updated));
}

#[test]
fn rgb32_thumbnail_matches_canvas_over_both_checker_colours() {
    let mut app = app();
    let papers = craft::layers::ui::panel::LAYER_THUMB_CHECKER;
    let format = PixelFormat { mode: ColorMode::Rgb, sample: SampleType::F32, alpha: true };
    let mut doc = Document::new("Red on checker paper", Size::new(64, 64), format.mode, format.sample);
    let mut paper = Layer::raster("Light and dark paper", format);
    for (i, colour) in papers.iter().enumerate() {
        // The paper is specified in display RGB. Store the corresponding linear RGB under the paint.
        let [r, g, b] = [colour.r(), colour.g(), colour.b()].map(|v| srgb_to_linear(f32::from(v) / 255.0));
        let x = 32 * i as i32;
        paper.surface_mut().unwrap().fill_rect(Rect::new(x, 0, x + 32, 64), &[r, g, b, 1.0]);
    }
    let mut red = Layer::raster("Red", format);
    let surface = red.surface_mut().unwrap();
    surface.fill_rect(Rect::new(0, 0, 64, 24), &[1.0, 0.0, 0.0, 0.5]);
    surface.fill_rect(Rect::new(0, 24, 64, 48), &[1.0, 0.0, 0.0, 1.0]);
    let layer = red.id;
    doc.layers.extend([paper, red]);
    app.session.add_document(doc, None);
    app.run("edit.assignProfile", json!({"profile": "linear-srgb"})).unwrap();

    let (thumb, reference) = (thumbnail(&app, layer), canvas(&app));
    for (paper, canvas_x) in papers.into_iter().zip([16, 48]) {
        for (kind, y) in [("half-transparent", 12), ("opaque", 36), ("clear", 56)] {
            let expected = reference[(canvas_x, y)];
            // Depending on the checker phase, the appropriate shade can fall at any x on the row.
            // Include the paper blend so this also examines what the previous transparent texture showed.
            assert!(
                (0..thumb.size[0]).any(|x| colours_agree(paper.blend(thumb[(x, y)]), expected)),
                "{kind} red on {paper:?}: expected canvas colour {expected:?} somewhere in the thumbnail row"
            );
        }
    }

    app.run("edit.colorSettings", json!({"monitorProfile": "auto"})).unwrap();
    let layers_version = |app: &PhotocraftApp| crate::panels::region_versions::panel(app, "layers");
    let before = layers_version(&app);
    let at = (16, 36);
    let original = thumbnail(&app, layer)[at];
    let p3 = photocraft_engine::color_cmds::resolve_profile("display-p3", None, None).unwrap().to_bytes();
    app.session.color_mut().set_displays(Ok(vec![Display {
        id: 1,
        name: "Test display".into(),
        frame: [0.0, 0.0, 1920.0, 1080.0],
        profile_name: Some("Display P3".into()),
        icc: Some(p3),
    }]));
    assert_ne!(layers_version(&app), before, "the replayed Layers panel must refresh when the monitor changes");
    let updated = thumbnail(&app, layer)[at];
    assert!(!colours_agree(original, updated));
    assert!(colours_agree(updated, canvas(&app)[at]), "the same layer now uses the new display profile");
}
