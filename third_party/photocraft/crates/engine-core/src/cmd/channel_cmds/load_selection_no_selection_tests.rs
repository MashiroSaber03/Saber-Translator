//! #19599: loading layer transparency/masks starts a selection when none exists.

use super::*;
use photocraft_color::SampleType;
use photocraft_doc::{LayerId, LayerMask};

#[derive(Clone, Copy, Debug)]
enum Source {
    Transparency,
    Mask,
}

impl Source {
    fn channel(self) -> &'static str {
        match self {
            Self::Transparency => "transparency",
            Self::Mask => "mask",
        }
    }
}

fn fixture(source: Source, depth: u32, area: Rect, content: Rect, coverage: f32) -> (Session, LayerId) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width":area.width(),"height":area.height(),"depth":depth,"background":"transparent"})).unwrap();
    s.execute("layer.new.layer", json!({"name":"Thumbnail source"})).unwrap();
    let id = s.active().unwrap().active_layer.unwrap();
    s.edit("Fixture source", |doc, _| {
        let format = channel_format(doc);
        let layer = doc.layer_mut(id).unwrap();
        match source {
            Source::Transparency => layer.surface_mut().unwrap().fill_rect(content, &[0.2, 0.4, 0.6, coverage]),
            Source::Mask => {
                let mut surface = Surface::new(format);
                surface.fill_rect(content, &[coverage]);
                layer.mask = Some(LayerMask { surface, ..LayerMask::reveal_all() });
            }
        }
        Ok(())
    })
    .unwrap();
    // Thumbnail parameters name the source layer, independently of which layer is active.
    s.execute("layer.new.layer", json!({"name":"Keep active"})).unwrap();
    assert_ne!(s.active().unwrap().active_layer, Some(id));
    assert!(s.active().unwrap().doc.selection.is_none());
    (s, id)
}

fn load(s: &mut Session, source: Source, layer: LayerId, operation: &str) -> Value {
    s.execute("select.loadSelection", json!({"channel":source.channel(),"layer":layer.0,"operation":operation})).unwrap()
}

fn mask(s: &Session) -> &Surface {
    s.active().unwrap().doc.selection.as_ref().expect("#19599 loading into no selection must select the thumbnail source")
}

fn absent_source_matches_new(source: Source, content: Rect) {
    let area = Rect::new(0, 0, 800, 500);
    for depth in [8, 16, 32] {
        let (mut s, layer) = fixture(source, depth, area, content, 1.0);
        let active = s.active().unwrap().active_layer;
        assert_eq!(load(&mut s, source, layer, "new"), json!({"selected":true}));
        let expected = mask(&s).read_region(area);
        assert_eq!(mask(&s).content_bounds().intersect(&area), content);
        assert!(s.undo());
        assert!(s.active().unwrap().doc.selection.is_none());
        for operation in ["new", "replace", "add", "subtract", "intersect"] {
            let history = s.active().unwrap().history.past_len();
            assert_eq!(load(&mut s, source, layer, operation), json!({"selected":true}), "{source:?}/depth{depth}/{operation}");
            assert_eq!(mask(&s).content_bounds().intersect(&area), content);
            assert!(mask(&s).read_region(area) == expected, "{source:?}/depth{depth}/{operation}: same coverage as plain Ctrl-click");
            let state = s.active().unwrap();
            assert_eq!(state.active_layer, active, "loading the clicked thumbnail does not activate its layer");
            assert_eq!(state.history.past_len(), history + 1);
            assert_eq!(state.history.undo_label(), Some("Load Selection"));
            assert!(s.undo());
            assert!(s.active().unwrap().doc.selection.is_none(), "Undo restores genuinely absent selection");
            assert!(s.redo());
            assert!(mask(&s).read_region(area) == expected);
            assert!(s.undo());
        }
    }
}

#[test]
fn absent_transparency_subtract_and_intersect_load_the_measured_rectangle() {
    absent_source_matches_new(Source::Transparency, Rect::new(300, 50, 500, 250));
}

#[test]
fn absent_layer_mask_subtract_and_intersect_load_the_measured_left_half() {
    absent_source_matches_new(Source::Mask, Rect::new(0, 0, 400, 500));
}

// Independent byte-grid channel arithmetic: round a*b/255 to the nearest byte.
fn multiply(a: u8, b: u8) -> u8 {
    ((u32::from(a) * u32::from(b) + 127) / 255) as u8
}

fn assert_values(s: &Session, expected: [u8; 4]) {
    for (x, expected) in [1, 3, 5, 7].into_iter().zip(expected) {
        let actual = s.active().unwrap().doc.selection.as_ref().map_or(0.0, |selection| selection.sample_channel(x, 1, 0));
        assert_eq!((actual * 255.0).round() as u8, expected, "x{x}");
    }
}

#[test]
fn an_existing_partial_selection_keeps_scaled_add_subtract_and_intersect() {
    let area = Rect::new(0, 0, 8, 4);
    for source in [Source::Transparency, Source::Mask] {
        for depth in [8, 16, 32] {
            let (mut s, layer) = fixture(source, depth, area, Rect::new(2, 0, 6, 4), 128.0 / 255.0);
            for (operation, expected) in
                [("add", [160, 255 - multiply(95, 127), 128, 0]), ("subtract", [160, multiply(160, 127), 0, 0]), ("intersect", [0, multiply(160, 128), 0, 0])]
            {
                s.edit("Fixture partial selection", |doc, _| {
                    let mut old = Surface::new(PixelFormat::GRAY8);
                    old.fill_rect(Rect::new(0, 0, 4, 4), &[160.0 / 255.0]);
                    doc.selection = Some(old);
                    Ok(())
                })
                .unwrap();
                load(&mut s, source, layer, operation);
                assert_values(&s, expected);
                assert!(s.undo());
                assert_values(&s, [160, 160, 0, 0]);
            }
        }
    }
}

#[test]
fn a_full_tileless_selection_is_existing_and_keeps_its_arithmetic() {
    let area = Rect::new(0, 0, 8, 4);
    for source in [Source::Transparency, Source::Mask] {
        for (depth, sample) in [(8, SampleType::U8), (16, SampleType::U16), (32, SampleType::F32)] {
            let (mut s, layer) = fixture(source, depth, area, Rect::new(2, 0, 6, 4), 128.0 / 255.0);
            for (operation, expected) in [("add", [255; 4]), ("subtract", [255, 127, 127, 255]), ("intersect", [0, 128, 128, 0])] {
                s.edit("Fixture full tileless selection", |doc, _| {
                    doc.selection = Some(Surface::with_default(PixelFormat::GRAY8.with_sample(sample), &[1.0]));
                    Ok(())
                })
                .unwrap();
                assert_eq!(mask(&s).tile_count(), 0);
                load(&mut s, source, layer, operation);
                assert_values(&s, expected);
                assert!(s.undo());
                assert_eq!(mask(&s).tile_count(), 0);
                assert_eq!(mask(&s).format(), PixelFormat::GRAY8.with_sample(sample));
                assert_values(&s, [255; 4]);
            }
        }
    }
}

#[test]
fn an_empty_loaded_source_stays_unselected() {
    let area = Rect::new(0, 0, 8, 4);
    for source in [Source::Transparency, Source::Mask] {
        let (mut s, layer) = fixture(source, 8, area, area, 0.0);
        for operation in ["subtract", "intersect"] {
            let history = s.active().unwrap().history.past_len();
            assert_eq!(load(&mut s, source, layer, operation), json!({"selected":false}));
            assert!(s.active().unwrap().doc.selection.is_none());
            assert_eq!(s.active().unwrap().history.past_len(), history + 1);
            assert!(s.undo());
            assert!(s.active().unwrap().doc.selection.is_none());
        }
    }
}

#[test]
fn other_scaled_combine_callers_keep_their_absent_selection_behavior() {
    let area = Rect::new(0, 0, 2, 1);
    for mode in [SelectionMode::Subtract, SelectionMode::Intersect] {
        assert!(sel::combine_scaled(None, &[1.0, 0.5], area, mode).is_none());
    }
}
