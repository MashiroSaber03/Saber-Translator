//! #18487: a shape layer's row menu has Copy Shape Attributes, and Paste Shape Attributes once something was copied.
//! Paste puts the copied fill and whole stroke on the targets in one history step; a selection of shape layers only
//! pastes; other layer kinds have neither entry. Measured in the reference application.

use craft::layers::ui::panel::MenuTarget;
use craft::layers::ui::tree::LayerRowKey;
use craft::ui::contract::Entry;
use photocraft_doc::{Layer, LayerContent, LayerId, ShapeLayer};
use photocraft_engine::Session;
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::panels::layers_tree::{PhotoLayers, row_menu};

const COPY: &str = "layer.copyShapeAttributes";
const PASTE: &str = "layer.pasteShapeAttributes";

struct Doc {
    app: Box<PhotocraftApp>,
    /// Red, with a dashed black stroke outside the path.
    stroked: LayerId,
    /// Green, no stroke, layer opacity 50 %.
    plain: LayerId,
    pixel: LayerId,
    text: LayerId,
}

fn made(v: Value) -> LayerId {
    LayerId(v["layer"].as_u64().unwrap())
}

fn setup() -> Doc {
    let mut app = PhotocraftApp::new(Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 200, "height": 120, "background": "white"})).unwrap();
    app.run("layer.new.layer", json!({"name": "Pixels"})).unwrap();
    let pixel = app.session.active().unwrap().active_layer.unwrap();
    let text = made(app.run("type.create", json!({"x": 6, "y": 110, "text": "Hi", "size": 10})).unwrap());
    let stroke = json!({"width": 6, "color": "#000000", "align": "outside", "cap": "round", "dashes": [4, 2]});
    let stroked = made(app.run("shape.create", json!({"kind": "rect", "rect": [10, 10, 60, 60], "fill": "#ff0000", "stroke": stroke})).unwrap());
    let plain = made(app.run("shape.create", json!({"kind": "ellipse", "rect": [100, 10, 60, 60], "fill": "#00c800"})).unwrap());
    app.run("layer.setProps", json!({"layer": plain.0, "opacity": 0.5})).unwrap();
    Doc { app, stroked, plain, pixel, text }
}

fn select(app: &mut PhotocraftApp, ids: &[LayerId]) {
    app.run("layer.select", json!({"layers": ids.iter().map(|id| id.0).collect::<Vec<_>>()})).unwrap();
}

/// The menu a right-click on `on` opens with `selected` selected.
fn menu(app: &mut PhotocraftApp, selected: &[LayerId], on: LayerId) -> Vec<Entry<String>> {
    select(app, selected);
    let mut target = MenuTarget::new(Some(LayerRowKey::Layer(on)));
    target.on_selection = selected.len() > 1;
    let st = app.session.active().unwrap();
    let tree = PhotoLayers::new(app, st, &Default::default(), false, None);
    row_menu(app, &tree, &target)
}

fn entry<'a>(menu: &'a [Entry<String>], id: &str) -> Option<&'a Entry<String>> {
    menu.iter().find(|e| e.value().is_some_and(|v| v == id))
}

fn layer(app: &PhotocraftApp, id: LayerId) -> Layer {
    app.session.active().unwrap().doc.layer(id).unwrap().clone()
}

fn shape(app: &PhotocraftApp, id: LayerId) -> ShapeLayer {
    match layer(app, id).content {
        LayerContent::Shape(shape) => shape,
        _ => panic!("layer {} is not a shape layer", id.0),
    }
}

fn steps(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.entries().len()
}

/// Runs the entry `id` of the row menu at `on` as the panel does, failing when the menu lacks it or greys it.
fn click(app: &mut PhotocraftApp, selected: &[LayerId], on: LayerId, id: &str) {
    let m = menu(app, selected, on);
    let e = entry(&m, id).unwrap_or_else(|| panic!("{id} is in the menu"));
    assert!(e.is_enabled(), "{id} is live");
    app.run(id, json!({})).unwrap();
}

/// A shape layer offers Copy, and Paste only once something was copied; pixel and type layers offer neither.
#[test]
fn the_shape_row_menu_copies_and_offers_paste_only_once_copied() {
    let Doc { mut app, stroked, plain, pixel, text } = setup();
    let m = menu(&mut app, &[stroked], stroked);
    assert!(entry(&m, COPY).is_some_and(Entry::is_enabled), "Copy Shape Attributes on a shape layer");
    assert!(entry(&m, PASTE).is_none(), "no Paste before anything was copied");
    let before = steps(&app);
    click(&mut app, &[stroked], stroked, COPY);
    assert_eq!(steps(&app), before, "copying adds no history step");
    for on in [stroked, plain] {
        let m = menu(&mut app, &[on], on);
        assert!(entry(&m, COPY).is_some(), "Copy stays");
        assert!(entry(&m, PASTE).is_some_and(Entry::is_enabled), "Paste once copied");
    }
    for on in [pixel, text] {
        let m = menu(&mut app, &[on], on);
        assert!(entry(&m, COPY).is_none() && entry(&m, PASTE).is_none(), "layer {} offers neither", on.0);
    }
}

/// Paste puts the copied fill and the whole stroke on the target in one named step; its path, live shape and
/// layer opacity stay. Undo takes it back.
#[test]
fn paste_puts_the_fill_and_the_whole_stroke_on_the_target() {
    let Doc { mut app, stroked, plain, .. } = setup();
    let source = shape(&app, stroked);
    let target = shape(&app, plain);
    assert_ne!(source.fill, target.fill);
    click(&mut app, &[stroked], stroked, COPY);
    let before = steps(&app);
    click(&mut app, &[plain], plain, PASTE);
    assert_eq!(steps(&app), before + 1, "one history step");
    assert_eq!(app.session.active().unwrap().history.entries().last().map(String::as_str), Some("Set Shape Layer Fill"));
    let pasted = shape(&app, plain);
    assert_eq!(pasted.fill, source.fill, "the fill");
    assert_eq!(pasted.stroke, source.stroke, "the whole stroke");
    assert_eq!(pasted.path, target.path, "the target keeps its path");
    assert_eq!(pasted.live, target.live, "and its live shape");
    assert_ne!(pasted.cache, target.cache, "the layer is drawn again");
    assert_eq!(layer(&app, plain).opacity, 0.5, "and its layer opacity");
    app.run("edit.undo", json!({})).unwrap();
    assert_eq!(shape(&app, plain).stroke, target.stroke, "undo takes the stroke back");
    assert_eq!(shape(&app, plain).fill, target.fill, "and the fill");
}

/// Attributes copied from a layer without a stroke remove the target's stroke.
#[test]
fn pasting_from_a_layer_without_a_stroke_removes_the_stroke() {
    let Doc { mut app, stroked, plain, .. } = setup();
    assert!(shape(&app, stroked).stroke.is_some());
    click(&mut app, &[plain], plain, COPY);
    click(&mut app, &[stroked], stroked, PASTE);
    assert_eq!(shape(&app, stroked).stroke, None);
    assert_eq!(shape(&app, stroked).fill, shape(&app, plain).fill);
}

/// Two shape layers selected: the menu only pastes, and one paste changes both in one step. A selection with a
/// pixel layer in it (not measured) is not offered Paste.
#[test]
fn a_selection_of_shape_layers_pastes_on_every_one() {
    let Doc { mut app, stroked, plain, pixel, .. } = setup();
    app.run("shape.create", json!({"kind": "rect", "rect": [10, 80, 30, 30], "fill": "#0000ff", "stroke": {"width": 2}})).unwrap();
    let source = app.session.active().unwrap().active_layer.unwrap();
    click(&mut app, &[source], source, COPY);
    let both = [stroked, plain];
    let m = menu(&mut app, &both, plain);
    assert!(entry(&m, COPY).is_none(), "no Copy for a selection");
    let before = steps(&app);
    click(&mut app, &both, plain, PASTE);
    assert_eq!(steps(&app), before + 1, "one history step");
    for id in both {
        assert_eq!(shape(&app, id).fill, shape(&app, source).fill, "layer {} takes the fill", id.0);
        assert_eq!(shape(&app, id).stroke, shape(&app, source).stroke, "layer {} takes the stroke", id.0);
    }
    let mixed = menu(&mut app, &[stroked, pixel], stroked);
    assert!(entry(&mixed, PASTE).is_none(), "no Paste with a pixel layer selected");
}

/// Without the GUI the commands work through the registry, and refuse what they cannot do without changing
/// the document: nothing copied, a layer that is no shape layer, a locked target.
#[test]
fn the_commands_work_headless_and_refuse_what_they_cannot_do() {
    let Doc { mut app, stroked, plain, pixel, .. } = setup();
    let s = &mut app.session;
    assert!(s.execute(PASTE, json!({"layer": plain.0})).is_err(), "nothing copied yet");
    assert!(s.execute(COPY, json!({"layer": pixel.0})).is_err(), "a pixel layer has no shape attributes");
    s.execute(COPY, json!({"layer": stroked.0})).unwrap();
    let revision = s.active().unwrap().doc.clone();
    assert!(s.execute(PASTE, json!({"layer": pixel.0})).is_err(), "a pixel layer takes none");
    s.execute("layer.select", json!({"layers": [plain.0]})).unwrap();
    s.execute("layer.lockLayers", json!({"all": true})).unwrap();
    let locked = s.active().unwrap().doc.layer(plain).unwrap().clone();
    assert!(!s.is_enabled(PASTE), "Paste is off for a locked layer");
    assert!(s.execute(PASTE, json!({"layer": plain.0})).is_err(), "a locked layer takes none");
    assert_eq!(s.active().unwrap().doc.layer(plain), Some(&locked), "the refusals change nothing");
    assert_eq!(s.active().unwrap().doc.layer(pixel), revision.layer(pixel));
    s.execute("layer.lockLayers", json!({"all": false})).unwrap();
    let out = s.execute(PASTE, json!({"layer": plain.0})).unwrap();
    assert_eq!(out["layers"], json!([plain.0]));
    assert!(out.get("warnings").is_none(), "a colour fill and stroke paste without a warning: {out}");
    assert_eq!(shape(&app, plain).stroke, shape(&app, stroked).stroke);
}

/// A call naming its `layer` pastes on that shape layer whatever else is selected; without `layer` the same
/// selection, which holds a pixel layer, is refused.
#[test]
fn a_named_layer_takes_the_paste_whatever_else_is_selected() {
    let Doc { mut app, stroked, plain, pixel, .. } = setup();
    let s = &mut app.session;
    s.execute(COPY, json!({"layer": stroked.0})).unwrap();
    s.execute("layer.select", json!({"layers": [plain.0, pixel.0]})).unwrap();
    let pixels = s.active().unwrap().doc.layer(pixel).unwrap().clone();
    assert!(s.execute(PASTE, json!({})).is_err(), "the selection holds a pixel layer");
    let out = s.execute(PASTE, json!({"layer": plain.0})).unwrap();
    assert_eq!(out["layers"], json!([plain.0]));
    assert_eq!(shape(&app, plain).stroke, shape(&app, stroked).stroke, "the named layer takes the stroke");
    assert_eq!(app.session.active().unwrap().doc.layer(pixel), Some(&pixels), "the other selected layer stays");
}

/// A copy naming its `layer` copies that shape layer whatever is active or selected, and asking whether it can run
/// checks that layer: a named pixel layer is refused even with a shape layer active.
#[test]
fn a_named_layer_is_copied_whatever_else_is_selected() {
    let Doc { mut app, stroked, plain, pixel, .. } = setup();
    let s = &mut app.session;
    s.execute("layer.select", json!({"layers": [plain.0, pixel.0]})).unwrap();
    assert!(s.is_enabled_with(COPY, &json!({"layer": stroked.0})), "a named shape layer while two layers are selected");
    assert!(s.execute(COPY, json!({})).is_err(), "without `layer` two selected layers are refused");
    s.execute(COPY, json!({"layer": stroked.0})).unwrap();
    s.execute("layer.select", json!({"layers": [plain.0]})).unwrap();
    s.execute(PASTE, json!({})).unwrap();
    assert_eq!(shape(&app, plain).stroke, shape(&app, stroked).stroke, "the named layer's stroke was copied");
    assert!(!app.session.is_enabled_with(COPY, &json!({"layer": pixel.0})), "a named pixel layer while a shape layer is active");
}

/// A pattern fill pasted into another document brings its pattern along, once, so the target refers to the same
/// pattern and not one of its own that shares the name. The result says the pattern is not drawn yet.
#[test]
fn a_paste_into_another_document_brings_the_fills_pattern() {
    let Doc { mut app, stroked, .. } = setup();
    let s = &mut app.session;
    let mut pattern = None;
    s.edit("pattern", |doc, _| {
        let made = photocraft_doc::Pattern::new("Dots", photocraft_raster::Surface::new(doc.pixel_format()), 4, 4);
        let fill = photocraft_doc::Fill::Pattern { name: made.name.clone(), scale: 1.0, id: made.id.clone(), angle: 0.0, link: true, phase: (0.0, 0.0) };
        if let Some(LayerContent::Shape(shape)) = doc.layer_mut(stroked).map(|l| &mut l.content) {
            shape.fill = Some(fill);
        }
        doc.patterns.push(made.clone());
        pattern = Some(made);
        Ok(())
    })
    .unwrap();
    let pattern = pattern.unwrap();
    s.execute(COPY, json!({"layer": stroked.0})).unwrap();
    s.execute("file.new", json!({"width": 100, "height": 100, "background": "white"})).unwrap();
    let target = made(s.execute("shape.create", json!({"kind": "rect", "rect": [10, 10, 40, 40], "fill": "#0000ff"})).unwrap());
    assert!(!s.active().unwrap().doc.patterns.iter().any(|p| p.id == pattern.id), "the new document lacks the pattern");
    for _ in 0..2 {
        let out = s.execute(PASTE, json!({"layer": target.0})).unwrap();
        assert!(out["warnings"].as_array().is_some_and(|w| !w.is_empty()), "a pattern the shape renderer cannot draw is reported: {out}");
    }
    let doc = &s.active().unwrap().doc;
    assert_eq!(doc.patterns.iter().filter(|p| p.id == pattern.id).count(), 1, "the pattern comes along once");
    assert!(matches!(&shape(&app, target).fill, Some(photocraft_doc::Fill::Pattern { id, .. }) if *id == pattern.id));
}

/// Asking whether a paste naming its `layer` can run checks that layer, not the active one: a named unlocked
/// shape layer is on while a pixel layer is active, and a named locked one is off while an unlocked one is.
#[test]
fn the_enabled_query_checks_the_named_layer() {
    let Doc { mut app, stroked, plain, pixel, .. } = setup();
    let s = &mut app.session;
    s.execute(COPY, json!({"layer": stroked.0})).unwrap();
    s.execute("layer.select", json!({"layers": [pixel.0]})).unwrap();
    assert!(s.is_enabled_with(PASTE, &json!({"layer": plain.0})), "an unlocked shape layer named while a pixel layer is active");
    s.execute("layer.select", json!({"layers": [plain.0]})).unwrap();
    s.execute("layer.lockLayers", json!({"all": true})).unwrap();
    s.execute("layer.select", json!({"layers": [stroked.0]})).unwrap();
    assert!(!s.is_enabled_with(PASTE, &json!({"layer": plain.0})), "a locked shape layer named while an unlocked one is active");
    assert!(s.is_enabled(PASTE), "without `layer` the selected, unlocked layer decides");
}

/// Puts a 4 x 4 "Dots" pattern fill on `id` and the pattern into the document; `by_name` stores the fill as a
/// fill made by name does, with no id.
fn give_pattern_fill(app: &mut PhotocraftApp, id: LayerId, by_name: bool) -> photocraft_doc::Pattern {
    let mut pattern = None;
    app.session
        .edit("pattern", |doc, _| {
            let made = photocraft_doc::Pattern::new("Dots", photocraft_raster::Surface::new(doc.pixel_format()), 4, 4);
            let fill_id = if by_name { String::new() } else { made.id.clone() };
            let fill = photocraft_doc::Fill::Pattern { name: made.name.clone(), scale: 1.0, id: fill_id, angle: 0.0, link: true, phase: (0.0, 0.0) };
            if let Some(LayerContent::Shape(shape)) = doc.layer_mut(id).map(|l| &mut l.content) {
                shape.fill = Some(fill);
            }
            doc.patterns.push(made.clone());
            pattern = Some(made);
            Ok(())
        })
        .unwrap();
    pattern.unwrap()
}

fn fill_pattern_id(app: &PhotocraftApp, id: LayerId) -> String {
    match shape(app, id).fill {
        Some(photocraft_doc::Fill::Pattern { id, .. }) => id,
        other => panic!("layer {} has no pattern fill: {other:?}", id.0),
    }
}

/// A pattern fill that refers to its pattern by name only still brings the pattern into another document, and
/// the pasted fill refers to it by id.
#[test]
fn a_pattern_fill_made_by_name_brings_its_pattern() {
    let Doc { mut app, stroked, .. } = setup();
    let pattern = give_pattern_fill(&mut app, stroked, true);
    let s = &mut app.session;
    s.execute(COPY, json!({"layer": stroked.0})).unwrap();
    s.execute("file.new", json!({"width": 100, "height": 100, "background": "white"})).unwrap();
    let target = made(s.execute("shape.create", json!({"kind": "rect", "rect": [10, 10, 40, 40], "fill": "#0000ff"})).unwrap());
    s.execute(PASTE, json!({"layer": target.0})).unwrap();
    assert!(app.session.active().unwrap().doc.patterns.iter().any(|p| p.id == pattern.id), "the pattern comes along");
    assert_eq!(fill_pattern_id(&app, target), pattern.id, "the pasted fill refers to it");
}

/// A document holding another pattern under the copied pattern's id keeps that pattern; the pasted fill refers
/// to the copied pattern, added once under its own id however often it is pasted.
#[test]
fn a_paste_keeps_the_copied_pattern_when_its_id_is_taken() {
    let Doc { mut app, stroked, .. } = setup();
    let pattern = give_pattern_fill(&mut app, stroked, false);
    let s = &mut app.session;
    s.execute(COPY, json!({"layer": stroked.0})).unwrap();
    s.execute("file.new", json!({"width": 100, "height": 100, "background": "white"})).unwrap();
    let other = photocraft_doc::Pattern {
        id: pattern.id.clone(),
        ..photocraft_doc::Pattern::new("Dots", photocraft_raster::Surface::new(s.active().unwrap().doc.pixel_format()), 8, 8)
    };
    assert_ne!(other, pattern);
    s.edit("pattern", |doc, _| {
        doc.patterns.push(other.clone());
        Ok(())
    })
    .unwrap();
    let target = made(s.execute("shape.create", json!({"kind": "rect", "rect": [10, 10, 40, 40], "fill": "#0000ff"})).unwrap());
    for _ in 0..2 {
        s.execute(PASTE, json!({"layer": target.0})).unwrap();
    }
    let doc = &app.session.active().unwrap().doc;
    assert!(doc.patterns.contains(&other), "the document's own pattern stays as it was");
    let used = fill_pattern_id(&app, target);
    let found = doc.patterns.iter().find(|p| p.id == used).expect("the pasted fill finds its pattern");
    assert_eq!(found.surface, pattern.surface, "it is the copied pattern");
    assert_eq!((found.width, found.height), (pattern.width, pattern.height), "with the copied size");
    assert_eq!(doc.patterns.len(), 2, "the copy is added once");
}
