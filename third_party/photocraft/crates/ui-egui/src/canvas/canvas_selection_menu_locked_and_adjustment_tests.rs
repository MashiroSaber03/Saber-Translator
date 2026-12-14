//! #20560, #20831: the marquee and lasso selection menus keep Stroke on a Levels adjustment layer
//! (its mask the target), as measured in #19571, and the engine runs what the menu offers. A pixel
//! layer locked on its own gets no Content-Aware Fill row, and no fill from any output.

use photocraft_doc::LayerId;
use serde_json::json;

use super::count_tests::right_click;
use super::{MenuKind, Tool, choose, entry_enabled};
use crate::PhotocraftApp;

/// The measured document: a white Background and a "Pixels" layer with a black rectangle.
fn document() -> (Box<PhotocraftApp>, LayerId) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 80, "height": 60, "background": "white"})).unwrap();
    app.run("layer.new.layer", json!({"name": "Pixels"})).unwrap();
    let pixels = app.session.active().unwrap().active_layer.unwrap();
    app.run("select.rect", json!({"x": 10, "y": 10, "width": 20, "height": 15})).unwrap();
    app.run("edit.fill", json!({"contents": "black"})).unwrap();
    app.run("select.deselect", json!({})).unwrap();
    (app, pixels)
}

/// Selects a rectangle overlapping the black one and right-clicks it with `tool`.
fn open_menu(app: &mut PhotocraftApp, tool: Tool) {
    app.run("select.rect", json!({"x": 15, "y": 15, "width": 30, "height": 25})).unwrap();
    app.ui.tool = tool;
    app.sync_views();
    right_click(app, 20.0, 20.0);
    let menu = app.ui.canvas_tool_menu.as_ref().expect("the secondary click opened a tool menu");
    assert_eq!((menu.tool, &menu.kind, menu.has_selection), (tool, &MenuKind::Tool, true));
}

fn offered(app: &PhotocraftApp, command: &str) -> bool {
    entry_enabled(app, app.ui.canvas_tool_menu.as_ref().expect("the menu is open"), command)
}

/// The pixels of `layer` (its mask with `mask`) over the canvas.
fn read(app: &PhotocraftApp, layer: LayerId, mask: bool) -> Vec<[f32; 4]> {
    let doc = &app.session.active().unwrap().doc;
    let l = doc.layer(layer).unwrap();
    let surface = if mask { &l.mask.as_ref().expect("the layer has a mask").surface } else { l.surface().expect("a pixel layer") };
    let mut px = vec![[0.0f32; 4]; (doc.bounds().width() * doc.bounds().height()) as usize];
    surface.read_rgba_into(doc.bounds(), &mut px);
    px
}

/// #20831: a layer locked on its own (Lock All or lock pixels) takes no Content-Aware Fill at all.
/// The selection menu row and the Edit menu item are greyed, and every output — Current Layer, New
/// Layer and Duplicate Layer — is refused, adding no layer and leaving the pixels as they were, as
/// the reference application refuses all three.
#[test]
fn a_locked_pixel_layer_gets_no_content_aware_fill() {
    for lock in ["all", "pixels"] {
        for tool in [Tool::RectMarquee, Tool::Lasso] {
            let (mut app, _) = document();
            app.run("layer.lockLayers", json!({lock: true})).unwrap();
            open_menu(&mut app, tool);
            assert!(!offered(&app, "edit.contentAwareFill"), "{lock} {tool:?}: Content-Aware Fill is greyed");
            assert!(!offered(&app, "edit.deleteAndFillSelection"), "{lock} {tool:?}: Delete and Fill Selection fills in place, so stays greyed");
            assert!(!crate::menus::is_enabled(&app, "edit.contentAwareFill"), "{lock} {tool:?}: the Edit menu item is greyed");

            // Choosing the greyed row opens no workspace.
            let ctx = app.ctx().clone();
            choose(&mut app, &ctx, "edit.contentAwareFill");
            assert!(app.caf.is_none(), "{lock} {tool:?}: the workspace stays closed");
        }
        // What automation gets: every output is refused, and the locked layer keeps its pixels.
        let (mut app, pixels) = document();
        app.run("layer.lockLayers", json!({lock: true})).unwrap();
        app.run("select.rect", json!({"x": 15, "y": 15, "width": 30, "height": 25})).unwrap();
        let before = read(&app, pixels, false);
        let layers = app.session.active().unwrap().doc.walk().len();
        let steps = app.session.active().unwrap().history.past_len();
        for output in ["current", "new", "duplicate"] {
            let refusal = app.run("edit.contentAwareFill", json!({"output": output})).unwrap_err();
            assert!(refusal.contains("locked"), "{lock} {output}: {refusal}");
            assert!(app.ui.status_error && app.ui.status.contains("locked"), "{lock} {output}: the status explains: {}", app.ui.status);
        }
        assert_eq!(app.session.active().unwrap().doc.walk().len(), layers, "{lock}: no layer is added");
        assert_eq!(read(&app, pixels, false), before, "{lock}: the locked layer is unchanged");
        assert_eq!(app.session.active().unwrap().history.past_len(), steps, "{lock}: a refused fill adds no step");
    }
}

#[test]
fn a_layer_locked_by_its_group_gets_no_new_layer_inside_the_group() {
    for lock in ["all", "pixels"] {
        let (mut app, pixels) = document();
        app.run("layer.groupLayers", json!({"name": "G"})).unwrap();
        app.run("layer.lockLayers", json!({lock: true})).unwrap();
        app.run("layer.select", json!({"layer": pixels.0})).unwrap();
        app.run("select.rect", json!({"x": 15, "y": 15, "width": 30, "height": 25})).unwrap();
        let before = read(&app, pixels, false);
        let layers = app.session.active().unwrap().doc.walk().len();
        let refusal = app.run("edit.contentAwareFill", json!({"output": "new"})).unwrap_err();
        assert!(refusal.contains("group is locked"), "{lock}: {refusal}");
        assert!(app.ui.status_error && app.ui.status.contains("group is locked"), "{lock}: the status explains: {}", app.ui.status);
        assert_eq!(app.session.active().unwrap().doc.walk().len(), layers, "{lock}: no layer is added to the locked group");
        assert_eq!(read(&app, pixels, false), before, "{lock}: and the layer is unchanged");
    }
}

#[test]
fn a_levels_layer_offers_stroke_which_strokes_its_mask_as_fill_fills_it() {
    for tool in [Tool::RectMarquee, Tool::Lasso] {
        let (mut app, _) = document();
        app.run("layer.newAdjustmentLayer.levels", json!({})).unwrap();
        open_menu(&mut app, tool);
        assert!(app.layer_mask_targeted(), "the Levels layer's mask is the target");
        for command in ["edit.fill", "edit.stroke"] {
            assert!(offered(&app, command), "{tool:?}: {command} is offered");
        }

        let ctx = app.ctx().clone();
        choose(&mut app, &ctx, "edit.stroke");
        assert!(app.dialog_open(), "{tool:?}: choosing Stroke… opens its dialog");
    }
    // What the dialog's OK runs, with the mask targeted as the menu found it.
    let (mut app, _) = document();
    app.run("layer.newAdjustmentLayer.levels", json!({})).unwrap();
    let levels = app.session.active().unwrap().active_layer.unwrap();
    app.run("select.rect", json!({"x": 15, "y": 15, "width": 30, "height": 25})).unwrap();
    let before = read(&app, levels, true);
    app.run("edit.stroke", json!({"width": 2, "color": "#000000", "location": "inside"})).unwrap();
    let stroked = read(&app, levels, true);
    assert_ne!(stroked, before, "Stroke edits the mask");
    app.run("edit.fill", json!({"contents": "black"})).unwrap();
    assert_ne!(read(&app, levels, true), stroked, "and Fill edits the same mask");
}
