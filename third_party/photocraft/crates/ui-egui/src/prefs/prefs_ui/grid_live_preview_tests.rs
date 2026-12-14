//! #18991 through the Preferences dialog and memoized document canvas.

use egui::{Color32, Shape, vec2};
use egui_kittest::Harness;
use photocraft_engine::prefs::{LineStyle, Unit};

use super::*;

const PAGE: &str = "guidesGridAndSlices";
const GRID: [u8; 3] = [0x39, 0xaf, 0x42];
const GUIDE: [u8; 3] = [0xbc, 0x25, 0x4d];
const SLICE: [u8; 3] = [0x52, 0x6f, 0xce];
const DRAFT_GRID: [u8; 3] = [0xee, 0x54, 0x33];
const DRAFT_GUIDE: [u8; 3] = [0x5a, 0x92, 0x20];
const DRAFT_SLICE: [u8; 3] = [0xd9, 0x87, 0x3d];

fn hex([r, g, b]: [u8; 3]) -> String {
    format!("#{r:02x}{g:02x}{b:02x}")
}

fn shapes<'a>(h: &'a Harness<'static, Box<PhotocraftApp>>) -> impl Iterator<Item = &'a Shape> {
    fn collect<'a>(shape: &'a Shape, out: &mut Vec<&'a Shape>) {
        match shape {
            Shape::Vec(shapes) => shapes.iter().for_each(|shape| collect(shape, out)),
            Shape::PaintChunk(shapes) => shapes.iter().for_each(|shape| collect(&shape.shape, out)),
            _ => out.push(shape),
        }
    }
    let mut out = Vec::new();
    h.output().shapes.iter().for_each(|shape| collect(&shape.shape, &mut out));
    out.into_iter()
}

fn marks(h: &Harness<'static, Box<PhotocraftApp>>, rgb: [u8; 3]) -> usize {
    let [r, g, b] = rgb;
    let color = Color32::from_rgb(r, g, b);
    shapes(h)
        .filter(|shape| match shape {
            Shape::LineSegment { stroke, .. } => stroke.color == color,
            Shape::Path(path) => path.stroke.color == egui::epaint::ColorMode::Solid(color),
            Shape::Mesh(mesh) => mesh.vertices.iter().any(|v| v.color == color),
            _ => false,
        })
        .count()
}

fn badge(h: &Harness<'static, Box<PhotocraftApp>>, number: &str) -> bool {
    shapes(h).any(|shape| matches!(shape, Shape::Text(text) if text.galley.text() == number))
}

#[test]
fn open_preferences_redraws_grid_and_slices_until_cancel_or_ok() {
    let mut h = Harness::builder().with_size(vec2(1440.0, 900.0)).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), Default::default());
        app.session.edit_prefs(|prefs| {
            let overlay = &mut prefs.guides_grid_and_slices;
            overlay.grid_color = hex(GRID);
            overlay.guide_color = hex(GUIDE);
            overlay.slice_color = hex(SLICE);
            overlay.grid_unit = Unit::Pixels;
            overlay.gridline_every = 80.0;
            overlay.subdivisions = 1;
            overlay.grid_style = LineStyle::Lines;
            overlay.guide_style = LineStyle::Lines;
            overlay.show_slice_numbers = true;
        });
        app.run("file.new", json!({"width": 400, "height": 300, "resolution": 72})).unwrap();
        app.run("view.newGuide", json!({"orientation": "vertical", "position": 150})).unwrap();
        app.run("slice.new", json!({"rect": [60, 60, 80, 80]})).unwrap();
        app.ui.extras.grid = true;
        app.ui.extras.guides = true;
        app.ui.view.extras = true;
        app.ui.view.show.canvas_guides = true;
        app.ui.view.show.slices = true;
        app
    });
    h.run_steps(5);
    let slice_number = {
        let doc = &h.state().session.active().unwrap().doc;
        let resolved = photocraft_doc::slices::resolve(doc);
        let stored = resolved.iter().find(|slice| slice.id.is_some()).unwrap();
        format!("{:02}", stored.number)
    };
    let old_grid = marks(&h, GRID);
    assert!(old_grid > 0 && marks(&h, GUIDE) > 0 && marks(&h, SLICE) > 0 && badge(&h, &slice_number));

    open_preferences(h.state_mut(), PAGE);
    h.run_steps(2);
    let on = |app: &mut PhotocraftApp| {
        let prefs = app.framework.dialogs.get_mut::<PrefsDialog>().unwrap();
        let draft = prefs.doc.as_mut().unwrap().draft_mut();
        draft.set("guidesGridAndSlices.gridColor", &hex(DRAFT_GRID));
        draft.set("guidesGridAndSlices.gridStyle", &LineStyle::Dashed);
        draft.set("guidesGridAndSlices.gridlineEvery", &1.0);
        draft.set("guidesGridAndSlices.gridUnit", &Unit::Centimeters);
        draft.set("guidesGridAndSlices.subdivisions", &2);
        draft.set("guidesGridAndSlices.sliceColor", &hex(DRAFT_SLICE));
        draft.set("guidesGridAndSlices.showSliceNumbers", &false);
        draft.set("guidesGridAndSlices.guideColor", &hex(DRAFT_GUIDE));
    };
    on(h.state_mut());
    h.run_steps(3);
    let draft_grid = marks(&h, DRAFT_GRID);
    assert!(draft_grid > old_grid, "closer dashed grid should draw more marks, observed {draft_grid} draft and {old_grid} saved");
    assert_eq!(marks(&h, GRID), 0);
    assert_eq!(marks(&h, SLICE), 0);
    assert!(marks(&h, DRAFT_SLICE) > 0, "the slice outline uses the draft colour");
    assert!(!badge(&h, &slice_number), "the draft hides the badge");
    assert!(marks(&h, GUIDE) > 0 && marks(&h, DRAFT_GUIDE) == 0, "the guide uses its saved colour");
    assert_eq!(h.state().session.prefs().guides_grid_and_slices.grid_color, hex(GRID));

    let dialog = dialog_id("photocraft.preferences");
    crate::dialogs::testing::cancel(h.state_mut(), dialog).unwrap();
    h.run_steps(3);
    assert_eq!(marks(&h, GRID), old_grid);
    assert!(marks(&h, SLICE) > 0 && badge(&h, &slice_number), "Cancel restores the slice outline and badge");

    open_preferences(h.state_mut(), PAGE);
    on(h.state_mut());
    crate::dialogs::testing::confirm(h.state_mut(), dialog).unwrap();
    h.run_steps(3);
    assert!(marks(&h, DRAFT_GRID) > 0 && marks(&h, DRAFT_SLICE) > 0 && !badge(&h, &slice_number));
    assert!(marks(&h, DRAFT_GUIDE) > 0, "OK applies the guide colour");
}
