//! #17795, #19046: the Quick Mask button paints and describes the current document's mask state.

use egui::accesskit::{Role, Toggled};
use egui::{Rect, Shape, TextureId};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use super::{PhotocraftApp, QUICK_MASK};
use crate::input::shortcut_dispatch::tests::app_harness;

const LABEL: &str = "Edit in Quick Mask Mode";
const MASKED: &str = "Color marks masked areas";
const SELECTED: &str = "Color marks selected areas";

/// An icon: its texture and the region of it the mesh samples. Icons share packed atlas pages, so the texture alone
/// doesn't tell two icons apart.
type Glyph = (TextureId, [u32; 4]);

fn glyph_of(mesh: &egui::Mesh) -> Glyph {
    let uv = mesh.vertices.iter().fold(Rect::NOTHING, |r, v| r.union(Rect::from_min_max(v.uv, v.uv)));
    (mesh.texture_id, [uv.min.x, uv.min.y, uv.max.x, uv.max.y].map(f32::to_bits))
}

fn icon_texture(shape: &Shape, button: Rect, found: &mut Vec<(f32, Glyph)>) {
    match shape {
        Shape::Vec(shapes) => shapes.iter().for_each(|shape| icon_texture(shape, button, found)),
        Shape::PaintChunk(shapes) => shapes.iter().for_each(|shape| icon_texture(&shape.shape, button, found)),
        Shape::Mesh(mesh) if mesh.texture_id != TextureId::default() && button.contains_rect(mesh.calc_bounds()) => {
            found.push((mesh.calc_bounds().center().distance(button.center()), glyph_of(mesh)));
        }
        _ => {}
    }
}

/// Read the glyph that was actually painted inside the accessible button's bounds: a mesh fully inside the button, the
/// nearest one when several are, so a neighbour's glyph painted over the button's edge is not mistaken for its icon.
/// (The rail's "Edit Toolbar…" row and the footer's buttons can share rect space in a short panel, so the lookup never
/// trusts a glyph that only overlaps the button; the footer rects at a normal panel size are pinned by
/// `toolbar_add_image_slot_tests::the_footer_buttons_keep_their_own_rects_beside_the_rail`.)
fn glyph(h: &Harness<'_, Box<PhotocraftApp>>, pressed: Toggled, description: Option<&str>) -> Glyph {
    let button = h.get_by_role_and_label(Role::Button, LABEL);
    assert_eq!(button.accesskit_node().toggled(), Some(pressed));
    assert_eq!(button.accesskit_node().description().as_deref(), description);
    let mut found = Vec::new();
    for shape in &h.output().shapes {
        icon_texture(&shape.shape, button.rect(), &mut found);
    }
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
    found.into_iter().next().map(|(_, texture)| texture).expect("Quick Mask button paints a glyph")
}

#[test]
fn the_quick_mask_glyph_tracks_color_indicates_and_the_active_document() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    for name in ["First", "Second"] {
        app.run("file.new", json!({"width": 64, "height": 64, "name": name})).unwrap();
    }
    assert!(app.session.set_active(0));
    let mut h = app_harness(app);

    let off = glyph(&h, Toggled::False, None);
    h.state_mut().run(QUICK_MASK, json!({"on": true})).unwrap();
    h.run_steps(3);
    let masked = glyph(&h, Toggled::True, Some(MASKED));
    assert_ne!(masked, off);

    // The options command changes the indicator without toggling the mask or touching the toolbar.
    h.state_mut().run("channel.options", json!({"channel": "quickMask", "indicates": "selected"})).unwrap();
    h.run_steps(3);
    let selected = glyph(&h, Toggled::True, Some(SELECTED));
    assert_ne!(selected, off);
    assert_ne!(selected, masked);

    // The session now defaults to Selected Areas. The second document is still off until it enters Quick Mask.
    assert!(h.state_mut().session.set_active(1));
    h.run_steps(3);
    assert_eq!(glyph(&h, Toggled::False, None), off);
    h.state_mut().run(QUICK_MASK, json!({"on": true})).unwrap();
    h.state_mut().run("channel.options", json!({"channel": "quickMask", "indicates": "masked"})).unwrap();
    h.run_steps(3);
    assert_eq!(glyph(&h, Toggled::True, Some(MASKED)), masked);

    // The session default changed again, but the first document still marks Selected Areas.
    assert!(h.state_mut().session.set_active(0));
    h.run_steps(3);
    assert_eq!(glyph(&h, Toggled::True, Some(SELECTED)), selected);

    h.get_by_role_and_label(Role::Button, LABEL).click();
    h.run_steps(3);
    assert_eq!(glyph(&h, Toggled::False, None), off);
}
