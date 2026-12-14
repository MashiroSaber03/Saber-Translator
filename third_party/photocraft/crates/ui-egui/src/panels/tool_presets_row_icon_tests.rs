use egui::{Rect, Shape, TextureId};
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_engine::presets::{PresetsExt, tools::ToolPreset};
use serde_json::json;

use crate::input::shortcut_dispatch::tests::app_harness;
use crate::{PhotocraftApp, Services};

/// An icon: its texture and the region of it the mesh samples. Icons share packed atlas pages, so the texture alone
/// doesn't tell two icons apart.
type Glyph = (TextureId, [u32; 4]);

fn icon_texture(shape: &Shape, row: Rect) -> Option<Glyph> {
    match shape {
        Shape::Vec(shapes) => shapes.iter().find_map(|shape| icon_texture(shape, row)),
        Shape::PaintChunk(shapes) => shapes.iter().find_map(|shape| icon_texture(&shape.shape, row)),
        Shape::Mesh(mesh) if mesh.texture_id != TextureId::default() && row.contains(mesh.calc_bounds().center()) => {
            let uv = mesh.vertices.iter().fold(Rect::NOTHING, |r, v| r.union(Rect::from_min_max(v.uv, v.uv)));
            Some((mesh.texture_id, [uv.min.x, uv.min.y, uv.max.x, uv.max.y].map(f32::to_bits)))
        }
        _ => None,
    }
}

#[test]
fn tool_preset_rows_paint_distinct_tool_glyphs_and_a_fallback() {
    let names = ["Test crop preset", "Test brush preset", "Test unknown preset"];
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
    app.run("file.new", json!({"width": 64, "height": 48})).unwrap();
    app.session.presets_mut().tool_presets = names
        .into_iter()
        .zip(["crop", "brush", "unrecognised-test-tool"])
        .map(|(name, tool)| ToolPreset { name: name.into(), tool: tool.into(), options: json!({}) })
        .collect();
    let mut h = app_harness(app);
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, "window.panel.toolPresets", json!({})).unwrap();
    crate::menus::invoke(h.state_mut(), &ctx, "window.panel.window", json!({"panel": "toolPresets", "native": false})).unwrap();
    h.run_steps(6);
    h.get_by_role_and_label(egui::accesskit::Role::CheckBox, "Current Tool Only").click();
    h.run_steps(4);

    let textures = names.map(|name| {
        let row = h.query_by_label_contains(name).expect("the preset is exposed as a row in the panel");
        h.output().shapes.iter().find_map(|shape| icon_texture(&shape.shape, row.rect())).unwrap_or_else(|| panic!("{name} draws an icon in its row"))
    });
    assert_ne!(textures[0], textures[1], "different tools draw different icons");
    assert_ne!(textures[0], textures[2], "the unknown tool uses the fallback icon");
    assert_ne!(textures[1], textures[2], "the unknown tool uses the fallback icon");
    for (name, tool) in [(names[0], "Crop Tool"), (names[1], "Brush Tool")] {
        let label = h.query_by_label_contains(name).unwrap().accesskit_node().label().unwrap();
        assert!(label.starts_with(name) && label.contains(tool), "the row announces its preset name and tool: {label}");
    }
}
