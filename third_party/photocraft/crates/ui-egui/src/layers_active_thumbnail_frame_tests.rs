//! The active layer's thumbnail in the Layers panel: one thin line all round it, a small gap outside its border, in
//! place of four corner marks; a frame layer's goes round its frame cell (#20347).

use craft::layers::ui::tree::LayerPart;
use egui::epaint::{RectShape, Shape};
use egui::{Color32, Rect};
use photocraft_engine::Session;
use serde_json::json;

use crate::layers_panel_nodes::{H, harness, row, thumb};

/// 400 x 300 with "Lower" and "Upper" (active), each a black square on transparency.
fn two_layers() -> Session {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 400, "height": 300})).unwrap();
    for (name, x) in [("Lower", 40), ("Upper", 200)] {
        s.execute("layer.new.layer", json!({"name": name})).unwrap();
        s.execute("select.rect", json!({"x": x, "y": 40, "width": 100, "height": 100})).unwrap();
        s.execute("edit.fill", json!({"contents": "black"})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();
    }
    s
}

/// The painted rects, nested ones too, in paint order.
fn rects(h: &H) -> Vec<RectShape> {
    fn walk(shape: &Shape, out: &mut Vec<RectShape>) {
        match shape {
            Shape::Vec(shapes) => shapes.iter().for_each(|shape| walk(shape, out)),
            Shape::PaintChunk(shapes) => shapes.iter().for_each(|clipped| walk(&clipped.shape, out)),
            Shape::Rect(rect) => out.push(rect.clone()),
            _ => {}
        }
    }
    let mut out = Vec::new();
    h.output().shapes.iter().for_each(|clipped| walk(&clipped.shape, &mut out));
    out
}

/// The unfilled outlines that enclose `thumb` with a gap all round, close to it: a target line, not the thumbnail's own
/// border or the row's outline.
fn rings(h: &H, thumb: Rect) -> Vec<RectShape> {
    let near = thumb.expand(8.0);
    rects(h)
        .into_iter()
        .filter(|r| r.stroke.width > 0.0 && r.fill == Color32::TRANSPARENT && near.contains_rect(r.rect) && r.rect.shrink(1.5).contains_rect(thumb))
        .collect()
}

#[test]
fn only_the_active_layer_s_thumbnail_has_a_thin_line_all_round_clear_of_its_border() {
    let h = harness(two_layers());
    let active = thumb(&h, "Upper", LayerPart::Pixels);
    let ring = rings(&h, active);
    assert_eq!(ring.len(), 1, "one line goes round the active layer's thumbnail {active:?}");
    let ring = &ring[0];
    assert!(ring.stroke.width <= 1.5, "the line is thin: {}", ring.stroke.width);
    let gap = (ring.rect.width() - active.width()) / 2.0 - ring.stroke.width;
    assert!(gap >= 1.0, "a gap stays between the thumbnail's border and the line: {gap}");
    assert!(rings(&h, thumb(&h, "Lower", LayerPart::Pixels)).is_empty(), "another layer's thumbnail has none");
}

#[test]
fn a_frame_layer_s_line_goes_round_its_frame_cell() {
    let mut s = two_layers();
    s.execute("layer.new.frame", json!({"x": 20, "y": 20, "width": 120, "height": 90, "name": "Frame"})).unwrap();
    let h = harness(s);
    let name = h.state().session.active().and_then(|st| st.active_layer.map(|id| st.doc.layer(id).unwrap().name.clone())).unwrap();
    let cell = thumb(&h, &name, LayerPart::FrameShape);
    assert_eq!(rings(&h, cell).len(), 1, "the line goes round the frame cell {cell:?}");
    let content = thumb(&h, &name, LayerPart::FrameContent);
    assert!(rings(&h, content).is_empty() && rings(&h, cell.union(content)).is_empty(), "and round the frame cell alone");
}

/// The WCAG contrast ratio of two opaque colours.
fn contrast(a: Color32, b: Color32) -> f32 {
    let luminance = |c: Color32| {
        let lin = |v: u8| photocraft_color::convert::srgb_to_linear(f32::from(v) / 255.0);
        0.2126 * lin(c.r()) + 0.7152 * lin(c.g()) + 0.0722 * lin(c.b())
    };
    let (x, y) = (luminance(a), luminance(b));
    (x.max(y) + 0.05) / (x.min(y) + 0.05)
}

#[test]
fn the_line_reads_against_the_highlighted_row_in_every_theme() {
    let mut h = harness(two_layers());
    for theme in crate::theme::AppTheme::all() {
        crate::theme::apply(&h.ctx, &theme);
        h.run_steps(4);
        let active = thumb(&h, "Upper", LayerPart::Pixels);
        let line = rings(&h, active).first().map(|r| r.stroke.color).unwrap_or_else(|| panic!("{}: no line", theme.id().as_str()));
        // The row's highlight: the last opaque fill painted under the row before the line.
        let at = row(&h, "Upper");
        let backdrop = rects(&h)
            .into_iter()
            .rev()
            .find(|r| r.fill.a() == 255 && r.rect.contains_rect(active) && at.expand(2.0).contains_rect(r.rect.shrink(1.0)))
            .map(|r| r.fill)
            .unwrap_or_else(|| panic!("{}: no row fill under the thumbnail", theme.id().as_str()));
        let ratio = contrast(line, backdrop);
        assert!(ratio >= 3.0, "{}: line {line:?} on row {backdrop:?} reads at {ratio:.2}:1", theme.id().as_str());
    }
}
