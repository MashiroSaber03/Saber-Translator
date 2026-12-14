//! Layer geometry for snapping (View › Snap To › Layers and the Move tool's box).
//!
//! The snap targets and the snapping itself are the framework's (`SnapTargets`); this module
//! gives the app the layer bounds they are built from.

use photocraft_doc::text::{Orientation, TextShape};
use photocraft_doc::{Document, LayerContent, LayerId};
use photocraft_geom::Point;

/// Bounds of a layer for snapping: what Free Transform would show (`None` for empty layers,
/// groups and maskless adjustment layers).
pub fn layer_rect(doc: &Document, id: LayerId) -> Option<[f64; 4]> {
    rect_of(doc, doc.layer(id)?)
}

fn rect_of(doc: &Document, l: &photocraft_doc::Layer) -> Option<[f64; 4]> {
    snappable(l).then(|| crate::transform_cmds::transform_bounds(doc, l)).and_then(to_rect)
}

/// Bounds of a layer as a Snap To Layers target: all of its content, whatever the selection
/// holds of it (#6290: clipped to the selection, every layer's edges and centre were the
/// selection's, so a moved selection snapped back to where it started). An artboard is a group
/// whose edges and centre are the board's own.
pub fn target_rect_of(doc: &Document, l: &photocraft_doc::Layer) -> Option<[f64; 4]> {
    if let Some(a) = l.artboard() {
        return to_rect(a.rect);
    }
    snappable(l).then(|| crate::transform_cmds::whole_layer_bounds(doc, l)).and_then(to_rect)
}

/// Unrounded glyph bounds and the first baseline origin of upright horizontal point type.
pub struct PointTypeGuides {
    pub glyphs: [f64; 4],
    pub origin: [f64; 2],
}

/// Read axis-aligned point text from the shared layout without waiting for its initial font scan.
pub fn point_type_guides(doc: &Document, layer: &photocraft_doc::Layer) -> Option<PointTypeGuides> {
    let LayerContent::Text(text) = &layer.content else { return None };
    let [a, b, c, d, _, _] = text.transform.m;
    if text.shape != TextShape::Point || text.orientation != Orientation::Horizontal || text.warp.is_some() || b != 0.0 || c != 0.0 || a == 0.0 || d == 0.0 {
        return None;
    }
    let engine = photocraft_text::try_shared()?;
    let mut layout = engine.lock().unwrap_or_else(std::sync::PoisonError::into_inner).layout(text, doc.resolution_dpi);
    let baseline = f64::from(layout.lines.first()?.baseline);
    layout.decorations.clear();
    let [x0, y0, x1, y1] = photocraft_text::render::ink_bounds(&layout)?;
    let first = text.transform.apply(Point::new(x0, y0));
    let last = text.transform.apply(Point::new(x1, y1));
    let origin = text.transform.apply(Point::new(0.0, baseline));
    let glyphs = [first.x.min(last.x), first.y.min(last.y), first.x.max(last.x), first.y.max(last.y)];
    let origin = [origin.x, origin.y];
    (glyphs.into_iter().chain(origin).all(f64::is_finite) && glyphs[0] < glyphs[2] && glyphs[1] < glyphs[3]).then_some(PointTypeGuides { glyphs, origin })
}

fn snappable(l: &photocraft_doc::Layer) -> bool {
    !(l.is_group() || (matches!(l.content, LayerContent::Adjustment(_)) && l.mask.is_none()))
}

fn to_rect(b: photocraft_geom::Rect) -> Option<[f64; 4]> {
    (!b.is_empty()).then_some([b.x0 as f64, b.y0 as f64, b.x1 as f64, b.y1 as f64])
}

/// Union of rectangles (`None` when empty).
pub fn union(rects: impl IntoIterator<Item = [f64; 4]>) -> Option<[f64; 4]> {
    rects.into_iter().reduce(|a, b| [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])])
}
