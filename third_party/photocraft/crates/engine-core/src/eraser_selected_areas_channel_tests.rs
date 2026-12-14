use photocraft_paint::{BrushSettings, StrokePoint, render_stroke};
use serde_json::json;

use super::{target_of, target_surface};

#[test]
fn eraser_selected_areas_channel_loads_the_inverse_displayed_strength() -> crate::Result<()> {
    // The channel stores the background gray it shows; Selected Areas loads its black (#17641).
    for (indicates, first, second) in [("selected", 1.0, 0.0), ("masked", 0.0, 1.0)] {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 80, "height": 60, "depth": 8}))?;
        s.execute("channel.new", json!({"name": "Alpha 1"}))?;
        s.execute("channel.options", json!({"channel": "Alpha 1", "indicates": indicates}))?;
        let params = json!({"target": {"channel": 0}});
        for (gray, x) in [(0.0, 20), (1.0, 40)] {
            s.tools.background = [gray, gray, gray, 1.0];
            let b = BrushSettings { erase: true, size: 13.0, hardness: 1.0, opacity: 1.0, flow: 1.0, ..BrushSettings::default() };
            let brush = target_of(&params).erase_with_background(&s, b);
            let points = [StrokePoint::without_pressure(f64::from(x) + 0.5, 20.5)];
            s.edit("Eraser", |doc, _| {
                let (surface, lock) = target_surface(doc, None, &params)?;
                render_stroke(surface, &brush, &points, None, lock, 1.0);
                Ok(())
            })?;
        }

        s.execute("select.loadSelection", json!({"channel": "Alpha 1"}))?;
        let doc = &s.active().ok_or(crate::EngineError::NoDocument)?.doc;
        let selection = doc.selection.as_ref().ok_or_else(|| crate::EngineError::Other("the painted alpha did not load".into()))?;
        assert_eq!(selection.sample_channel(20, 20, 0), first, "black in {indicates}");
        assert_eq!(selection.sample_channel(40, 20, 0), second, "white in {indicates}");
        assert_eq!(selection.sample_channel(60, 20, 0), 0.0, "untouched in {indicates}");
    }
    Ok(())
}
