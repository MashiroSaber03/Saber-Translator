use photocraft_geom::Rect;
use serde_json::json;

fn eraser_stroke(command: &str, block: bool, amount: f32, pulled_string: bool) -> Result<(Vec<f32>, f32), String> {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 120, "height": 72, "background": "transparent"})).map_err(|e| e.to_string())?;
    s.execute("edit.fill", json!({"color": "#0000ff"})).map_err(|e| e.to_string())?;
    let surface = crate::active_layer_of(&s)?.surface().ok_or("missing raster layer")?;
    assert_eq!(surface.rgba(96, 32)[3], 1.0, "the release point starts opaque");
    s.execute("tools.setBrush", json!({"brush": {"smoothing": {"enabled": true, "amount": amount, "pulledString": pulled_string}}}))
        .map_err(|e| e.to_string())?;
    let saved = s.tools.brush.smoothing.clone();
    assert_eq!((saved.enabled, saved.amount, saved.pulled_string), (true, amount, pulled_string));
    let mut stroke = json!({
        "erase": true,
        "zoom": 1,
        "size": 13,
        "points": [[20, 20], [32, 48], [44, 20], [56, 48], [68, 20], [80, 48], [96, 32]]
    });
    if block {
        stroke["block"] = json!(true);
    }
    s.execute(command, stroke).map_err(|e| e.to_string())?;
    assert_eq!(s.tools.brush.smoothing, saved, "the stroke leaves the tool's smoothing options unchanged");
    let surface = crate::active_layer_of(&s)?.surface().ok_or("missing raster layer")?;
    Ok((surface.read_region(Rect::new(0, 0, 120, 72)), surface.rgba(96, 32)[3]))
}

#[test]
fn block_eraser_reaches_release_with_any_smoothing_setting() -> Result<(), String> {
    let (unsmoothed, end_alpha) = eraser_stroke("paint.pencil", true, 0.0, false)?;
    assert_eq!(end_alpha, 0.0, "the block covers the release point");
    for amount in [0.0, 0.5, 1.0] {
        for pulled_string in [false, true] {
            let (pixels, end_alpha) = eraser_stroke("paint.pencil", true, amount, pulled_string)?;
            assert_eq!(end_alpha, 0.0, "the block reaches release at {amount}, pulled string {pulled_string}");
            assert!(pixels == unsmoothed, "the block footprint stays the same at {amount}, pulled string {pulled_string}");
        }
    }
    Ok(())
}

#[test]
fn brush_and_pencil_erasers_still_apply_smoothing() -> Result<(), String> {
    for command in ["paint.stroke", "paint.pencil"] {
        let (_, unsmoothed_end) = eraser_stroke(command, false, 0.0, false)?;
        let (_, smoothed_end) = eraser_stroke(command, false, 1.0, true)?;
        assert!(smoothed_end > unsmoothed_end, "{command} must still let pulled-string smoothing lag the pointer");
    }
    Ok(())
}
