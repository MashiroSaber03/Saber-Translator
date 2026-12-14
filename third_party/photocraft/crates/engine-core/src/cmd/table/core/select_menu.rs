use crate::cmd::{CommandSpec, Rect, Surface, TILE_SIZE, Value, bad, has_doc, has_selection, int_i32, selection_cmds};

/// Select menu: All, Deselect, Inverse and rectangular selections.
pub fn specs() -> Vec<CommandSpec> {
    vec![
        // Select
        cmd!("select.all", "All", ["Select"], Some("Cmd+A"), "{}", has_doc, |s, _| {
            // With the active layer on an artboard (the board itself or a layer inside it), Select
            // All selects that board, as Photoshop does; otherwise the whole canvas (#10258).
            let active = s.active().and_then(|d| d.active_layer);
            s.edit("Select All", |doc, _| {
                let board = active.and_then(|id| doc.artboard_of(id)).and_then(|id| doc.layer(id)).and_then(|l| l.artboard()).map(|a| a.rect);
                // A board the canvas no longer reaches (cropped away) selects the canvas, never an
                // empty selection that would block painting.
                let area = board.map(|r| r.intersect(&doc.bounds())).filter(|r| !r.is_empty()).unwrap_or_else(|| doc.bounds());
                let mut m = Surface::new(photocraft_color::PixelFormat::GRAY8);
                m.fill_rect(area, &[1.0]);
                doc.selection = Some(m);
                Ok(())
            })?;
            Ok(Value::Null)
        }),
        cmd!("select.deselect", "Deselect", ["Select"], Some("Cmd+D"), "{}", has_selection, |s, _| {
            // Nothing selected: nothing to do and no history step, as in Photoshop (#6744).
            if s.active().is_none_or(|d| d.doc.selection.is_none()) {
                return Ok(Value::Null);
            }
            s.edit("Deselect", |doc, _| {
                doc.selection = None;
                Ok(())
            })?;
            Ok(Value::Null)
        }),
        cmd!("select.inverse", "Inverse", ["Select"], Some("Cmd+Shift+I"), "{}", has_selection, |s, _| {
            s.edit("Select Inverse", |doc, _| {
                let old = doc.selection.take().unwrap_or_else(|| Surface::new(photocraft_color::PixelFormat::GRAY8));
                doc.selection = Some(photocraft_algo::selection::inverse_surface(&old, doc.bounds()));
                Ok(())
            })?;
            Ok(Value::Null)
        }),
        cmd!(
            "select.rect",
            "Rectangular Selection",
            [],
            None,
            r##"{"x":i32,"y":i32,"width":u32,"height":u32,"mode":"replace|add|subtract|intersect"="replace","ellipse":bool=false,"line":"row|column"?,"antiAlias":bool=true,"feather":px=0}"##,
            has_doc,
            |s, p| {
                let get = |k: &str| int_i32("select.rect", p, k).and_then(|v| v.ok_or_else(|| bad("select.rect", format!("missing `{k}`"))));
                let r = Rect::from_xywh(get("x")?, get("y")?, get("width")?.max(0) as u32, get("height")?.max(0) as u32);
                let mode = p.get("mode").and_then(Value::as_str).unwrap_or("replace").to_string();
                let ellipse = p.get("ellipse").and_then(Value::as_bool).unwrap_or(false);
                // The History step is named after the tool: the Single Row / Single Column
                // Marquee send `line` (Photoshop).
                let step = match p.get("line").and_then(Value::as_str) {
                    Some("row") => "Single Row Marquee",
                    Some("column") => "Single Column Marquee",
                    Some(other) => return Err(bad("select.rect", format!("unknown `line` {other:?} (row|column)"))),
                    None if ellipse => "Elliptical Marquee",
                    None => "Rectangular Marquee",
                };
                // Options bar: anti-aliased ellipse edges (4x4 supersampled) and Feather (applied to the new shape only).
                let aa = p.get("antiAlias").and_then(Value::as_bool).unwrap_or(true);
                let feather = p.get("feather").and_then(Value::as_f64).unwrap_or(0.0).clamp(0.0, 1000.0) as f32;
                s.edit(step, |doc, _| {
                    let area = doc.bounds();
                    // A marquee dragged past the canvas stops at its edge (Photoshop); the ellipse
                    // keeps the dragged shape and is only cut there.
                    use photocraft_algo::selection as sel;
                    let shape = if ellipse {
                        sel::ellipse_surface(r, area, aa)
                    } else {
                        let mut s = Surface::new(photocraft_color::PixelFormat::GRAY8);
                        s.fill_rect(r.intersect(&area), &[1.0]);
                        s
                    };
                    if feather > 0.0 {
                        let window = selection_cmds::feather_window(r, area, feather);
                        let m = sel::feather(&sel::mask_from_surface(Some(&shape), window), window.width() as usize, window.height() as usize, feather);
                        doc.selection = selection_cmds::combine_band(doc.selection.as_ref(), &m, window, sel::SelectionMode::parse(&mode));
                        return Ok(());
                    }
                    let old = doc.selection.take();
                    let combined = match (mode.as_str(), old) {
                        ("add", Some(o)) => sel::combine_sparse(&o, &shape, area, |a, b| a.max(b)),
                        ("subtract", Some(o)) => sel::combine_sparse(&o, &shape, area, |a, b| a * (1.0 - b)),
                        ("intersect", Some(o)) => sel::combine_surfaces(&o, &shape, area, |a, b| a.min(b)),
                        // With no existing selection, neither operation can select new pixels.
                        ("subtract" | "intersect", None) => Surface::new(photocraft_color::PixelFormat::GRAY8),
                        _ => shape,
                    };
                    // Sparse Add/Subtract keeps untouched pixels outside the canvas. Only pixels
                    // inside the document count when deciding whether a selection remains.
                    doc.selection = has_on_canvas_pixels(&combined, area).then_some(combined);
                    Ok(())
                })?;
                // Automation reports the same outcomes as the gesture warnings without opening UI
                // (#18106 empty ellipse, #18125 empty intersect, #18107 nothing above 50 %). Every
                // other result keeps its `null` reply.
                // Only an ellipse scans the mask for a level above 50 %: a rectangle's result never warns about it.
                // A feathered shape keeps the old selection's off-canvas pixels (`combine_band`); only
                // pixels inside the document count as a selection here too.
                let warns_empty = ellipse || mode == "intersect";
                let selection = s.active().map(|st| {
                    let bounds = st.doc.bounds();
                    let mask = st.doc.selection.as_ref().filter(|mask| !warns_empty || has_on_canvas_pixels(mask, bounds));
                    mask.map(|mask| ellipse && no_pixels_above_half(mask, bounds))
                });
                match selection {
                    Some(None) if ellipse || mode == "intersect" => Ok(serde_json::json!({"noPixels": true})),
                    Some(Some(true)) => Ok(serde_json::json!({"noPixelsAbove50Percent": true})),
                    _ => Ok(Value::Null),
                }
            }
        ),
    ]
}

/// Whether `mask` selects any pixel inside `canvas`: sparse Add/Subtract and a feathered shape keep
/// untouched pixels outside the canvas, and only pixels inside the document count as a selection.
fn has_on_canvas_pixels(mask: &Surface, canvas: Rect) -> bool {
    (mask.default_bytes().first().copied().unwrap_or(0) != 0 && {
        let canvas_tiles = u64::from(canvas.width().div_ceil(TILE_SIZE as u32)) * u64::from(canvas.height().div_ceil(TILE_SIZE as u32));
        let stored = mask.tiles().filter(|(coord, _)| !coord.rect().intersect(&canvas).is_empty()).count() as u64;
        stored < canvas_tiles
    }) || mask.tiles().any(|(coord, tile)| {
        let tile_rect = coord.rect();
        let overlap = tile_rect.intersect(&canvas);
        if overlap.is_empty() {
            return false;
        }
        let x0 = (overlap.x0 - tile_rect.x0) as usize;
        let x1 = (overlap.x1 - tile_rect.x0) as usize;
        (overlap.y0 - tile_rect.y0..overlap.y1 - tile_rect.y0).any(|y| {
            let row_start = y as usize * TILE_SIZE as usize;
            let start = row_start + x0;
            tile.bytes().get(start..row_start + x1).is_some_and(|row| row.iter().any(|&v| v != 0))
        })
    })
}

/// The final selection is nonempty but has no GRAY8 level at least 128 (#18107).
/// Called once after a marquee command, never while painting its preview. Selections produced
/// here are GRAY8 regardless of document depth; other mask formats keep their existing behavior.
fn no_pixels_above_half(mask: &Surface, canvas: Rect) -> bool {
    if mask.format() != photocraft_color::PixelFormat::GRAY8 || canvas.is_empty() {
        return false;
    }
    let default = mask.default_bytes().first().copied().unwrap_or(0);
    let has_missing_tiles = default > 0 && (mask.tiles().filter(|(coord, _)| !coord.rect().intersect(&canvas).is_empty()).count() as u64) < canvas.tile_count();
    if has_missing_tiles && default >= 128 {
        return false;
    }
    let mut nonempty = has_missing_tiles;
    for (coord, tile) in mask.tiles() {
        let bounds = coord.rect();
        let overlap = bounds.intersect(&canvas);
        if overlap.is_empty() {
            continue;
        }
        let (x0, x1) = ((overlap.x0 - bounds.x0) as usize, (overlap.x1 - bounds.x0) as usize);
        let bytes = tile.bytes();
        for y in overlap.y0 - bounds.y0..overlap.y1 - bounds.y0 {
            let row = y as usize * TILE_SIZE as usize;
            if let Some(values) = bytes.get(row + x0..row + x1) {
                if values.iter().any(|&value| value >= 128) {
                    return false;
                }
                nonempty |= values.iter().any(|&value| value > 0);
            }
        }
    }
    nonempty
}

#[cfg(test)]
#[path = "../../../select_inverse_history_name_tests.rs"]
mod select_inverse_history_name_tests;
