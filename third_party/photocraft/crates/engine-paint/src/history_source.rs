//! The History Brush's, the Art History Brush's and Fill › History's source document, checked
//! against the document they paint on.

use std::sync::Arc;

use photocraft_color::ColorMode;
use photocraft_doc::Document;
use serde_json::Value;

use crate::{DocState, EngineError, Result, history_source_cmds};

/// The document the History Brush and Fill › History paint from: the `state` (History panel row)
/// or `snapshot` passed, else the source set in the History panel. A source of another canvas
/// size is refused rather than painting shifted pixels (after Crop, Canvas Size or Image Size):
/// Photoshop refuses too, "the current canvas size does not match that of the history state"
/// (its message as users report it; Adobe's help doesn't document the case).
pub fn paint_source(st: &DocState, p: &Value, cmd: &str) -> Result<Arc<Document>> {
    checked_source(st, p, cmd)?.map_err(|why| {
        EngineError::Other(match why {
            SourceRefusal::NoSource => "the History Brush source was deleted: set a new source in the History panel".into(),
            SourceRefusal::CanvasSize { source } => format!(
                "the current canvas size ({}×{}) does not match that of the History Brush source ({}×{}): set a source of this size in the History panel",
                st.doc.size.width, st.doc.size.height, source.width, source.height
            ),
        })
    })
}

/// Why [`checked_source`] found no source to paint from, so each tool can word it (#12638).
#[derive(Debug)]
pub enum SourceRefusal {
    /// No `state` or `snapshot` passed, and the History panel's source was deleted.
    NoSource,
    /// The source has another canvas size than the document.
    CanvasSize { source: photocraft_geom::Size },
}

/// [`paint_source`] with the refusal left to the caller: bad params and a `state` or `snapshot`
/// that is gone are errors, the two refusals the tools word themselves are the inner `Err`.
pub fn checked_source(st: &DocState, p: &Value, cmd: &str) -> Result<std::result::Result<Arc<Document>, SourceRefusal>> {
    let doc = match history_source_cmds::parse(st, p, cmd)? {
        Some(src) => history_source_cmds::source_of(st, src).ok_or_else(|| EngineError::Other("that history state or snapshot is gone".into()))?,
        None => match history_source_cmds::source(st).and_then(|src| history_source_cmds::source_of(st, src)) {
            Some(doc) => doc,
            None => return Ok(Err(SourceRefusal::NoSource)),
        },
    };
    if doc.size != st.doc.size {
        return Ok(Err(SourceRefusal::CanvasSize { source: doc.size }));
    }
    Ok(Ok(doc))
}

/// Whether Fill › History has a source to paint from: the History panel's source, set, of this canvas size and of
/// the document's colour mode and bit depth. The Fill dialog greys History in Contents when not (#17464); asking the
/// checks `edit.fill` runs ([`checked_source`], [`same_mode_and_depth`]) keeps the dropdown and the command from
/// disagreeing.
pub fn fill_source_usable(st: &DocState) -> bool {
    matches!(checked_source(st, &Value::Null, "edit.fill"), Ok(Ok(source)) if same_mode_and_depth(st, &source))
}

/// Fill › History's rule beyond the canvas size: the source must have the document's colour mode
/// and bit depth, whatever happened in between (8 to 16 to 8 bit fills again). Document modes are
/// compared, so an Indexed document refuses its RGB source. Unlike [`refuse_other_format`], every
/// pair was measured for Fill.
pub fn same_mode_and_depth(st: &DocState, source: &Document) -> bool {
    source.mode == st.doc.mode && source.depth == st.doc.depth
}

/// Shown by the Eraser when its history source is in another document colour mode.
pub const ERASER_MODE_MISMATCH: &str = "Choose a history source in the current color mode to use Erase to History.";

/// The History Brush's refusals after Image › Mode, with Photoshop's alert texts (#12842): only
/// the History Brush's pairs were measured (RGB to Grayscale, a depth change, and any other mode
/// in an Indexed Color or Bitmap document, #17841), so any other change, or both at once,
/// converts the source as before. Document modes are compared: the pixel format reads Indexed and
/// Multichannel as RGB. The caller runs this before it looks the target up in the source, so the
/// colour mode text wins over the missing layer an Indexed conversion leaves.
pub fn refuse_other_format(st: &DocState, source: &Document) -> Result<()> {
    let (mode_differs, depth_differs) = (source.mode != st.doc.mode, source.depth != st.doc.depth);
    let rgb_to_gray = source.mode == ColorMode::Rgb && st.doc.mode == ColorMode::Grayscale && !depth_differs;
    let into_indexed_or_bitmap = mode_differs && matches!(st.doc.mode, ColorMode::Indexed | ColorMode::Bitmap);
    if rgb_to_gray || into_indexed_or_bitmap {
        return Err(EngineError::Other("Could not use the history brush because the current color mode does not match that of the history state.".into()));
    }
    if depth_differs && !mode_differs {
        return Err(EngineError::Other("Could not use the history brush because the current bit depth does not match that of the history state.".into()));
    }
    Ok(())
}

#[cfg(test)]
#[path = "history_brush_format_mismatch_tests.rs"]
mod history_brush_format_mismatch_tests;

#[cfg(test)]
#[path = "fill_history_mode_depth_tests.rs"]
mod fill_history_mode_depth_tests;

#[cfg(test)]
#[path = "history_brush_indexed_bitmap_mode_alert_tests.rs"]
mod history_brush_indexed_bitmap_mode_alert_tests;

#[cfg(test)]
#[path = "eraser_history_mode_mismatch_tests.rs"]
mod eraser_history_mode_mismatch_tests;
