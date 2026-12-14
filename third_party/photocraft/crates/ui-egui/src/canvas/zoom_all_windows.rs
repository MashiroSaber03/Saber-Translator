//! Zoom tool › Zoom All Windows.
//!
//! With the option on, a click of the selected Zoom tool steps every other shown document view one
//! stop of the zoom ladder as well, each from its own zoom and about its own view centre, as the
//! reference application does; Alt+click steps them all out. The clicked view steps about the
//! clicked point in the tool itself. A view already at its limit stays; the others still step.
//! Documents in hidden tabs keep their views.
//!
//! The tool host reports the click with its direction (`ToolHostResponse::zoom_step`) only for a
//! discrete click of the selected Zoom tool: a marquee or scrubby drag, the momentary and held
//! (temporary) Zoom, the wheel and the view commands do not report one, so they zoom only their own
//! view. This module only steps the other views.

use craft::behavior::canvas::ZoomScheme;
use craft::behavior::kurbo::Size;
use craft::ui::canvas::ViewZoomStep;

use super::scroll_all_windows::{Source, each_other_view};
use crate::PhotocraftApp;

#[cfg(test)]
#[path = "zoom_all_windows_tests.rs"]
mod zoom_all_windows_tests;

/// Steps every shown view except `source` one ladder stop in the direction of `step`, about its own
/// centre. Does nothing unless the Zoom tool's Zoom All Windows option is on.
pub fn follow(app: &mut PhotocraftApp, source: Source, step: ViewZoomStep) {
    if !app.ui.tool_options.zoom_all_windows {
        return;
    }
    let dir = if step.out { -1 } else { 1 };
    let animated_zoom = app.session.prefs().general.animated_zoom;
    // A view not drawn yet has no `doc_size`, so the size comes from the document.
    let sizes: Vec<[u32; 2]> = app.session.documents().iter().map(|d| [d.doc.size.width, d.doc.size.height]).collect();
    each_other_view(app, source, |doc, v| {
        let [w, h] = doc.and_then(|d| sizes.get(d).copied()).unwrap_or(v.doc_size);
        let size = Size::new(f64::from(w), f64::from(h));
        let zoom = ZoomScheme::PHOTOSHOP.step(f64::from(v.zoom), dir, size) as f32;
        if zoom.is_finite() && zoom > 0.0 && zoom != v.zoom {
            v.clear_pending();
            v.request_zoom_animation(animated_zoom);
            v.zoom = zoom;
        }
    });
}
