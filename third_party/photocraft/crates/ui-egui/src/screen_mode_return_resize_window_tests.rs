//! #18198: back in Standard Screen Mode with Resize Windows to Fit on, the active floating window fits
//! the zoom set in full screen. The OS reopens every floating window then and reports its geometry
//! only a pass or two later; the window cannot wrap before that, so the zoom change stays pending
//! until the pass that can.

use photocraft_doc::DocId;

use crate::canvas::document_windows::{records_zoom, refits, reported, wants_wrap, wrap_baseline, zoomed_while_hidden};
use crate::state::View;

/// A view at `zoom` with nothing queued: a default view still waits for its first Fit on Screen.
fn view(zoom: f32) -> View {
    View { zoom, pending: Vec::new(), ..View::default() }
}

/// The zoom the window drew last, after the passes `geometry` describes (whether the OS had reported
/// the window then), all at `zoom`, starting from `drawn`.
fn seen_after(drawn: f32, zoom: f32, geometry: &[bool]) -> f32 {
    let mut seen = drawn;
    for &has_geometry in geometry {
        if records_zoom(reported(true, has_geometry), &view(zoom), &view(zoom)) {
            seen = zoom;
        }
    }
    seen
}

#[test]
fn a_reopened_window_still_fits_the_zoom_set_in_full_screen() {
    // The window drew 66.7 % before full screen; the zoom is 84.8 % when it comes back.
    let seen = seen_after(0.667, 0.848, &[false, false]);
    assert!(wants_wrap(true, seen, &view(0.848), &view(0.848)), "the passes before the OS reported the window keep the change pending");
    // Once the window could wrap, the zoom is recorded and later passes leave the window alone.
    let seen = seen_after(0.667, 0.848, &[false, true]);
    assert!(!wants_wrap(true, seen, &view(0.848), &view(0.848)));
}

#[test]
fn with_the_preference_off_the_returning_window_keeps_its_size() {
    let seen = seen_after(0.848, 0.5, &[false]);
    assert!(!wants_wrap(false, seen, &view(0.5), &view(0.5)));
}

#[test]
fn a_window_whose_zoom_did_not_change_is_not_fitted() {
    // The other floating windows keep their zoom across the full-screen mode.
    let seen = seen_after(0.5, 0.5, &[false, false]);
    assert!(!wants_wrap(true, seen, &view(0.5), &view(0.5)));
}

#[test]
fn without_os_windows_the_first_pass_records_the_zoom() {
    // The fallback layer has nothing to size: nothing waits for a report that never comes.
    assert!(records_zoom(reported(false, false), &view(2.0), &view(2.0)));
}

/// Whether a window that last drew `seen` notes a zoom move over the hidden passes at `zooms`.
fn moved_while_hidden(seen: f32, zooms: &[f32]) -> bool {
    zooms.iter().fold(false, |already, &zoom| zoomed_while_hidden(already, seen, zoom))
}

#[test]
fn a_zoom_that_comes_back_in_full_screen_still_fits_the_active_window() {
    // The window drew 100 %; full screen zoomed it to 200 % and back to 100 %.
    let refit = moved_while_hidden(1.0, &[2.0, 1.0]);
    assert!(wants_wrap(true, wrap_baseline(1.0, refit), &view(1.0), &view(1.0)), "the active window fits the zoom it returns with");
    // An inactive window keeps its size, and so does the active one with the preference off.
    assert!(!wants_wrap(true, wrap_baseline(1.0, false), &view(1.0), &view(1.0)));
    assert!(!wants_wrap(false, wrap_baseline(1.0, refit), &view(1.0), &view(1.0)));
}

#[test]
fn a_full_screen_visit_without_a_zoom_leaves_the_window_alone() {
    let refit = moved_while_hidden(1.0, &[1.0, 1.0]);
    assert!(!wants_wrap(true, wrap_baseline(1.0, refit), &view(1.0), &view(1.0)));
}

#[test]
fn only_the_document_zoomed_in_full_screen_refits_its_window() {
    // Tabs A and B share a window: A was zoomed in full screen, then B, unzoomed, was chosen.
    let (a, b) = (DocId(1), DocId(2));
    assert!(refits(true, Some(a), a), "A, active, fits the zoom it returns with");
    assert!(!refits(true, Some(a), b), "B keeps the window's size");
    assert!(!refits(false, Some(a), a), "an inactive window keeps its size");
    assert!(!refits(true, None, a));
}
