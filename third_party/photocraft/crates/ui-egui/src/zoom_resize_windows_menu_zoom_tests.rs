//! #18194: with Resize Windows to Fit on, View › Zoom In, Zoom Out and 100 % fit the active floating
//! document window to the image at the new zoom. They edit the document's view in the main window
//! before the floating one draws, so the wrap compares the zoom with the one the window last drew,
//! not with the view the pass started with. An animated zoom draws the eases in between, and the
//! window fits the zoom the canvas comes to rest at.

use photocraft_doc::DocId;

use crate::canvas::document_windows::{baseline, records_zoom, settled, wants_wrap};
use crate::state::View;

/// A view at `zoom`, asking for Fit Screen or Fill Screen when `fit` / `fill`.
fn view(zoom: f32, fit: bool, fill: bool) -> View {
    let pending = [(fit, craft::ui::canvas::ViewCommands::FitOnScreen), (fill, craft::ui::canvas::ViewCommands::FillScreen)]
        .into_iter()
        .filter_map(|(asked, command)| asked.then_some(craft::ui::canvas::ViewRequest::Place(command)))
        .collect();
    View { zoom, pending, ..View::default() }
}

#[test]
fn a_menu_zoom_fits_the_window_even_though_the_pass_starts_at_the_new_zoom() {
    // The main window's View › Zoom In already changed the document's view: `seen` still holds the
    // zoom the window drew last pass, and the wrap follows the new one.
    for (seen, before, after) in [
        (1.0, view(2.0, false, false), view(2.0, false, false)),
        (2.0, view(0.5, false, false), view(0.5, false, false)),
        (0.5, view(1.0, false, false), view(1.0, false, false)),
    ] {
        assert!(wants_wrap(true, seen, &before, &after), "seen {seen}, zoom {}", after.zoom);
    }
}

#[test]
fn the_preference_off_keeps_the_window_size() {
    assert!(!wants_wrap(false, 1.0, &view(2.0, false, false), &view(2.0, false, false)));
}

#[test]
fn a_zoom_the_window_already_drew_does_not_wrap_again() {
    assert!(!wants_wrap(true, 2.0, &view(2.0, false, false), &view(2.0, false, false)));
    assert!(!wants_wrap(true, f32::NAN, &view(f32::NAN, false, false), &view(f32::NAN, false, false)));
}

#[test]
fn a_document_the_window_begins_to_show_is_no_zoom_change() {
    // A floating group shows its next document when the shown one is removed. Its zoom differs from
    // the removed one's, and the window keeps its size: the baseline starts afresh.
    let (removed, next) = (DocId(1), DocId(2));
    let seen = baseline(removed, next, 2.0, 0.5);
    assert_eq!(seen, 0.5, "the new document's own zoom is the baseline");
    assert!(!wants_wrap(true, seen, &view(0.5, false, false), &view(0.5, false, false)));
    // The same document keeps the zoom it last drew, which a menu zoom still compares against.
    assert_eq!(baseline(next, next, 2.0, 0.5), 2.0);
    assert!(wants_wrap(true, baseline(next, next, 2.0, 0.5), &view(1.0, false, false), &view(1.0, false, false)));
}

#[test]
fn an_eased_zoom_waits_for_the_camera_it_lands_on() {
    // The canvas draws the zoom in points per document pixel, the view's in device pixels: at two
    // device pixels per point a view at 200 % draws at 1.0 until the ease lands.
    assert!(settled(1.0, 2.0, 2.0));
    assert!(!settled(0.5, 2.0, 2.0), "an eased frame");
    assert!(!settled(1.0, 2.0, 1.0), "an eased frame of a zoom out");
    // Without an animation the drawn camera is the view's own from the first pass.
    assert!(settled(0.5, 1.0, 0.5));
    assert!(!settled(0.5, 1.0, f32::NAN), "no camera to fit");
    assert!(!settled(0.5, 1.0, f32::INFINITY), "no camera to fit");
}

#[test]
fn a_window_waiting_for_fit_or_fill_screen_does_not_wrap() {
    assert!(!wants_wrap(true, 1.0, &view(2.0, true, false), &view(2.0, false, false)));
    assert!(!wants_wrap(true, 1.0, &view(2.0, false, false), &view(2.0, true, false)));
    assert!(!wants_wrap(true, 1.0, &view(2.0, false, false), &view(2.0, false, true)));
}

/// An animated Fit or Fill eases towards the zoom its command asked for, and the canvas consumed
/// that request on the pass the ease began: the window records the fitted zoom then, so the pass the
/// camera lands on finds no change and keeps the window's size.
#[test]
fn an_eased_fit_records_the_zoom_it_lands_on_instead_of_wrapping() {
    let (asked, eased) = (view(2.0, true, false), view(2.0, false, false));
    assert!(records_zoom(false, &asked, &eased), "the pass that consumed the request records the fitted zoom");
    assert!(!wants_wrap(true, 2.0, &view(2.0, false, false), &view(2.0, false, false)), "so the landing pass is no change");
    // A drawn pass still records its zoom, and a pass that drew nothing records none.
    assert!(records_zoom(true, &view(1.0, false, false), &view(1.0, false, false)));
    assert!(!records_zoom(false, &view(1.0, false, false), &view(1.0, false, false)));
}
