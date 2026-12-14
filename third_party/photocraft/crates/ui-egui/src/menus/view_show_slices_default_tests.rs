//! #18529: View › Show › Slices starts off with fresh settings.

use crate::menus::view_cmds::Show;

#[test]
fn slices_starts_off_in_fresh_show_defaults() {
    let show = Show::default();
    assert!(!show.slices, "Slices is off out of the box");
    // Other defaults stay as today (Mesh is on for pin warp, #18535).
    assert!(show.selection_edges);
    assert!(!show.layer_edges);
    assert!(show.mesh);
}
