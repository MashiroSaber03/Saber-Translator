//! #20334: Layer Mask Display Options belong to each document. Setting them in one leaves the
//! other open documents alone, a new document starts with the value last confirmed in any
//! document, and the change is no history step.

use serde_json::{Value, json};

use crate::Session;

fn new_doc(s: &mut Session) {
    s.execute("file.new", json!({"width": 8, "height": 8})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    s.execute("layer.layerMask.revealAll", json!({})).unwrap();
}

/// What `channel.options` reports for the active document (no change asked).
fn shown(s: &mut Session) -> Value {
    s.execute("channel.options", json!({"channel": "mask"})).unwrap()["layerMaskOverlay"].clone()
}

#[test]
fn another_document_keeps_its_overlay() {
    let mut s = crate::session();
    new_doc(&mut s);
    s.execute("channel.options", json!({"channel": "mask", "color": "#0000ff", "opacity": 100})).unwrap();
    new_doc(&mut s);
    let r = s.execute("channel.options", json!({"channel": "mask", "color": "#00ff00", "opacity": 30})).unwrap();
    assert_eq!(r["layerMaskOverlay"], json!({"color": "#00ff00", "opacity": 30.0}), "returns the active document's");
    assert!(s.set_active(0));
    assert_eq!(shown(&mut s), json!({"color": "#0000ff", "opacity": 100.0}), "the first document is unchanged");
    let st = s.active().unwrap();
    assert_eq!(st.mask_overlay.color.to_rgb(), [0.0, 0.0, 1.0]);
    assert_eq!(st.doc.mask_overlay, Some(st.mask_overlay), "a save of the first document writes its own");
}

#[test]
fn a_new_document_starts_with_the_value_last_confirmed() {
    let mut s = crate::session();
    new_doc(&mut s);
    s.execute("channel.options", json!({"channel": "mask", "color": "#0000ff", "opacity": 60})).unwrap();
    new_doc(&mut s);
    assert_eq!(shown(&mut s), json!({"color": "#0000ff", "opacity": 60.0}));
    s.execute("channel.options", json!({"channel": "mask", "color": "#00ff00", "opacity": 20})).unwrap();
    new_doc(&mut s);
    assert_eq!(shown(&mut s), json!({"color": "#00ff00", "opacity": 20.0}));
    assert_eq!(s.execute("prefs.get", json!({"path": "layerMaskOverlay"})).unwrap(), json!({"color": "#00ff00", "opacity": 20.0}));
    // A second mask in a document whose own value differs from the last confirmed takes the document's.
    assert!(s.set_active(0));
    s.execute("layer.new.layer", json!({})).unwrap();
    s.execute("layer.layerMask.revealAll", json!({})).unwrap();
    assert_eq!(shown(&mut s), json!({"color": "#0000ff", "opacity": 60.0}));
}

#[test]
fn the_overlay_is_no_history_step_and_undo_leaves_it() {
    let mut s = crate::session();
    new_doc(&mut s);
    s.execute("layer.new.layer", json!({})).unwrap();
    let steps = s.active().unwrap().history.entries().len();
    s.execute("channel.options", json!({"channel": "mask", "color": "#00ff00", "opacity": 30})).unwrap();
    assert_eq!(s.active().unwrap().history.entries().len(), steps, "no history state");
    // Undo the new layer: the document comes back from before the change, the overlay stays, also in
    // the document a save writes.
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(shown(&mut s), json!({"color": "#00ff00", "opacity": 30.0}));
    let st = s.active().unwrap();
    assert_eq!(st.doc.mask_overlay, Some(st.mask_overlay));
}

/// Undo and Redo called on the session directly, not through a command, also leave the live
/// overlay in the document a save writes.
#[test]
fn direct_undo_and_redo_keep_the_live_overlay_in_the_document() {
    let mut s = crate::session();
    new_doc(&mut s);
    s.execute("layer.new.layer", json!({})).unwrap();
    s.execute("channel.options", json!({"channel": "mask", "color": "#00ff00", "opacity": 30})).unwrap();
    assert!(s.undo());
    let st = s.active().unwrap();
    assert_eq!(st.doc.mask_overlay, Some(st.mask_overlay), "after undo");
    assert!(s.redo());
    let st = s.active().unwrap();
    assert_eq!(st.doc.mask_overlay, Some(st.mask_overlay), "after redo");
}

/// Undoing a selection step taken before the overlay was confirmed brings back a history state
/// without it, which is no edit: a saved document stays clean.
#[test]
fn undoing_a_selection_after_confirming_keeps_a_saved_document_clean() {
    let mut s = crate::session();
    new_doc(&mut s);
    let st = s.active_mut().unwrap();
    st.saved_revision = st.revision;
    s.execute("select.all", json!({})).unwrap();
    s.execute("channel.options", json!({"channel": "mask", "color": "#00ff00", "opacity": 30})).unwrap();
    assert!(!s.active().unwrap().is_dirty());
    s.execute("edit.undo", json!({})).unwrap();
    let st = s.active().unwrap();
    assert!(!st.is_dirty(), "undoing a selection is no edit");
    assert_eq!(st.doc.mask_overlay, Some(st.mask_overlay), "a save still writes the live value");
}

#[test]
fn without_a_document_it_is_refused() {
    let mut s = crate::session();
    assert!(s.execute("channel.options", json!({"channel": "mask", "opacity": 30})).is_err());
    assert_eq!(s.prefs().layer_mask_overlay, crate::prefs::LayerMaskOverlay::default(), "a refused call changes nothing");
}

/// #20336 through the session: save as PSD after an undo, then open the file again after another
/// document confirmed another value: it shows the value it was saved with.
#[test]
fn a_saved_psd_reopens_with_its_own_overlay() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("blue.psd").to_string_lossy().into_owned();
    let mut s = crate::session();
    new_doc(&mut s);
    s.execute("layer.new.layer", json!({})).unwrap();
    s.execute("channel.options", json!({"channel": "mask", "color": "#0000ff", "opacity": 60})).unwrap();
    s.execute("edit.undo", json!({})).unwrap();
    crate::file_cmds::save_doc(&s.active().unwrap().doc, &path, None).unwrap();
    new_doc(&mut s);
    s.execute("channel.options", json!({"channel": "mask", "color": "#00ff00", "opacity": 20})).unwrap();
    let opened = photocraft_io::import("blue.psd", &std::fs::read(&path).unwrap()).unwrap();
    s.add_document(opened.document, Some(path));
    assert_eq!(shown(&mut s), json!({"color": "#0000ff", "opacity": 60.0}));
}

/// A document that only inherited its overlay and never set one still writes it into its file: the
/// copy reopens with that value after another document confirmed another one.
#[test]
fn a_saved_copy_keeps_an_inherited_overlay() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("inherited.psd").to_string_lossy().into_owned();
    let mut s = crate::session();
    new_doc(&mut s);
    s.execute("channel.options", json!({"channel": "mask", "color": "#0000ff", "opacity": 60})).unwrap();
    new_doc(&mut s);
    let inherited = shown(&mut s);
    s.execute("file.saveACopy", json!({"path": path})).unwrap();
    s.execute("channel.options", json!({"channel": "mask", "color": "#00ff00", "opacity": 20})).unwrap();
    let opened = photocraft_io::import("inherited.psd", &std::fs::read(&path).unwrap()).unwrap();
    s.add_document(opened.document, Some(path));
    assert_eq!(shown(&mut s), inherited);
}

/// A document whose overlay was never set keeps the one it started with once another document
/// confirms another value, also in the document a save writes; until then it is left as opened.
#[test]
fn an_untouched_document_keeps_its_overlay_when_another_confirms_one() {
    let mut s = crate::session();
    new_doc(&mut s);
    assert_eq!(s.active().unwrap().doc.mask_overlay, None, "left as opened");
    let first = s.active().unwrap().mask_overlay;
    new_doc(&mut s);
    s.execute("channel.options", json!({"channel": "mask", "color": "#00ff00", "opacity": 30})).unwrap();
    assert!(s.set_active(0));
    s.execute("layer.new.layer", json!({})).unwrap();
    let st = s.active().unwrap();
    assert_eq!((st.mask_overlay, st.doc.mask_overlay), (first, Some(first)));
}
