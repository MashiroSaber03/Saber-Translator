//! The row of icon buttons that ends an adjustment layer's Properties (#18411): clip to the layer below, view the
//! previous state while held, reset, visibility and delete. The buttons run the commands the panel's switches and
//! Reset button ran before (`layer.setProps`, `layer.setAdjustment`, `layer.delete`). View previous state and Reset
//! are greyed until the layer changed while the panel showed it; holding View previous state shows the composite with
//! the layer's settings from when the panel started showing it, and records nothing.

use std::sync::Arc;

use craft::behavior::IconId;
use craft::ui::buttons::IconButton;
use craft::ui::contract::{Props as _, Show as _};
use photocraft_doc::{Adjustment, DocId, Document, LayerContent, LayerId};
use serde_json::json;

use crate::PhotocraftApp;

/// Preview keys (`canvas::display_doc`) are `BASE` plus a hash of the revision and the layer.
const BASE: u64 = 1 << 38;

/// What the row keeps for the adjustment layer the panel shows; started anew when another layer, document or a pass
/// that showed no adjustment layer comes between.
pub(crate) struct PreviousState {
    doc: DocId,
    layer: LayerId,
    /// `PhotocraftApp::properties_hidden` when the record started.
    hidden: u64,
    /// The layer's settings when the panel started showing it.
    found: Adjustment,
    /// The document revision the settings were last compared at.
    seen: u64,
    /// Whether the settings changed since the record started; it stays set (Color Balance's second Reset step
    /// needs Reset after the first one returned to `found`).
    changed: bool,
    /// The frame View previous state was last held in; `None` while it is not held.
    held: Option<u64>,
    /// The document shown while held, with its key.
    shown: Option<(u64, Arc<Document>)>,
}

/// Follows the layer the panel shows: starts the record, marks it changed once the settings differ from the ones
/// found. Returns whether they changed.
fn follow(app: &mut PhotocraftApp, id: LayerId) -> bool {
    let hidden = app.properties_hidden;
    let Some(st) = app.session.active() else { return false };
    let (doc, revision) = (st.doc.id, st.revision);
    let Some(LayerContent::Adjustment(adj)) = st.doc.layer(id).map(|l| &l.content) else { return false };
    match app.adjust_previous.as_mut().filter(|p| p.doc == doc && p.layer == id && p.hidden == hidden) {
        Some(p) => {
            if p.seen != revision {
                p.seen = revision;
                p.changed |= p.found != *adj;
            }
            p.changed
        }
        None => {
            let found = adj.clone();
            app.adjust_previous = Some(PreviousState { doc, layer: id, hidden, found, seen: revision, changed: false, held: None, shown: None });
            false
        }
    }
}

/// The row under the layer's controls.
pub(crate) fn row(app: &mut PhotocraftApp, ui: &mut egui::Ui, id: LayerId, adj: &Adjustment) {
    let changed = follow(app, id);
    let Some((clipped, visible)) = app.session.active().and_then(|s| s.doc.layer(id).map(|l| (l.clipped, l.visible))) else { return };
    let reset = ui.horizontal(|ui| {
        let clip_tip = if clipped {
            tl!("Changes only the layer below. Click to change all layers below.")
        } else {
            tl!("Changes all layers below. Click to change only the layer below.")
        };
        let clip = IconButton::new(IconId::new("clip_below")).label(tl!("Clip to layer below")).tooltip(clip_tip).selected(clipped).show(ui);
        if clip.clicked() {
            let _ = app.run("layer.setProps", json!({"layer": id.0, "clipped": !clipped}));
        }

        let previous = IconButton::new(IconId::new("undo_2"))
            .label(tl!("View previous state"))
            .tooltip(tl!("Hold to see the image without this layer's latest changes."))
            .enabled(changed)
            .show(ui);
        // Held by the pointer, or by Space while the button has the keyboard focus.
        let by_key = previous.response.has_focus() && ui.input(|i| i.key_down(egui::Key::Space));
        hold(app, changed && (previous.held || by_key));

        let reset = IconButton::new(IconId::new("reset"))
            .label(tl!("Reset to defaults"))
            .tooltip(tl!("Return this adjustment to its default settings."))
            .enabled(changed)
            .show(ui);

        let eye = IconId::new(if visible { "eye" } else { "eye_off" });
        let visibility = IconButton::new(eye).label(tl!("Layer visibility")).tooltip(tl!("Show or hide this adjustment layer.")).selected(visible).show(ui);
        if visibility.clicked() {
            let _ = app.run("layer.setProps", json!({"layer": id.0, "visible": !visible}));
        }

        let delete = IconButton::new(IconId::new("trash")).label(tl!("Delete layer")).tooltip(tl!("Delete this adjustment layer.")).show(ui);
        if delete.clicked() {
            let _ = app.run("layer.delete", json!({"layer": id.0}));
        }
        reset.clicked()
    });
    // Outside the row: Black & White keeps its Custom mark under the panel's id.
    if reset.inner {
        // Photoshop's two-step Reset where measured (Color Balance), else the defaults.
        let params = crate::adjust_editors::layer_reset(app, id, adj);
        let _ = app.run("layer.setAdjustment", params);
        app.live_adjust = None;
        if matches!(adj, Adjustment::BlackWhite { .. }) {
            crate::adjust_editors::black_white_presets::clear_custom(ui);
        }
    }
}

/// What the canvas shows of View previous state (`region_versions::canvas`): the layer whose previous state is held,
/// `None` while it is not held, also once its row is no longer drawn.
pub(crate) fn canvas_key(app: &PhotocraftApp) -> Option<u64> {
    app.adjust_previous.as_ref().filter(|p| p.held.is_some_and(|f| f + 1 >= app.frame)).map(|p| p.layer.0)
}

/// Starts or ends showing the previous state.
fn hold(app: &mut PhotocraftApp, held: bool) {
    let frame = app.frame;
    if let Some(p) = app.adjust_previous.as_mut() {
        p.held = held.then_some(frame);
        if !held {
            p.shown = None;
        }
    }
}

/// The document to show while View previous state is held in document `idx` (`canvas::display_doc`): the layer with
/// the settings the panel found. A row no longer drawn shows nothing.
pub(crate) fn display_doc(app: &mut PhotocraftApp, idx: usize) -> Option<(Arc<Document>, u64)> {
    let frame = app.frame;
    let st = app.session.documents().get(idx)?;
    let p = app.adjust_previous.as_mut().filter(|p| p.doc == st.doc.id)?;
    // A hold whose row is no longer drawn ends here, with the document it kept.
    if p.held.is_some_and(|f| f + 1 < frame) {
        (p.held, p.shown) = (None, None);
    }
    p.held?;
    let key = preview_key(st.revision, p.layer);
    if let Some((k, shown)) = &p.shown
        && *k == key
    {
        return Some((shown.clone(), key));
    }
    let mut doc = (*st.doc).clone();
    match doc.layer_mut(p.layer).map(|l| &mut l.content) {
        Some(LayerContent::Adjustment(adj)) if *adj != p.found => *adj = p.found.clone(),
        _ => return None,
    }
    // Duotone documents display through their inks.
    let doc = Arc::new(photocraft_engine::mode_cmds::display_document(&doc).unwrap_or(doc));
    p.shown = Some((key, doc.clone()));
    Some((doc, key))
}

fn preview_key(revision: u64, layer: LayerId) -> u64 {
    let h = revision.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_mul(0x100_0000_01b3) ^ layer.0;
    (h & (BASE - 1)) | BASE
}
