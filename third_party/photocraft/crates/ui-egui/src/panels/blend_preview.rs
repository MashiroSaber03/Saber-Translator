//! Layers panel: hovering a mode in the open blend-mode list, or reaching it with the arrow keys,
//! previews it on the layers it would change, the active one or every selected one (Photoshop's
//! live blend-mode preview, #970). The preview lasts while the list stays open and records
//! nothing: closing the list without a choice (Escape, a press outside) shows the document again,
//! and choosing a mode commits it through `layer.setProps` (one history step). The canvas
//! re-renders once per previewed mode, and only where the layer's blending can change pixels.

use std::sync::Arc;

use photocraft_color::BlendMode;
use photocraft_doc::{DocId, Document, LayerId};
use photocraft_geom::Rect;

use crate::PhotocraftApp;

/// Preview keys (`canvas::display_doc`) are `BASE` plus a hash of the revision and the mode.
const BASE: u64 = 1 << 37;

/// A blend mode hovered for layers of a document at a revision.
pub(crate) struct BlendPreview {
    doc: DocId,
    revision: u64,
    layers: Vec<LayerId>,
    /// The mode the list proposes; `None` once it closed or the panel hid (the rest stays for the
    /// canvas's damage on its way back to the document).
    mode: Option<BlendMode>,
    /// Where the layers' blending can change pixels; `None` for anywhere.
    area: Option<Rect>,
    /// The document shown for `mode`, with its key.
    shown: Option<(u64, Arc<Document>)>,
    /// GPU preview key, affected region (including effects), and rectangles already refreshed.
    covered: Option<(u64, Rect, Vec<Rect>)>,
}

/// Whether the Layers panel's blend-mode list can currently be showing. Hiding everything, the chrome or the
/// panels keeps its state set while an edge reveal (Auto-Show Hidden Panels) shows the dock again.
pub(crate) fn layers_shown(app: &PhotocraftApp) -> bool {
    let chrome = craft::ui::shell::chrome_state(app.ctx(), egui::ViewportId::ROOT);
    let hidden = chrome.hidden || chrome.chrome_hidden || chrome.panels_hidden;
    (!hidden || chrome.revealed.is_some()) && crate::panel_docking::is_front(app, "layers") && !crate::crop_ui::pending(app)
}

/// Ends any active preview while keeping its bounds so the canvas restores just that area.
pub(crate) fn clear(app: &mut PhotocraftApp) {
    if let Some(p) = app.blend_preview.as_mut()
        && p.mode.is_some()
    {
        p.mode = None;
        p.shown = None;
    }
}

/// The Layers panel, when the blend-mode list of `layers` proposes another mode (the row under the
/// pointer, the keys' lead, or a wheel run), or ends: the proposed mode, or `None` once the list
/// closed with or without a pick. The list reports a mode once, when its proposal changes, and the
/// panel is a memoized view that runs only when something it shows changes (#16118): the preview
/// lasts until the list reports again, the document changes, or the Layers panel stops showing.
pub(crate) fn hover(app: &mut PhotocraftApp, layers: &[LayerId], mode: Option<BlendMode>) {
    let Some(st) = app.session.active() else { return };
    let (doc, revision) = (st.doc.id, st.revision);
    if let Some(p) = app.blend_preview.as_mut().filter(|p| p.doc == doc && p.revision == revision && p.layers == layers) {
        if mode.is_none() {
            p.shown = None;
        }
        let changed = p.mode != mode;
        p.mode = mode;
        // A canvas that drew before the panel this frame (e.g. a floating panel) shows it next frame.
        if changed {
            app.ctx().request_repaint();
        }
        return;
    }
    let had_active = app.blend_preview.as_ref().is_some_and(|p| p.mode.is_some());
    app.blend_preview = mode.and_then(|mode| {
        // Anywhere when any layer can change anything; else the union of their areas.
        let mut area: Option<Rect> = Some(Rect::EMPTY);
        for &id in layers {
            st.doc.layer(id)?;
            area = match (area, photocraft_compose::layer_change_bounds(&st.doc, id)) {
                (Some(a), Some(b)) => Some(if a.is_empty() { b } else { a.union(&b) }),
                _ => None,
            };
        }
        Some(BlendPreview { doc, revision, layers: layers.to_vec(), mode: Some(mode), area, shown: None, covered: None })
    });
    if had_active || app.blend_preview.is_some() {
        app.ctx().request_repaint();
    }
}

/// What the canvas shows of the preview, for its version (`region_versions::canvas`): the
/// preview's key while a mode shows, so the document area runs again for each proposed mode and
/// when the preview ends even when no input reaches the canvas.
pub(crate) fn canvas_key(app: &PhotocraftApp) -> Option<u64> {
    let p = app.blend_preview.as_ref()?;
    let mode = p.mode.filter(|_| layers_shown(app))?;
    let st = app.session.documents().iter().find(|st| st.doc.id == p.doc && st.revision == p.revision)?;
    p.layers.iter().any(|&id| st.doc.layer(id).is_some_and(|l| l.blend != mode)).then(|| preview_key(p.revision, &p.layers, mode))
}

/// The document to show while a blend mode is hovered in document `idx` (`canvas::display_doc`).
pub(crate) fn display_doc(app: &mut PhotocraftApp, idx: usize) -> Option<(Arc<Document>, u64)> {
    // A list whose panel no longer shows can't close with a report: clear it so reopening the panel
    // (or opening another overlay) never flashes the stale mode.
    if !layers_shown(app) {
        clear(app);
        return None;
    }
    let st = app.session.documents().get(idx)?;
    let p = app.blend_preview.as_mut().filter(|p| p.doc == st.doc.id && p.revision == st.revision)?;
    let mode = p.mode?;
    let key = preview_key(p.revision, &p.layers, mode);
    if let Some((k, shown)) = &p.shown
        && *k == key
    {
        return Some((shown.clone(), key));
    }
    let mut doc = (*st.doc).clone();
    let mut changed = false;
    for &id in &p.layers {
        if let Some(l) = doc.layer_mut(id).filter(|l| l.blend != mode) {
            l.blend = mode;
            changed = true;
        }
    }
    if !changed {
        return None;
    }
    // Duotone documents display through their inks.
    let doc = Arc::new(photocraft_engine::mode_cmds::display_document(&doc).unwrap_or(doc));
    p.shown = Some((key, doc.clone()));
    Some((doc, key))
}

/// What changed between preview (or document) key `seen` and `now` of document `doc` at
/// `revision`: the hovered layers' area. `None` when either key is another kind of preview, or
/// the layer can change anything (the canvas then recomposites everything).
pub(crate) fn damage(app: &PhotocraftApp, doc: DocId, revision: u64, seen: u64, now: u64) -> Option<Rect> {
    let p = app.blend_preview.as_ref().filter(|p| p.doc == doc && p.revision == revision)?;
    let ours = |k: u64| k == 0 || is_preview_key(k);
    (seen != now && ours(seen) && ours(now) && (is_preview_key(seen) || is_preview_key(now))).then_some(p.area)?
}

/// Limit an active preview to the view. Returning to the document restores the whole region.
pub(crate) fn clip_damage(app: &mut PhotocraftApp, doc: DocId, revision: u64, key: u64, region: Rect, visible: Rect) -> Rect {
    let Some(p) = app.blend_preview.as_mut().filter(|p| p.doc == doc && p.revision == revision) else { return region };
    if p.shown.as_ref().is_none_or(|(shown, _)| *shown != key) {
        p.covered = None;
        return region;
    }
    let shown = region.intersect(&visible);
    p.covered = Some((key, region, vec![shown]));
    shown
}

/// A pan or zoom can expose pixels not yet rendered for the current preview key.
pub(crate) fn uncovered(app: &mut PhotocraftApp, doc: DocId, revision: u64, key: u64, visible: Rect) -> Option<Rect> {
    let p = app.blend_preview.as_mut().filter(|p| p.doc == doc && p.revision == revision)?;
    let (covered_key, region, covered) = p.covered.as_mut()?;
    if *covered_key != key {
        return None;
    }
    let want = region.intersect(&visible);
    if want.is_empty() || covered.iter().any(|r| r.contains_rect(&want)) {
        return None;
    }
    // Keep disjoint views without marking the unrendered gaps between them as covered.
    // Bound bookkeeping during long pans: after eight rectangles, render the whole affected
    // region once. A different mode/revision resets coverage through `clip_damage`.
    covered.retain(|r| !want.contains_rect(r));
    let refresh = if covered.len() < 8 { want } else { *region };
    if refresh == *region {
        covered.clear();
    }
    covered.push(refresh);
    Some(refresh)
}

fn is_preview_key(key: u64) -> bool {
    (BASE..BASE << 1).contains(&key)
}

fn preview_key(revision: u64, layers: &[LayerId], mode: BlendMode) -> u64 {
    let seed = layers.iter().fold(revision.wrapping_mul(0x9e37_79b9_7f4a_7c15), |h, id| h.wrapping_mul(0x100_0000_01b3) ^ id.0);
    let h = mode.label().bytes().fold(seed, |h, b| h.wrapping_mul(31).wrapping_add(u64::from(b)));
    (h & (BASE - 1)) | BASE
}

#[cfg(test)]
mod tests;
