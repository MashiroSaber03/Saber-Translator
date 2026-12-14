//! #19600: Alt-click and Alt+Shift-click on a vector mask thumbnail act as a plain click (a vector
//! mask has no mask view), while on a layer mask they keep the grayscale view and the overlay. Each
//! click goes through `apply_layers_events` as the panel reports it: a plain click is a `Select`, a
//! modified one a `ThumbClick`.

use craft::behavior::SelectionChange;
use craft::keymap::Mods;
use craft::layers::ui::panel::{LayerSelect, LayersEvent};
use craft::layers::ui::tree::LayerPart;
use photocraft_doc::LayerId;
use photocraft_engine::mask_view_cmds::MaskViewMode;
use serde_json::json;

use super::apply_layers_events;
use super::tests::session;
use crate::PhotocraftApp;

const ALT_SHIFT: Mods = Mods { shift: true, ..Mods::ALT };

/// [`session`], with the shape layer "Badge" active instead of the masked layer when `badge`: the app and the
/// masked layer's id.
fn app(badge: bool) -> (Box<PhotocraftApp>, u64) {
    let (mut s, masked, shape) = session();
    if badge {
        s.execute("layer.select", json!({"layer": shape})).unwrap();
    }
    let mut app = PhotocraftApp::new(s, crate::Services::default());
    app.background_jobs = false;
    app.sync_views();
    (app, masked)
}

fn send(app: &mut PhotocraftApp, event: LayersEvent<LayerId>) {
    let ctx = app.ctx().clone();
    apply_layers_events(app, &ctx, vec![event]);
}

fn plain_click(app: &mut PhotocraftApp, layer: u64, part: LayerPart) {
    send(app, LayersEvent::Select(LayerSelect::new(SelectionChange::Set(vec![LayerId(layer)]), Some(part))));
}

fn modified_click(app: &mut PhotocraftApp, layer: u64, part: LayerPart, mods: Mods) {
    send(app, LayersEvent::thumb_click(LayerId(layer), part, mods));
}

/// What a click leaves to see: whether the masked layer is active, the vector mask and layer mask
/// targets, the path Paths selects, the mask view, whether the vector mask is on, and the undo depth.
fn state(app: &PhotocraftApp, masked: u64) -> (bool, bool, bool, Option<String>, Option<MaskViewMode>, bool, usize) {
    let st = app.session.active().unwrap();
    let enabled = st.doc.layer(LayerId(masked)).unwrap().vector_mask.as_ref().unwrap().enabled;
    (
        st.active_layer == Some(LayerId(masked)),
        app.ui.vector_mask_target,
        app.ui.mask_target,
        app.ui.selected_path.clone(),
        photocraft_engine::mask_view_cmds::current(st).map(|v| v.mode),
        enabled,
        st.history.past_len(),
    )
}

#[test]
fn alt_and_alt_shift_on_a_vector_mask_click_it_plainly() {
    for (name, mods) in [("Alt", Mods::ALT), ("Alt+Shift", ALT_SHIFT)] {
        let (mut plain, masked) = app(true);
        // Each session numbers its own layers.
        let (mut alt, alt_masked) = app(true);
        plain_click(&mut plain, masked, LayerPart::VectorMask);
        modified_click(&mut alt, alt_masked, LayerPart::VectorMask, mods);
        let first = state(&alt, alt_masked);
        assert_eq!(first, state(&plain, masked), "{name}: the first click acts as a plain one");
        assert!(first.0 && first.1, "{name}: it selects the row and targets the vector mask");
        assert!(first.4.is_none() && first.5, "{name}: no mask view, and the vector mask stays on");

        plain_click(&mut plain, masked, LayerPart::VectorMask);
        modified_click(&mut alt, alt_masked, LayerPart::VectorMask, mods);
        let second = state(&alt, alt_masked);
        assert_eq!(second, state(&plain, masked), "{name}: the second click acts as a plain one");
        assert!(!second.1, "{name}: the second click un-targets the vector mask");
    }
}

#[test]
fn alt_and_alt_shift_on_a_layer_mask_still_view_it() {
    for (mods, mode) in [(Mods::ALT, MaskViewMode::Gray), (ALT_SHIFT, MaskViewMode::Overlay)] {
        let (mut app, masked) = app(false);
        modified_click(&mut app, masked, LayerPart::LayerMask, mods);
        assert_eq!(state(&app, masked).4, Some(mode), "{mods:?} views the layer mask");
    }
}
