use craft::layers::ui::tree::LayerPart;
use craft::ui::dialog::{StackDialog as _, StandardPrompt};
use egui::Modifiers;
use egui_kittest::{Harness, kittest::Queryable};
use photocraft_doc::{LayerContent, VectorMask};
use photocraft_engine::Session;
use serde_json::json;

use super::layers_replace_mask_tests::harness;
use crate::{
    PhotocraftApp,
    dialogs::{alerts, replace_vector_mask_prompt::ReplaceVectorMask},
    layers_panel_nodes::{drag, layer_id, name_point, thumb},
};

type H = Harness<'static, Box<PhotocraftApp>>;

fn setup() -> H {
    let mut session = Session::new();
    session.execute("file.new", json!({"width": 64, "height": 48, "background": "white"})).unwrap();
    session.execute("layer.new.layer", json!({"name": "Source"})).unwrap();
    session.execute("layer.vectorMask.add", json!({"path": {"subpaths": [{"closed": true, "knots": [[2, 2], [30, 2], [30, 20], [2, 20]]}]}})).unwrap();
    session.execute("layer.new.layer", json!({"name": "Target"})).unwrap();
    harness(session)
}

fn mask(h: &H, name: &str) -> Option<VectorMask> {
    let id = layer_id(h.state(), name);
    h.state().session.active().unwrap().doc.layer(id).unwrap().vector_mask.clone()
}

fn drop_on(h: &mut H, name: &str, modifiers: Modifiers) {
    let from = thumb(h, "Source", LayerPart::VectorMask).center();
    let to = name_point(h, name);
    drag(h, from, to, modifiers);
}

#[test]
fn dragging_a_vector_mask_moves_or_copies_without_changing_the_active_layer() {
    for modifiers in [Modifiers::NONE, Modifiers::ALT] {
        let mut h = setup();
        let original = mask(&h, "Source").unwrap();
        let active = h.state().session.active().unwrap().active_layer;
        let steps = h.state().session.active().unwrap().history.past_len();
        drop_on(&mut h, "Background", Modifiers::NONE);
        assert_eq!(h.state().session.active().unwrap().history.past_len(), steps);
        assert_eq!(mask(&h, "Background"), None);
        drop_on(&mut h, "Target", modifiers);
        assert_eq!(mask(&h, "Target"), Some(original.clone()));
        assert_eq!(mask(&h, "Source"), modifiers.alt.then_some(original.clone()));
        let state = h.state().session.active().unwrap();
        assert_eq!(state.active_layer, active);
        assert_eq!(state.history.past_len(), steps + 1);
        assert_eq!(state.history.undo_label(), Some("Add Vector Mask"));
        assert!(h.state_mut().session.undo());
        assert_eq!(mask(&h, "Source"), Some(original));
        assert_eq!(mask(&h, "Target"), None);
    }
}

#[test]
fn a_vector_mask_drop_requires_confirmation_only_for_a_replacement() {
    let mut h = setup();
    let target = layer_id(h.state(), "Target");
    h.state_mut().run("layer.vectorMask.hideAll", json!({"layer": target.0})).unwrap();
    h.run_steps(3);
    let before = (mask(&h, "Source"), mask(&h, "Target"), h.state().session.active().unwrap().history.past_len());
    drop_on(&mut h, "Target", Modifiers::NONE);
    let question = alerts::prompt_tagged::<ReplaceVectorMask>(h.state()).unwrap();
    let prompt = h.state().framework.dialogs.get::<StandardPrompt>().unwrap();
    assert_eq!(prompt.json_fields().unwrap()["skip"], json!(false));
    for label in ["Replace Vector Mask?", "Yes", "No", "Don't show again"] {
        assert!(h.query_by_label(label).is_some(), "missing {label}");
    }
    let ctx = h.ctx.clone();
    h.state_mut().framework.dialogs.set_json_field(&ctx, question, "choice", json!("cancel")).unwrap();
    crate::dialogs::confirm(h.state_mut(), &ctx, question).unwrap();
    h.run_steps(3);
    assert_eq!((mask(&h, "Source"), mask(&h, "Target"), h.state().session.active().unwrap().history.past_len()), before);

    h.state_mut().run("shape.create", json!({"name": "Shape", "kind": "rect", "rect": [32, 25, 18, 16], "fill": "#b01010"})).unwrap();
    h.run_steps(3);
    drop_on(&mut h, "Shape", Modifiers::NONE);
    let question = alerts::prompt_tagged::<ReplaceVectorMask>(h.state()).unwrap();
    assert!(h.query_by_label("Replace the Shape's Path?").is_some());
    assert!(h.query_by_label("Don't show again").is_none());
    crate::dialogs::confirm(h.state_mut(), &ctx, question).unwrap();
    h.run_steps(3);
    let id = layer_id(h.state(), "Shape");
    let LayerContent::Shape(shape) = &h.state().session.active().unwrap().doc.layer(id).unwrap().content else { panic!("shape must remain a shape") };
    assert_eq!(shape.path, before.0.unwrap().path);
    assert_eq!(mask(&h, "Source"), None);
}

#[test]
fn reset_warning_dialogs_restores_a_dismissed_vector_mask_replacement_prompt() {
    const PREF: &str = "layer.vectorMask.replace";
    let mut h = setup();
    let source = mask(&h, "Source").expect("the source has a vector mask");
    let target = layer_id(h.state(), "Target");
    h.state_mut().run("layer.vectorMask.hideAll", json!({"layer": target.0})).unwrap();
    h.run_steps(3);

    drop_on(&mut h, "Target", Modifiers::ALT);
    let question = alerts::prompt_tagged::<ReplaceVectorMask>(h.state()).expect("the replacement asks for confirmation");
    let ctx = h.ctx.clone();
    h.state_mut().framework.dialogs.set_json_field(&ctx, question, "skip", json!(true)).unwrap();
    crate::dialogs::confirm(h.state_mut(), &ctx, question).unwrap();
    h.run_steps(3);
    assert_eq!(mask(&h, "Target"), Some(source.clone()));
    assert_eq!(mask(&h, "Source"), Some(source));
    assert!(alerts::dismissed(h.state(), PREF));

    drop_on(&mut h, "Target", Modifiers::ALT);
    assert!(alerts::prompt_tagged::<ReplaceVectorMask>(h.state()).is_none(), "the saved choice suppresses the prompt");

    let reset = h.state_mut().session.execute(photocraft_engine::prefs::RESET_WARNING_DIALOGS, json!({})).unwrap();
    assert_eq!(reset["reset"], json!(1));
    assert!(!alerts::dismissed(h.state(), PREF));
    drop_on(&mut h, "Target", Modifiers::ALT);
    assert!(alerts::prompt_tagged::<ReplaceVectorMask>(h.state()).is_some(), "the warning returns after reset");
}
