//! #19603: the prompt a vector mask dropped on the Layers panel's Trash opens has a "Don't show again"
//! box, unticked, as in the reference application. Ticked and confirmed, later drops delete the vector
//! mask without asking, until Reset All Warning Dialogs; ticked and cancelled, nothing is remembered.
//! The layer mask's apply-or-delete prompt is unchanged.

use craft::layers::ui::tree::LayerPart;
use craft::ui::dialog::{DialogId, PromptKind, StackDialog as _, StandardPrompt};
use egui::Modifiers;
use egui::accesskit::{Role, Toggled};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_engine::Session;
use photocraft_engine::prefs::{RESET_WARNING_DIALOGS, WARNING_DIALOG_KEYS};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::dialogs::alerts;
use crate::layers_panel_nodes::{drag, layer_id, thumb};
use crate::mask_thumbs_ui::MaskKind;
use crate::mask_trash_prompt::{MaskTrash, VECTOR_PREF, drop_action};

type H = Harness<'static, Box<PhotocraftApp>>;

const SKIP: &str = "Don't show again";

/// "Masked": a pixel layer with a layer mask and a vector mask.
fn masked() -> Session {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 200, "height": 100})).unwrap();
    let layer = s.execute("layer.new.layer", json!({"name": "Masked"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.layerMask.revealAll", json!({"layer": layer})).unwrap();
    let path = json!({"subpaths": [{"knots": [[20, 10], [120, 10], [120, 90], [20, 90]]}]});
    s.execute("layer.vectorMask.add", json!({"layer": layer, "path": path})).unwrap();
    s
}

fn harness(s: Session) -> H {
    let mut h = Harness::builder().with_size(egui::vec2(1440.0, 900.0)).with_step_dt(1.0 / 60.0).with_max_steps(64).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        PhotocraftApp::with_context(cc.egui_ctx.clone(), s, crate::Services::default())
    });
    let ctx = h.ctx.clone();
    let (r, _) = crate::control::ControlRequest::new("ui.set", json!({"dock": {"collapsed": ["color", "properties", "history", "navigator"]}}));
    crate::control::handle(h.state_mut(), &ctx, &r);
    h.run_steps(8);
    h
}

fn layer(h: &H) -> photocraft_doc::Layer {
    h.state().session.active().unwrap().doc.layer(layer_id(h.state(), "Masked")).unwrap().clone()
}

fn steps(h: &H) -> usize {
    h.state().session.active().unwrap().history.past_len()
}

/// What a mask thumbnail dropped on the Trash runs (`MaskKind::Vector` for the vector mask).
fn drop_on_trash(h: &mut H, kind: MaskKind) -> Value {
    let (command, params) = drop_action(layer_id(h.state(), "Masked").0, kind, false);
    let reply = h.state_mut().run(&command, params).unwrap();
    h.run_steps(3);
    reply
}

fn prompt(h: &H) -> Option<DialogId> {
    alerts::prompt_tagged::<MaskTrash>(h.state())
}

fn fields(h: &H) -> Value {
    h.state().framework.dialogs.get::<StandardPrompt>().unwrap().json_fields().unwrap()
}

/// Ticks "Don't show again" over automation when `skip`, then answers OK (or Cancel when `!ok`).
fn answer(h: &mut H, id: DialogId, skip: bool, ok: bool) {
    let ctx = h.ctx.clone();
    if skip {
        h.state_mut().framework.dialogs.set_json_field(&ctx, id, "skip", json!(true)).unwrap();
        assert_eq!(fields(h)["skip"], json!(true), "the box reads back ticked");
    }
    if ok {
        crate::dialogs::confirm(h.state_mut(), &ctx, id).unwrap();
    } else {
        crate::dialogs::cancel(h.state_mut(), &ctx, id).unwrap();
    }
    h.run_steps(3);
}

#[test]
fn the_vector_mask_prompt_shows_an_unticked_dont_show_again_box() {
    let mut h = harness(masked());
    drop_on_trash(&mut h, MaskKind::Vector);
    assert!(prompt(&h).is_some(), "the drop asks");
    assert_eq!(h.state().framework.dialogs.get::<StandardPrompt>().map(|p| p.kind().clone()), Some(PromptKind::TrashVectorMask));
    assert_eq!(fields(&h)["skip"], json!(false), "readable over automation, unticked");
    let check = h.get_by_role_and_label(Role::CheckBox, SKIP);
    assert_eq!(check.accesskit_node().toggled(), Some(Toggled::False), "drawn unticked");
}

#[test]
fn ticked_and_confirmed_later_drops_delete_the_vector_mask_without_asking() {
    let mut h = harness(masked());
    drop_on_trash(&mut h, MaskKind::Vector);
    let id = prompt(&h).expect("the prompt");
    answer(&mut h, id, true, true);
    assert!(layer(&h).vector_mask.is_none(), "OK deletes the vector mask");
    assert!(alerts::dismissed(h.state(), VECTOR_PREF), "the box is remembered");

    // A new vector mask, then a real drag of its thumbnail onto the Trash: no prompt, one undo step.
    let id = layer_id(h.state(), "Masked").0;
    h.state_mut().run("layer.vectorMask.revealAll", json!({"layer": id})).unwrap();
    h.run_steps(3);
    let at = thumb(&h, "Masked", LayerPart::VectorMask).center();
    assert!(h.state().ui.vector_mask_target, "the new vector mask is targeted");
    let n = steps(&h);
    let to = h.get_by_label("Delete Vector Mask").rect().center();
    drag(&mut h, at, to, Modifiers::NONE);
    assert!(prompt(&h).is_none() && !h.state().dialog_open(), "no prompt");
    let l = layer(&h);
    assert!(l.vector_mask.is_none() && l.mask.is_some(), "only the vector mask goes");
    assert_eq!(steps(&h), n + 1, "in one step");
}

#[test]
fn ticked_and_cancelled_keeps_the_mask_and_asks_again() {
    let mut h = harness(masked());
    drop_on_trash(&mut h, MaskKind::Vector);
    let id = prompt(&h).expect("the prompt");
    answer(&mut h, id, true, false);
    assert!(layer(&h).vector_mask.is_some(), "Cancel keeps the vector mask");
    assert!(!alerts::dismissed(h.state(), VECTOR_PREF), "and remembers nothing");
    drop_on_trash(&mut h, MaskKind::Vector);
    assert!(prompt(&h).is_some(), "the next drop asks again");
}

#[test]
fn the_layer_mask_prompt_is_unchanged_by_the_vector_mask_choice() {
    let mut h = harness(masked());
    drop_on_trash(&mut h, MaskKind::Vector);
    let id = prompt(&h).expect("the prompt");
    answer(&mut h, id, true, true);
    drop_on_trash(&mut h, MaskKind::Pixel);
    assert!(prompt(&h).is_some(), "the layer mask still asks");
    assert_eq!(h.state().framework.dialogs.get::<StandardPrompt>().map(|p| p.kind().clone()), Some(PromptKind::TrashMask));
    assert_eq!(fields(&h).get("skip"), None, "with no Don't show again box");
    assert!(h.query_by_label(SKIP).is_none());
    assert!(layer(&h).mask.is_some(), "nothing changes before the answer");
}

#[test]
fn reset_all_warning_dialogs_asks_again_with_the_box_ticked() {
    assert!(WARNING_DIALOG_KEYS.contains(&VECTOR_PREF), "the reset knows the preference");
    let mut h = harness(masked());
    drop_on_trash(&mut h, MaskKind::Vector);
    let id = prompt(&h).expect("the prompt");
    answer(&mut h, id, true, true);
    let layer_id = layer_id(h.state(), "Masked").0;
    h.state_mut().run("layer.vectorMask.revealAll", json!({"layer": layer_id})).unwrap();
    assert_eq!(h.state_mut().run(RESET_WARNING_DIALOGS, json!({})).unwrap()["reset"], 1);
    assert!(!alerts::dismissed(h.state(), VECTOR_PREF));
    drop_on_trash(&mut h, MaskKind::Vector);
    assert!(prompt(&h).is_some(), "the drop asks again");
    assert!(layer(&h).vector_mask.is_some());
    assert_eq!(fields(&h)["skip"], json!(true), "a restored warning starts ticked, as the other prompts do");
}
