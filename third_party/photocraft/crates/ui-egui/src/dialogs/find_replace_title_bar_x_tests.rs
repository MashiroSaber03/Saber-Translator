//! #18270: the title-bar X closes Find and Replace Text as Done does.

use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use photocraft_doc::LayerContent;
use photocraft_engine::Session;

use super::*;
use crate::{Services, state::Tool};

fn harness(texts: &[&str]) -> (Harness<'static, Box<PhotocraftApp>>, Vec<LayerId>) {
    let mut app = PhotocraftApp::new(Session::new(), Services::default());
    app.run("file.new", json!({"width": 400, "height": 300})).unwrap();
    let layers: Vec<_> =
        texts.iter().map(|text| LayerId(app.run("type.create", json!({"text": text, "x": 10, "y": 30})).unwrap()["layer"].as_u64().unwrap())).collect();
    app.run("layer.select", json!({"layer": layers[0].0})).unwrap();
    app.ui.tool = Tool::Move;
    let mut h = Harness::builder().with_size(vec2(960.0, 660.0)).build_ui_state(
        |ui, app| {
            super::show(app, ui.ctx());
        },
        app,
    );
    PhotocraftApp::setup_context(&h.ctx, Default::default());
    open(h.state_mut()).unwrap();
    set_field(h.state_mut(), "find", json!("cat")).unwrap();
    set_field(h.state_mut(), "replace", json!("dog")).unwrap();
    h.run_steps(4);
    (h, layers)
}

fn close_by_x(h: &mut Harness<'static, Box<PhotocraftApp>>) {
    h.get_by_label("Close window").click();
    h.run_steps(3);
    assert!(inspect(h.state()).is_none(), "the X closed the window");
}

fn text(app: &PhotocraftApp, layer: LayerId) -> &str {
    let LayerContent::Text(text) = &app.session.active().unwrap().doc.layer(layer).unwrap().content else { panic!("expected a type layer") };
    &text.text
}

#[test]
fn x_after_a_change_keeps_it_and_restores_the_opening_layer_and_tool() {
    let (mut h, layers) = harness(&["cat Cat", "the cat sat", "cat again"]);
    let history = h.state().session.active().unwrap().history.past_len();
    command(h.state_mut(), "nextLayer").unwrap();
    command(h.state_mut(), "change").unwrap();
    h.run_steps(2);
    assert_eq!(text(h.state(), layers[1]), "the dog sat");
    close_by_x(&mut h);
    let app = h.state();
    assert_eq!(text(app, layers[1]), "the dog sat", "the change is kept");
    let entries = app.session.active().unwrap().history.entries();
    assert_eq!(app.session.active().unwrap().history.past_len(), history + 1, "one history state, as with Done: {entries:?}");
    assert!(app.ui.text_edit.is_none(), "type-edit mode is left");
    assert_eq!(app.session.active().unwrap().active_layer, Some(layers[0]));
    assert_eq!(app.ui.tool, Tool::Move);
}

#[test]
fn x_without_a_replacement_changes_nothing_and_keeps_the_fields() {
    let (mut h, layers) = harness(&["cat"]);
    let history = h.state().session.active().unwrap().history.past_len();
    set_field(h.state_mut(), "wholeWord", json!(true)).unwrap();
    set_field(h.state_mut(), "allLayers", json!(false)).unwrap();
    h.run_steps(2);
    close_by_x(&mut h);
    assert_eq!(text(h.state(), layers[0]), "cat");
    assert_eq!(h.state().session.active().unwrap().history.past_len(), history);
    open(h.state_mut()).unwrap();
    let fields = inspect(h.state()).unwrap()["fields"].clone();
    assert_eq!((fields["find"].clone(), fields["replace"].clone()), (json!("cat"), json!("dog")));
    assert_eq!((fields["wholeWord"].clone(), fields["allLayers"].clone()), (json!(true), json!(false)));
}
