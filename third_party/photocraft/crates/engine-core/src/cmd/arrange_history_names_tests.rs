use craft::automation::actions::{Action, ActionStep};
use serde_json::json;

use crate::Session;
use crate::actions_cmds::ActionsExt;

fn with_middle_layer_selected() -> Session {
    let mut session = crate::session();
    session.execute("file.new", json!({"width": 8, "height": 8})).unwrap();
    for name in ["A", "B", "C", "D", "E"] {
        session.execute("layer.new.layer", json!({"name": name})).unwrap();
    }
    let middle = session.active().unwrap().doc.layers[3].id;
    session.execute("layer.select", json!({"layer": middle.0})).unwrap();
    session
}

fn layer_order(session: &Session) -> Vec<&str> {
    session.active().unwrap().doc.layers.iter().map(|layer| layer.name.as_str()).collect()
}

#[test]
fn each_arrange_command_moves_the_layer_and_records_its_own_name() {
    let cases = [
        ("layer.arrange.bringForward", "Bring Forward", ["Background", "A", "B", "D", "C", "E"]),
        ("layer.arrange.sendBackward", "Send Backward", ["Background", "A", "C", "B", "D", "E"]),
        ("layer.arrange.bringToFront", "Bring to Front", ["Background", "A", "B", "D", "E", "C"]),
        ("layer.arrange.sendToBack", "Send to Back", ["Background", "C", "A", "B", "D", "E"]),
    ];
    let mut labels = Vec::new();
    for (command, _, order) in cases {
        let mut session = with_middle_layer_selected();
        let steps = session.active().unwrap().history.past_len();

        session.execute(command, json!({})).unwrap();

        assert_eq!(layer_order(&session), order, "{command}");
        let history = &session.active().unwrap().history;
        assert_eq!(history.past_len(), steps + 1, "{command}");
        labels.push(history.undo_label().unwrap().to_string());
    }
    assert_eq!(labels, cases.map(|(_, label, _)| label));
}

#[test]
fn action_playback_names_the_moves_and_adds_no_history_at_the_boundaries() {
    let mut session = with_middle_layer_selected();
    session.execute("actions.setHistory", json!({"singleState": false})).unwrap();
    let steps = ["layer.arrange.bringToFront", "layer.arrange.bringForward", "layer.arrange.sendToBack", "layer.arrange.sendBackward"];
    let action = Action::new("Arrange test", steps.iter().map(|command| ActionStep::new(*command, json!({}))).collect());
    session.actions_mut().list.push(action).unwrap();
    let before = session.active().unwrap().history.entries().len();

    let result = session.execute("actions.play", json!({"action": 0})).unwrap();

    assert_eq!(result["ran"], steps.len(), "{result}");
    assert!(result.get("failed").is_none(), "{result}");
    assert_eq!(layer_order(&session), ["Background", "C", "A", "B", "D", "E"]);
    assert_eq!(session.active().unwrap().history.entries()[before..], ["Bring to Front", "Send to Back"]);
}
